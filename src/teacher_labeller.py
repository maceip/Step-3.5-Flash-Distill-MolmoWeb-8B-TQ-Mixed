"""
Stage 2: Teacher distillation.

This script labels each recorded browser step with a teacher-written
`<|thought|>` and `<|response|>`, while preserving the original human action
from the source trajectory as the training action target.

Grounding rules:
  - The action comes from the recorded trajectory, not from model invention.
  - Only visible message content is used; hidden reasoning fields are ignored.
  - Outputs that look like prompt leakage or template restatement are rejected.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

try:
    from distiller_util import html_to_semantic_markdown
except ModuleNotFoundError:
    from src.distiller_util import html_to_semantic_markdown


LABEL_RE = re.compile(
    r"<\|thought\|>(?P<thought>.*?)(?:<\|action\|>.*?)*<\|response\|>(?P<response>.*)",
    re.DOTALL,
)

LEAK_PATTERNS = (
    "generate the full sar sequence",
    "generate the sar sequence",
    "in the example",
    "for this scenario",
    "for my scenario",
    "your internal reasoning",
    "a brief thought about what the user did",
    "the user clicked the email field",
    "possible interpretations",
    "task involves",
)


@dataclass(frozen=True)
class Label:
    thought: str
    response: str
    score: int
    raw: str


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_system_prompt(path: str | None = None) -> str:
    prompt_path = Path(path) if path else project_root() / "src" / "system_prompts.txt"
    return prompt_path.read_text(encoding="utf-8").strip()


def normalize_action(action: object) -> str:
    if isinstance(action, dict):
        return action.get("action_str", action.get("action_description", json.dumps(action, ensure_ascii=False)))
    return str(action)


def parse_instruction(raw_instruction: object) -> str:
    if not isinstance(raw_instruction, str):
        return str(raw_instruction or "")

    try:
        payload = json.loads(raw_instruction)
    except (json.JSONDecodeError, TypeError):
        return raw_instruction

    for key in ("low_level", "mid_level", "high_level", "goal"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return raw_instruction


def normalize_observation(observation: object) -> str:
    text = str(observation or "").strip()
    if not text:
        return "[observation unavailable]"
    if "<" in text and ">" in text:
        text = html_to_semantic_markdown(text)
    return text.strip() or "[observation unavailable]"


def build_prompt(instruction: str, observation: str, human_action: str) -> str:
    return (
        "You are labeling one recorded browser step for a distillation dataset.\n\n"
        f"User goal:\n{instruction}\n\n"
        f"Observation:\n{observation}\n\n"
        f"Recorded human action:\n{human_action}\n\n"
        "Return exactly two tagged fields and nothing else:\n"
        "<|thought|> One concise paragraph grounded in the observation and action.\n"
        "<|response|> One concise user-facing explanation for that same step.\n\n"
        "Rules:\n"
        "- Do not invent a different action.\n"
        "- Do not restate the prompt.\n"
        "- Do not include examples, bullet lists, or extra tags.\n"
        "- If the observation is incomplete, say what is knowable from the action without guessing wildly.\n"
    )


def clean_field(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def has_template_leakage(*parts: str) -> bool:
    lowered = " ".join(parts).lower()
    return any(pattern in lowered for pattern in LEAK_PATTERNS)


def label_score(thought: str, response: str) -> int:
    score = 0
    if len(thought.split()) >= 6:
        score += 2
    if len(response.split()) >= 6:
        score += 2
    if len(thought) <= 280:
        score += 1
    if len(response) <= 280:
        score += 1
    if not has_template_leakage(thought, response):
        score += 4
    return score


def extract_label(text: str) -> Label | None:
    if not text:
        return None

    matches = list(LABEL_RE.finditer(text))
    if not matches:
        return None

    for match in reversed(matches):
        thought = clean_field(match.group("thought"))
        response = clean_field(match.group("response"))
        if not thought or not response:
            continue
        if has_template_leakage(thought, response):
            continue
        if thought.startswith(":") or response.startswith(":"):
            continue
        if len(thought.split()) < 3 or len(response.split()) < 3:
            continue
        return Label(
            thought=thought,
            response=response,
            score=label_score(thought, response),
            raw=text,
        )
    return None


def extract_message_text(message: object) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        parts = []
        for item in message:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(part for part in parts if part)
    return ""


async def call_api(
    client: httpx.AsyncClient,
    api_base: str,
    system_prompt: str,
    prompt: str,
    model: str,
    sem: asyncio.Semaphore,
    max_retries: int = 4,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 512,
        "temperature": 0.2,
    }

    async with sem:
        for attempt in range(max_retries):
            try:
                resp = await client.post(f"{api_base}/chat/completions", json=payload)
                if resp.status_code == 429:
                    await asyncio.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
                message = resp.json()["choices"][0]["message"].get("content", "")
                return extract_message_text(message)
            except Exception:
                if attempt == max_retries - 1:
                    return ""
                await asyncio.sleep(2 ** attempt)
    return ""


async def call_api_n(
    client: httpx.AsyncClient,
    api_base: str,
    system_prompt: str,
    prompt: str,
    model: str,
    sem: asyncio.Semaphore,
    n_samples: int,
) -> Label | None:
    labels: list[Label] = []
    for _ in range(max(1, n_samples)):
        raw = await call_api(client, api_base, system_prompt, prompt, model, sem)
        label = extract_label(raw)
        if label:
            labels.append(label)
    if not labels:
        return None
    return max(labels, key=lambda item: item.score)


async def distill(
    input_path: str,
    output_path: str,
    api_base: str,
    api_key: str,
    model: str,
    concurrency: int,
    n_samples: int,
    resume: bool,
    overwrite: bool,
) -> None:
    if resume and overwrite:
        raise ValueError("Use only one of --resume or --overwrite.")

    system_prompt = load_system_prompt()
    input_file = Path(input_path)
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if output_file.exists() and not resume and not overwrite:
        raise FileExistsError(
            f"{output_file} already exists. Use --resume to append new sample_ids "
            "or --overwrite to rebuild from scratch."
        )
    if output_file.exists() and overwrite:
        output_file.unlink()

    done_ids: set[str] = set()
    if resume and output_file.exists():
        with output_file.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    done_ids.add(json.loads(line).get("sample_id", ""))
                except json.JSONDecodeError:
                    continue
    print(f"[distill] resume={resume} overwrite={overwrite} done_ids={len(done_ids)}")

    trajectories: list[dict] = []
    with input_file.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("sample_id", "") not in done_ids:
                trajectories.append(record)
    print(f"[distill] loaded {len(trajectories)} trajectories from {input_file}")

    if not trajectories:
        print("[distill] nothing to do")
        return

    step_jobs: list[dict] = []
    trajectory_meta: list[dict] = []
    for traj_index, trajectory in enumerate(trajectories):
        instruction = parse_instruction(trajectory.get("instruction", ""))
        steps = trajectory.get("steps", [])
        trajectory_meta.append(
            {
                "sample_id": trajectory.get("sample_id", f"traj_{traj_index}"),
                "instruction": instruction,
                "num_steps": len(steps),
            }
        )
        for step_index, step in enumerate(steps):
            observation = normalize_observation(step.get("observation", ""))
            action_text = normalize_action(step.get("action", ""))
            step_jobs.append(
                {
                    "traj_index": traj_index,
                    "step_index": step_index,
                    "prompt": build_prompt(instruction, observation, action_text),
                    "observation": observation,
                    "action_text": action_text,
                    "raw_action": step.get("action", ""),
                    "url": step.get("url", ""),
                    "screenshot": step.get("screenshot", ""),
                }
            )

    total_steps = len(step_jobs)
    total_api_calls = total_steps * max(1, n_samples)
    print(
        f"[distill] {total_steps} steps, n_samples={n_samples}, "
        f"estimated_api_calls={total_api_calls}, concurrency={concurrency}"
    )

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(max(1, concurrency))
    results: list[dict | None] = [None] * total_steps
    completed = 0
    started_at = time.time()

    async def process_step(index: int, job: dict) -> None:
        nonlocal completed
        label = await call_api_n(client, api_base, system_prompt, job["prompt"], model, sem, n_samples)
        results[index] = {"job": job, "label": label}
        completed += 1
        if completed % 200 == 0 or completed == total_steps:
            elapsed = max(time.time() - started_at, 1e-6)
            rate = completed / elapsed
            remaining = (total_steps - completed) / rate if completed < total_steps else 0
            print(
                f"[distill] {completed}/{total_steps} steps "
                f"({rate:.1f}/s, ~{remaining/60:.0f}m remaining)"
            )

    async with httpx.AsyncClient(timeout=120.0, headers=headers) as client:
        await asyncio.gather(*(process_step(index, job) for index, job in enumerate(step_jobs)))

    grouped: dict[int, list[dict]] = {index: [] for index in range(len(trajectory_meta))}
    for item in results:
        if not item:
            continue
        grouped[item["job"]["traj_index"]].append(item)

    written = 0
    skipped = 0
    with output_file.open("a", encoding="utf-8") as handle:
        for traj_index, meta in enumerate(trajectory_meta):
            step_entries = sorted(grouped[traj_index], key=lambda entry: entry["job"]["step_index"])
            distilled_steps = []
            for entry in step_entries:
                job = entry["job"]
                label = entry["label"]
                step_record = {
                    "step": job["step_index"],
                    "sar_valid": label is not None,
                    "observation": job["observation"],
                    "action": job["action_text"],
                    "ground_truth_action": job["raw_action"],
                    "url": job["url"],
                    "screenshot": job["screenshot"],
                }
                if label is not None:
                    step_record.update(
                        {
                            "thought": label.thought,
                            "response": label.response,
                            "label_score": label.score,
                        }
                    )
                distilled_steps.append(step_record)

            valid_steps = sum(1 for step in distilled_steps if step.get("sar_valid"))
            total_traj_steps = len(distilled_steps)
            if total_traj_steps == 0 or valid_steps < max(1, total_traj_steps // 2):
                skipped += 1
                continue

            handle.write(
                json.dumps(
                    {
                        "sample_id": meta["sample_id"],
                        "instruction": meta["instruction"],
                        "distilled_steps": distilled_steps,
                        "valid_steps": valid_steps,
                        "total_steps": total_traj_steps,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    elapsed = time.time() - started_at
    print(
        f"[distill] wrote={written} skipped={skipped} "
        f"elapsed={elapsed/60:.1f}m output={output_file}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label browser trajectories with teacher thought/response")
    parser.add_argument("--input", default="data/identity_human_base.jsonl")
    parser.add_argument("--output", default="data/distilled_identity_gold.jsonl")
    parser.add_argument("--api-base", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="stepfun/step-3.5-flash")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    asyncio.run(
        distill(
            input_path=cli_args.input,
            output_path=cli_args.output,
            api_base=cli_args.api_base,
            api_key=cli_args.api_key,
            model=cli_args.model,
            concurrency=cli_args.concurrency,
            n_samples=cli_args.n_samples,
            resume=cli_args.resume,
            overwrite=cli_args.overwrite,
        )
    )
