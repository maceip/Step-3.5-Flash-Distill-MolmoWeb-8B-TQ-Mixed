"""
Audit a distilled JSONL file and flag obvious corruption patterns.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LEAK_PATTERNS = (
    "generate the full sar sequence",
    "generate the sar sequence",
    "in the example",
    "for this scenario",
    "for my scenario",
    "your internal reasoning",
    "a brief thought about what the user did",
    "possible interpretations",
    "the user clicked the email field",
)


def has_template_leakage(*parts: str) -> bool:
    lowered = " ".join(parts).lower()
    return any(pattern in lowered for pattern in LEAK_PATTERNS)


def audit(path: Path, max_examples: int) -> dict:
    summary = {
        "file": str(path),
        "trajectories": 0,
        "steps": 0,
        "valid_steps": 0,
        "invalid_steps": 0,
        "empty_observation_steps": 0,
        "template_leak_steps": 0,
        "empty_action_steps": 0,
        "bad_examples": [],
    }

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            summary["trajectories"] += 1
            sample_id = record.get("sample_id", f"line-{line_number}")
            for step in record.get("distilled_steps", []):
                summary["steps"] += 1
                reasons = []
                if step.get("sar_valid"):
                    summary["valid_steps"] += 1
                else:
                    summary["invalid_steps"] += 1
                    reasons.append("sar_invalid")

                observation = str(step.get("observation", "") or "").strip()
                action = str(step.get("action", "") or "").strip()
                thought = str(step.get("thought", "") or "").strip()
                response = str(step.get("response", "") or "").strip()

                if not observation:
                    summary["empty_observation_steps"] += 1
                    reasons.append("empty_observation")
                if not action:
                    summary["empty_action_steps"] += 1
                    reasons.append("empty_action")
                if has_template_leakage(thought, response, action):
                    summary["template_leak_steps"] += 1
                    reasons.append("template_leak")

                if reasons and len(summary["bad_examples"]) < max_examples:
                    summary["bad_examples"].append(
                        {
                            "sample_id": sample_id,
                            "step": step.get("step"),
                            "reasons": reasons,
                            "thought": thought[:240],
                            "action": action[:240],
                            "response": response[:240],
                        }
                    )

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a distilled JSONL file")
    parser.add_argument("--input", default="data/distilled_identity_gold.jsonl")
    parser.add_argument("--max-examples", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    report = audit(Path(args.input), args.max_examples)
    print(json.dumps(report, indent=2, ensure_ascii=False))
