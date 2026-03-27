"""
Stage 1: Data Extraction
Streams allenai/MolmoWeb-HumanTrajs (36k rows) and filters for Identity
(login/signup) trajectories.
Outputs: data/identity_human_base.jsonl

IMPORTANT — Disk-safe by design:
  - streaming=True: never downloads the full dataset to disk
  - The `images` field (raw screenshot bytes) is DROPPED — training uses
    the text `instruction` + `trajectory` fields only. This is where the
    massive size lives; stripping it keeps output to a few hundred MB.
  - HF cache is disabled to prevent arrow file accumulation.

Real dataset schema (allenai/MolmoWeb-HumanTrajs):
  - sample_id:   str   — unique trajectory hash
  - instruction: str   — JSON-encoded task instruction
  - trajectory:  str   — JSON-encoded steps with actions + screenshot refs
  - images:      list  — raw screenshot bytes (STRIPPED)
  - image_paths: list  — screenshot filenames (kept for reference)
"""

import json
import argparse
import os
from pathlib import Path
from datasets import load_dataset

# Prevent HuggingFace from caching streamed data to disk
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_stream_cache")
os.environ.setdefault("HF_DATASETS_IN_MEMORY_MAX_SIZE", "0")

# Keywords that signal an identity/auth trajectory
IDENTITY_KEYWORDS = [
    "sign in", "sign up", "log in", "log out", "login", "signup", "register",
    "create account", "forgot password", "reset password", "password",
    "authentication", "verify", "mfa", "otp", "two-factor", "2fa",
    "session expired", "logged out",
]


def is_identity_trajectory(instruction: str, trajectory: str) -> bool:
    """Check if a trajectory relates to identity/auth flows."""
    searchable = (instruction + " " + trajectory).lower()
    return any(kw in searchable for kw in IDENTITY_KEYWORDS)


def parse_trajectory(trajectory_json: str) -> list[dict]:
    """Parse the trajectory JSON string into a list of steps, stripping image bytes."""
    try:
        traj = json.loads(trajectory_json)
    except (json.JSONDecodeError, TypeError):
        return []

    steps = []
    # Trajectory is a dict keyed by step number
    for step_id in sorted(traj.keys(), key=lambda x: int(x)):
        step = traj[step_id]
        # Keep action/observation text, drop screenshot binary refs
        cleaned = {
            "step": int(step_id),
            "action": step.get("action", ""),
            "observation": step.get("observation", ""),
            "url": step.get("url", ""),
            "screenshot": step.get("screenshot", ""),  # filename only, not bytes
        }
        # Include any other text fields present
        for k, v in step.items():
            if k not in cleaned and isinstance(v, (str, int, float, bool)):
                cleaned[k] = v
        steps.append(cleaned)
    return steps


def extract(output_path: str, max_samples: int | None = None):
    """Stream MolmoWeb-HumanTrajs and filter for identity subset."""
    token = os.environ.get("HF_TOKEN")
    if token:
        print("[extract] Using HF_TOKEN for authenticated access")

    print("[extract] Streaming allenai/MolmoWeb-HumanTrajs (train split)...")
    ds = load_dataset("allenai/MolmoWeb-HumanTrajs", split="train", streaming=True, token=token)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    skipped = 0
    bytes_written = 0
    with open(output, "w") as f:
        for example in ds:
            instruction = example.get("instruction", "")
            trajectory_raw = example.get("trajectory", "")

            if not is_identity_trajectory(instruction, trajectory_raw):
                skipped += 1
                if skipped % 1000 == 0:
                    print(f"[extract] scanned {skipped + count} rows, "
                          f"{count} identity matches so far...")
                continue

            # Parse trajectory, drop image bytes
            steps = parse_trajectory(trajectory_raw)

            record = {
                "sample_id": example.get("sample_id", f"traj_{count}"),
                "instruction": instruction,
                "steps": steps,
                "image_paths": example.get("image_paths", []),
                # NOT saving example["images"] — that's the huge binary data
            }
            line = json.dumps(record) + "\n"
            f.write(line)
            bytes_written += len(line.encode())
            count += 1

            if count % 50 == 0:
                mb = bytes_written / (1024 * 1024)
                total_scanned = skipped + count
                print(f"[extract] {count} identity trajectories "
                      f"({total_scanned} scanned, {mb:.1f} MB written)")

            if max_samples and count >= max_samples:
                break

    mb = bytes_written / (1024 * 1024)
    total_scanned = skipped + count
    print(f"[extract] Done. {count}/{total_scanned} trajectories matched. "
          f"Output: {output} ({mb:.1f} MB)")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract identity trajectories from MolmoWeb")
    parser.add_argument("--output", default="data/identity_human_base.jsonl")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Stop after N identity matches (default: collect all)")
    args = parser.parse_args()
    extract(args.output, args.max_samples)
