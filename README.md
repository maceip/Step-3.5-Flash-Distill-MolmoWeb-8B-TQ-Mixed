# TUNE

Cleaned core for the distillation workflow described in `work.md`.

What is considered grounded here:
- `src/extract_molmo_human.py` extracts identity-related trajectories.
- `src/teacher_labeller.py` preserves the recorded action and asks a teacher model only for `<|thought|>` and `<|response|>`.
- `src/trajectory_alignment_loss.py` and `src/finetune_distilled_molmo.py` cover training.
- `src/audit_distilled_data.py` audits a distilled JSONL for prompt leakage and other obvious corruption.

What is not treated as source of truth:
- checked-in generated data under `data/`
- speculative quantization and deployment paths from the prior setup

Typical flow:

```bash
./run_pipeline.sh audit
./run_pipeline.sh extract
./run_pipeline.sh distill
./run_pipeline.sh train
```

Environment:
- `TEACHER_API_KEY` for teacher labeling
- `TEACHER_API_BASE` optional override for the compatible chat endpoint
- `TEACHER_MODEL` optional model override
- `HF_TOKEN` optional for gated model downloads
