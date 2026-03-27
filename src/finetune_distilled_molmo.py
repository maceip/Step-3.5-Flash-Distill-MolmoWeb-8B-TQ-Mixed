"""
Stage 3b: Fine-Tune Distilled Molmo
Runs SFT + Trajectory Alignment (KL-Divergence) on the 8B Student
using the distilled gold data from the Teacher.

The training loss is:
  L = alpha * L_sft(student, gold_tokens) + (1 - alpha) * L_kl(student, teacher)

This forces the Student to match the Teacher's probability distributions,
not just copy the argmax tokens. Per work.md Part 1.

Uses QLoRA for memory efficiency — the student is loaded in 4-bit,
the teacher is loaded in 4-bit frozen, both fit on a single GPU.
"""

import json
import shutil
import argparse
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

try:
    from trajectory_alignment_loss import TrajectoryAlignmentLoss
except ModuleNotFoundError:
    from src.trajectory_alignment_loss import TrajectoryAlignmentLoss

LEAK_PATTERNS = (
    "generate the full sar sequence",
    "generate the sar sequence",
    "in the example",
    "for this scenario",
    "for my scenario",
    "your internal reasoning",
    "a brief thought about what the user did",
    "possible interpretations",
)


def looks_like_prompt_leak(*parts: str) -> bool:
    lowered = " ".join(parts).lower()
    return any(pattern in lowered for pattern in LEAK_PATTERNS)


def load_distilled_data(path: str) -> list[dict]:
    """Load distilled JSONL into a flat list of training examples."""
    examples = []
    skipped = 0
    with open(path) as f:
        for line in f:
            traj = json.loads(line)
            goal = traj.get("instruction", traj.get("goal", ""))
            for step in traj["distilled_steps"]:
                if not step.get("sar_valid", True):
                    skipped += 1
                    continue
                thought = step.get("thought", "")
                action = step.get("action", "")
                response = step.get("response", "")
                if not thought or not action or not response:
                    skipped += 1
                    continue
                if looks_like_prompt_leak(thought, action, response):
                    skipped += 1
                    continue
                if "thought" in step and "action" in step and "response" in step:
                    sar = (f"<|thought|>{thought}"
                           f"<|action|>{action}"
                           f"<|response|>{response}")
                else:
                    sar = step.get("sar", "")
                if not sar:
                    skipped += 1
                    continue
                text = (
                    f"<|user|>\nTask: {goal}\n"
                    f"Observation: {step['observation']}\n"
                    f"{sar}"
                )
                examples.append({"text": text})
    print(f"[finetune] Loaded {len(examples)} training examples, skipped {skipped} invalid steps")
    if not examples:
        raise ValueError(f"No usable training examples found in {path}")
    return examples


def check_disk_space(path: str, min_gb: float = 10.0):
    usage = shutil.disk_usage(path)
    free_gb = usage.free / (1024 ** 3)
    print(f"[finetune] Disk space: {free_gb:.1f} GB free at {path}")
    if free_gb < min_gb:
        print(f"[finetune] WARNING: Less than {min_gb} GB free!")
    return free_gb


def cleanup_checkpoints(output_dir: str):
    out = Path(output_dir)
    for ckpt in sorted(out.glob("checkpoint-*")):
        if ckpt.is_dir():
            size_mb = sum(f.stat().st_size for f in ckpt.rglob("*") if f.is_file()) / (1024 * 1024)
            print(f"[finetune] Cleaning up {ckpt.name} ({size_mb:.0f} MB)")
            shutil.rmtree(ckpt)


class AlignmentTrainer(SFTTrainer):
    """
    Custom trainer that computes the Trajectory Alignment loss:
      L = alpha * L_sft + (1 - alpha) * L_kl(student, teacher)

    The teacher model is loaded frozen in 4-bit alongside the student.
    On each forward pass, the same input is run through both models,
    and the KL divergence between their output distributions is added
    to the standard SFT cross-entropy loss.
    """

    def __init__(self, teacher_model, alignment_loss, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.alignment_loss = alignment_loss
        # Freeze teacher completely
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Student forward pass
        labels = inputs.get("labels")
        student_outputs = model(**inputs)
        student_logits = student_outputs.logits

        # Teacher forward pass (no grad)
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**inputs)
            teacher_logits = teacher_outputs.logits

        # Combined alignment loss
        loss_dict = self.alignment_loss(student_logits, teacher_logits, labels)
        loss = loss_dict["loss"]

        # Log component losses
        if self.state.global_step % self.args.logging_steps == 0:
            self.log({
                "sft_loss": loss_dict["sft_loss"].item(),
                "kl_loss": loss_dict["kl_loss"].item(),
                "total_loss": loss.item(),
            })

        return (loss, student_outputs) if return_outputs else loss


def main(args):
    check_disk_space(args.output_dir if Path(args.output_dir).exists() else ".")

    # --- QLoRA config (used for both student and teacher) ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # --- Load student model ---
    print(f"[finetune] Loading student: {args.model_name}")
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    student = AutoModelForImageTextToText.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    student = prepare_model_for_kbit_training(student)

    # --- LoRA adapter on student ---
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(student, lora_config)
    student.print_trainable_parameters()

    # --- Load teacher model (frozen, 4-bit, no LoRA) ---
    print(f"[finetune] Loading teacher: {args.teacher_name}")
    teacher = AutoModelForImageTextToText.from_pretrained(
        args.teacher_name,
        quantization_config=bnb_config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    teacher.eval()
    print("[finetune] Teacher loaded (frozen)")

    # --- Alignment loss ---
    alignment_loss = TrajectoryAlignmentLoss(
        alpha=args.alpha,
        temperature=args.temperature,
    )
    print(f"[finetune] Alignment loss: alpha={args.alpha}, temperature={args.temperature}")

    # --- Dataset ---
    print(f"[finetune] Loading data: {args.data_path}")
    examples = load_distilled_data(args.data_path)
    dataset = Dataset.from_list(examples)
    print(f"[finetune] {len(dataset)} training examples")

    # --- Training config ---
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        max_seq_length=args.max_seq_length,
        dataset_text_field="text",
        report_to="none",
        gradient_checkpointing=True,
    )

    # --- Trainer with alignment loss ---
    trainer = AlignmentTrainer(
        teacher_model=teacher,
        alignment_loss=alignment_loss,
        model=student,
        args=training_args,
        train_dataset=dataset,
        processing_class=processor.tokenizer,
    )

    print("[finetune] Starting training with trajectory alignment...")
    trainer.train()

    # --- Save ---
    final_path = Path(args.output_dir) / "final"
    trainer.save_model(str(final_path))
    processor.save_pretrained(str(final_path))
    print(f"[finetune] Model saved to {final_path}")

    cleanup_checkpoints(args.output_dir)
    check_disk_space(str(final_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Molmo-8B with trajectory alignment")
    parser.add_argument("--model-name", default="allenai/Molmo-7B-D-0924",
                        help="Student model to fine-tune")
    parser.add_argument("--teacher-name", default="allenai/Molmo-7B-D-0924",
                        help="Teacher model for KL alignment (same arch, can be same checkpoint)")
    parser.add_argument("--data-path", default="data/distilled_identity_gold.jsonl")
    parser.add_argument("--output-dir", default="output/Step-3.5-Flash-MolmoWeb-8B-SAR-Distilled-v1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight for SFT loss (1-alpha = KL weight)")
    parser.add_argument("--temperature", type=float, default=2.0,
                        help="Temperature for KL divergence softening")
    args = parser.parse_args()
    main(args)
