"""
Stage 3a: Trajectory Alignment Loss
Custom KL-Divergence loss with temperature scaling that forces the 8B Student
to match the 196B Teacher's probability distributions, not just copy outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrajectoryAlignmentLoss(nn.Module):
    """
    Combined loss for distillation:
      L = alpha * L_sft + (1 - alpha) * L_kl

    L_sft:  Standard cross-entropy on the gold SAR tokens (hard targets)
    L_kl:   KL divergence between student and teacher logit distributions (soft targets)

    Temperature scaling softens the teacher's distribution so the student
    learns the teacher's "intuition" — not just the argmax token.
    """

    def __init__(self, alpha: float = 0.5, temperature: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        student_logits: torch.Tensor,   # (batch, seq_len, vocab_size)
        teacher_logits: torch.Tensor,    # (batch, seq_len, vocab_size)
        labels: torch.Tensor,            # (batch, seq_len) — gold token IDs
    ) -> dict[str, torch.Tensor]:
        # --- Hard target loss (SFT) ---
        sft_loss = self.ce_loss(
            student_logits.view(-1, student_logits.size(-1)),
            labels.view(-1),
        )

        # --- Soft target loss (KL Divergence) ---
        T = self.temperature
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)

        # Mask out padding positions from KL computation
        mask = (labels != -100).unsqueeze(-1).float()  # (batch, seq_len, 1)
        kl_raw = F.kl_div(student_log_probs, teacher_probs, reduction="none")
        kl_loss = (kl_raw * mask).sum() / mask.sum()
        # Scale by T^2 as per Hinton et al. distillation
        kl_loss = kl_loss * (T ** 2)

        # --- Combined ---
        total_loss = self.alpha * sft_loss + (1 - self.alpha) * kl_loss

        return {
            "loss": total_loss,
            "sft_loss": sft_loss.detach(),
            "kl_loss": kl_loss.detach(),
        }


class MTPAlignmentLoss(TrajectoryAlignmentLoss):
    """
    Extended loss that also aligns the Multi-Token Prediction (MTP-3) heads.
    The teacher's MTP head predicts 3 future tokens; we align the student
    to match those auxiliary distributions as well.
    """

    def __init__(self, alpha: float = 0.5, temperature: float = 2.0, mtp_weight: float = 0.1):
        super().__init__(alpha, temperature)
        self.mtp_weight = mtp_weight

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        student_mtp_logits: list[torch.Tensor] | None = None,
        teacher_mtp_logits: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        base = super().forward(student_logits, teacher_logits, labels)

        if student_mtp_logits is None or teacher_mtp_logits is None:
            return base

        # Align each MTP head
        T = self.temperature
        mtp_loss = torch.tensor(0.0, device=student_logits.device)
        for s_logits, t_logits in zip(student_mtp_logits, teacher_mtp_logits):
            s_log_probs = F.log_softmax(s_logits / T, dim=-1)
            t_probs = F.softmax(t_logits / T, dim=-1)
            mtp_loss = mtp_loss + F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (T ** 2)

        mtp_loss = mtp_loss / len(student_mtp_logits)
        total = base["loss"] + self.mtp_weight * mtp_loss

        return {
            "loss": total,
            "sft_loss": base["sft_loss"],
            "kl_loss": base["kl_loss"],
            "mtp_loss": mtp_loss.detach(),
        }
