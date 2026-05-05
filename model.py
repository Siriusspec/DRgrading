"""
GreenRegressor — RETFound-Green ViT backbone with regression head.

Architecture:
  • Backbone : vit_small_patch14_reg4_dinov2 (timm) @ 384×384
  • Head     : Linear(384, 128) → ReLU → Dropout(0.3) → Linear(128, 1) → Sigmoid × 4
  • Output   : continuous score in [0, 4] representing DR severity
"""

import os
import torch
import torch.nn as nn
import timm


class GreenRegressor(nn.Module):
    """
    RETFound-Green Vision Transformer fine-tuned for DR grading.
    Output is a continuous value in [0, 4] mapped to APTOS grades 0–4.
    """

    EMBED_DIM = 384   # vit_small hidden size

    def __init__(self, checkpoint_path: str | None = None):
        super().__init__()

        # ── Backbone ──────────────────────────────────────────
        self.vit = timm.create_model(
            "vit_small_patch14_reg4_dinov2",
            img_size=384,
            num_classes=0,          # remove classifier head
            pretrained=False,
        )

        # ── Regression head ───────────────────────────────────
        self.head = nn.Sequential(
            nn.Linear(self.EMBED_DIM, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

        # ── Load weights ──────────────────────────────────────
        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 384, 384)  float tensor, normalised to [-1, 1]
        Returns:
            (B,) continuous DR score in [0, 4]
        """
        features = self.vit(x)              # (B, 384)
        return self.head(features).squeeze(-1) * 4.0

    # ------------------------------------------------------------------
    def _load_checkpoint(self, path: str) -> None:
        state = torch.load(path, map_location="cpu")
        # Support both raw state-dict and checkpoint dicts
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing:
            print(f"[model] Missing keys  : {missing[:5]}{'...' if len(missing)>5 else ''}")
        if unexpected:
            print(f"[model] Unexpected keys: {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
        print(f"[model] Loaded weights from {path}")

    # ------------------------------------------------------------------
    @staticmethod
    def score_to_grade(score: float) -> int:
        """Round continuous score to integer APTOS grade 0–4."""
        return int(min(max(round(score), 0), 4))

    @staticmethod
    def grade_label(grade: int) -> str:
        labels = {
            0: "No DR",
            1: "Mild DR",
            2: "Moderate DR",
            3: "Severe DR",
            4: "Proliferative DR",
        }
        return labels.get(grade, "Unknown")
