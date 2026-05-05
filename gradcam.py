"""
GradCAM for Vision Transformer (ViT).

Standard CNN GradCAM doesn't apply directly to ViTs because there are no
spatial feature maps after a convolution layer.  Instead we use the approach
from "Transformer Interpretability Beyond Attention Visualisation" (Chefer et al.):

  • Hook the LAST transformer block's output (shape: B × (N_patches + N_reg) × C)
  • Compute gradients of the scalar output w.r.t. those activations
  • Weight each patch-token channel by its gradient (mean over channel dim)
  • Reshape the (H_patches × W_patches) map and upsample to image size

This gives a coarse saliency map highlighting retinal regions that drove the
DR score, visualised as a semi-transparent jet heatmap overlay.
"""

import numpy as np
import cv2
import torch
import torch.nn as nn


class ViTGradCAM:
    """
    Hooks into the last transformer block of a timm ViT model and produces
    a GradCAM-style saliency map.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients:   torch.Tensor | None = None
        self._handle_fwd = None
        self._handle_bwd = None
        self._register_hooks()

    # ------------------------------------------------------------------
    def _register_hooks(self) -> None:
        """Attach forward + backward hooks to the last ViT block."""
        last_block = self.model.vit.blocks[-1]

        def save_activation(module, input, output):
            # output: (B, N_tokens, C)
            self._activations = output.detach()

        def save_gradient(module, grad_input, grad_output):
            # grad_output[0]: (B, N_tokens, C)
            self._gradients = grad_output[0].detach()

        self._handle_fwd = last_block.register_forward_hook(save_activation)
        self._handle_bwd = last_block.register_full_backward_hook(save_gradient)

    # ------------------------------------------------------------------
    def remove_hooks(self) -> None:
        """Clean up hooks after use (prevents memory leaks)."""
        if self._handle_fwd:
            self._handle_fwd.remove()
        if self._handle_bwd:
            self._handle_bwd.remove()

    # ------------------------------------------------------------------
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_image_np: np.ndarray,
    ) -> np.ndarray:
        """
        Run forward + backward pass and produce an overlay image.

        Args:
            input_tensor    : (1, 3, H, W) preprocessed model input
            target_image_np : (H, W, 3) uint8 RGB — the image to overlay on
                              (typically the Graham-processed image)

        Returns:
            overlay: (H, W, 3) uint8 RGB — original image with heatmap blended
        """
        device = next(self.model.parameters()).device
        x = input_tensor.to(device).requires_grad_(True)

        self.model.eval()
        self.model.zero_grad()

        score = self.model(x)            # scalar [0, 4]
        score.backward()                 # populate self._gradients

        activations = self._activations  # (1, N_tokens, C)
        gradients   = self._gradients    # (1, N_tokens, C)

        if activations is None or gradients is None:
            raise RuntimeError("Hooks didn't capture activations/gradients.")

        # ── Identify patch tokens (skip cls + register tokens) ────────
        num_patches = self.model.vit.patch_embed.num_patches  # e.g. 729 for 384/14²
        # timm's DINOv2-reg puts register tokens BEFORE patch tokens in some
        # versions, but after cls in others.  The safest approach: take the
        # last `num_patches` tokens.
        patch_act  = activations[0, -num_patches:, :]  # (P, C)
        patch_grad = gradients[0,  -num_patches:, :]   # (P, C)

        # ── Weight activations by gradients (mean over channel) ───────
        weights = patch_grad.mean(dim=-1)               # (P,)
        cam = (weights.unsqueeze(-1) * patch_act).sum(dim=-1)  # (P,)
        cam = torch.relu(cam)                           # keep only positive

        # ── Reshape to 2-D spatial map ─────────────────────────────────
        gs = int(num_patches ** 0.5)                    # e.g. 27
        cam_2d = cam.reshape(gs, gs).cpu().numpy()

        # ── Normalise & upsample to image size ────────────────────────
        if cam_2d.max() > 0:
            cam_2d = cam_2d / cam_2d.max()
        H, W = target_image_np.shape[:2]
        cam_up = cv2.resize(cam_2d, (W, H), interpolation=cv2.INTER_CUBIC)
        cam_up = np.clip(cam_up, 0, 1)

        # ── Heatmap overlay ───────────────────────────────────────────
        heatmap = cv2.applyColorMap(
            (cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(target_image_np, 0.55, heatmap_rgb, 0.45, 0)
        return overlay.astype(np.uint8)
