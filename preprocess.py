"""
Graham preprocessing pipeline for retinal fundus images.
Replicates the APTOS 2019 winning preprocessing:
  1. Crop black borders
  2. Circle-crop to retinal disc
  3. Resize to 384×384
  4. Ben Graham illumination normalization (local average subtraction)
"""

import cv2
import numpy as np

HEIGHT, WIDTH = 384, 384


def crop_black_borders(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Remove dark border padding around the retinal image."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not mask.any():
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return img[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]


def circle_crop(img: np.ndarray) -> np.ndarray:
    """
    Fit the image to a square, then mask everything outside the
    inscribed circle (retinal disc boundary).
    """
    img = crop_black_borders(img)
    h, w = img.shape[:2]
    side = max(h, w)
    # Pad to square
    padded = np.zeros((side, side, 3), dtype=img.dtype)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    padded[y_off:y_off+h, x_off:x_off+w] = img
    cx, cy, r = side // 2, side // 2, min(side // 2, side // 2)
    mask = np.zeros((side, side), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 1, -1)
    result = cv2.bitwise_and(padded, padded, mask=mask)
    return crop_black_borders(result)


def graham_normalization(img: np.ndarray, sigma: int = 10) -> np.ndarray:
    """
    Ben Graham illumination normalization:
        output = clip(4 * img - 4 * GaussianBlur(img, sigma) + 128, 0, 255)
    This subtracts the local average colour and adds 128 as a global offset,
    effectively removing low-frequency illumination variation and boosting
    local contrast — critical for lesion visibility.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    normalized = cv2.addWeighted(img, 4, blurred, -4, 128)
    return normalized


def preprocess_pil(pil_image) -> tuple[np.ndarray, np.ndarray]:
    """
    Full pipeline from a PIL image.
    Returns:
        original_resized  — RGB uint8 (384×384), circle-cropped but NOT normalized
        graham_processed  — RGB uint8 (384×384), fully normalized
    """
    img = np.array(pil_image.convert("RGB"))

    # Step 1 & 2: crop + circle mask
    cropped = circle_crop(img)

    # Step 3: resize
    resized = cv2.resize(cropped, (WIDTH, HEIGHT))

    # Step 4: Graham normalization
    graham = graham_normalization(resized)
    graham = np.clip(graham, 0, 255).astype(np.uint8)

    return resized, graham


def preprocess_for_model(pil_image) -> "torch.Tensor":
    """
    Full pipeline → normalized float tensor (1, 3, 384, 384) ready for the model.
    """
    import torch
    _, graham = preprocess_pil(pil_image)
    tensor = torch.from_numpy(graham).float() / 255.0          # [0, 1]
    tensor = tensor.permute(2, 0, 1)                            # CHW
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std  = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    tensor = (tensor - mean) / std                              # [-1, 1]
    return tensor.unsqueeze(0)                                  # BCHW
