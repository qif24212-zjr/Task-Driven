"""CLIP patch boxes in row-major order, with no CLS token."""
import numpy as np


def create_patch_grid(clip_input_size=(336, 336), patch_size=14):
    width, height = clip_input_size
    if any(type(n) is not int or n <= 0 for n in (width, height, patch_size)):
        raise ValueError("Image and patch sizes must be positive integers")
    if width % patch_size or height % patch_size:
        raise ValueError("Patch size must divide both image dimensions")
    y, x = np.indices((height // patch_size, width // patch_size), dtype=np.float32)
    x, y = x.ravel() * patch_size, y.ravel() * patch_size
    return np.stack((x, y, x + patch_size, y + patch_size), axis=1)
