"""Trace the LLaVA pad/resize/crop path and map continuous xyxy box edges."""
from unittest.mock import patch

import numpy as np


def trace_clip_preprocessing(image, processor, config):
    """Return the actual RGB crop, geometry metadata and normalized pixels."""
    from PIL import Image
    from models.llava_model import process_images

    aspect = getattr(config, "image_aspect_ratio", None)
    if aspect not in (None, "pad", "square"):
        raise ValueError(f"Unsupported LLaVA aspect mode: {aspect}")
    image = image.convert("RGB")
    observed = {}
    preprocess, resize, crop = processor.preprocess, processor.resize, processor.center_crop

    def capture_input(pixels, *args, **kwargs):
        first = pixels[0] if isinstance(pixels, list) else pixels
        observed["padded"] = first.size
        return preprocess(pixels, *args, **kwargs)

    def capture_resize(*args, **kwargs):
        result = resize(*args, **kwargs)
        observed["resized"] = result
        return result

    def capture_crop(*args, **kwargs):
        result = crop(*args, **kwargs)
        observed["cropped"] = result
        return result

    # Calling processor(...) uses preprocess, so this traces both aspect branches.
    with patch.object(processor, "preprocess", capture_input), patch.object(
        processor, "resize", capture_resize
    ), patch.object(processor, "center_crop", capture_crop):
        tensor = process_images([image], processor, config)

    pw, ph = observed["padded"]
    rw, rh = observed.get("resized", np.empty((ph, pw, 0))).shape[1::-1]
    rgb = observed.get("cropped", observed.get("resized"))
    if rgb is None:
        rgb = np.asarray(image)
    cw, ch = rgb.shape[1::-1]
    if rgb.ndim != 3 or rgb.shape[2] != 3 or tuple(tensor.shape) != (1, 3, ch, cw):
        raise ValueError("Expected one RGB CLIP input")
    px, py = (pw - image.width) // 2, (ph - image.height) // 2
    # Transformers 4.37.2 center_crop uses these integer offsets. When the
    # crop exceeds the resized extent it zero-pads and clips the slice.
    cx, cy = (rw - cw) // 2, (rh - ch) // 2
    # In the odd undersized case the effective origin is -floor(pad/2).
    cx, cy = max(cx, -(max(cw-rw, 0)//2)), max(cy, -(max(ch-rh, 0)//2))
    sx, sy = rw / pw, rh / ph
    metadata = {
        "original_size": list(image.size), "aspect_mode": aspect,
        "padded_size": [pw, ph], "pad_left_top": [px, py],
        "resized_size": [rw, rh], "crop_origin_xy": [cx, cy],
        "clip_input_size": [cw, ch], "scale_xy": [sx, sy],
        "offset_xy": [px*sx-cx, py*sy-cy],
        "resample": int(processor.resample),
    }
    return Image.fromarray(rgb), metadata, tensor


def transform_boxes_to_clip(boxes, metadata):
    """Map xyxy edges, clip to the output, and keep degenerate boxes aligned."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] < boxes[:, :2]):
        raise ValueError("Invalid xyxy boxes")
    scale = np.tile(metadata["scale_xy"], 2)
    offset = np.tile(metadata["offset_xy"], 2)
    return np.clip(boxes * scale + offset, 0, np.tile(metadata["clip_input_size"], 2))
