"""Standard-library JSON cache shared by the two Conda environments."""
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .detection_schema import validate

CACHE = Path(__file__).resolve().parents[1] / "outputs" / "yolo_cache"


def _path(image_id, cache_dir):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
        raise ValueError("image_id must contain only letters, digits, underscores or hyphens")
    return Path(cache_dir) / f"{image_id}.json"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            delete=False) as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)


def save_detection_cache(image_id, result, model, cache_dir=CACHE):
    validate(result)
    write_json(_path(image_id, cache_dir), {"model": model, **result})


def load_detection_cache(image_id, *, prompts=None, model=None, cache_dir=CACHE):
    try:
        entry = json.loads(_path(image_id, cache_dir).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    validate(entry)
    if prompts is not None and entry["prompts"] != list(prompts):
        return None
    if model is not None and entry["model"] != model:
        return None
    return entry
