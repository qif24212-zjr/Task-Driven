"""Official YOLO-World V2-L inference in the isolated yolo_world environment."""
from functools import lru_cache
import math
from pathlib import Path
import sys

import torch
from mmcv.transforms import Compose
from mmyolo.registry import MODELS
from mmengine.registry import init_default_scope
from mmdet.utils import get_test_pipeline_cfg
from mmengine.config import Config

from .cache import write_json
from .detection_schema import validate

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "third_party" / "YOLO-World"
CONFIG = SOURCE / "configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py"
WEIGHTS = Path("./model_cache/yolo-world-l")
CHECKPOINT = WEIGHTS / "yolo_world_v2_l_obj365v1_goldg_cc3mv2_pretrain-2f3a4a22.pth"
MODEL_METADATA = {
    "source_commit": "e723fc723c020f2a1def589d4f58345a368eae48",
    "checkpoint_revision": "4340b03f4f59f46279a6581bbb818e0f77765d4d",
    "checkpoint_sha256": "2f3a4a2289ed19974477763f729c47713afecfc0857372e6b430b45dd882c2519",
    "text_encoder_revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "config": str(CONFIG.relative_to(PROJECT)),
    "checkpoint": str(CHECKPOINT),
    "score_threshold": 0.1,
    "max_detections": 100,
}


class Detector:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("YOLO-World requires CUDA")
        sys.path.insert(0, str(SOURCE))
        config = Config.fromfile(str(CONFIG))
        config.model.backbone.text_model.model_name = str(WEIGHTS / "clip-text")
        init_default_scope(config.get("default_scope", "mmyolo"))
        self.model = MODELS.build(config.model)
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        state = checkpoint["state_dict"]
        self.model.load_state_dict(state, strict=True)
        self.model.to("cuda:0").eval()
        self.pipeline = Compose(get_test_pipeline_cfg(config))
        self.prompts = ()
        self.transform = None

    @torch.inference_mode()
    def set_text_prompts(self, prompts):
        if isinstance(prompts, str):
            raise ValueError("Provide a sequence of prompts")
        names = tuple(p.strip() for p in prompts)
        if not names or not all(names) or len(set(names)) != len(names):
            raise ValueError("Prompts must be nonempty and distinct")
        if names != self.prompts:
            self.texts = [[p] for p in names] + [[" "]]
            self.model.reparameterize(self.texts)
            self.prompts = names

    @torch.inference_mode()
    def detect(self, image, prompts):
        self.set_text_prompts(prompts)
        data = self.pipeline(dict(img_id=0, img_path=str(image), texts=self.texts))
        sample = data["data_samples"]
        meta = sample.metainfo
        height, width = meta["ori_shape"][:2]
        self.transform = {
            "input_shape": list(data["inputs"].shape[-2:]),
            "scale_factor": list(meta["scale_factor"]),
            "pad_param": [float(x) for x in meta.get("pad_param", ())],
            "output_coordinates": "original image pixels, rescale=True",
            "head_score_threshold": float(self.model.bbox_head.test_cfg.score_thr),
            "nms_iou_threshold": float(self.model.bbox_head.test_cfg.nms.iou_threshold),
        }
        pred = self.model.test_step(dict(inputs=data["inputs"].unsqueeze(0),
                                         data_samples=[sample]))[0].pred_instances
        keep = (pred.scores > MODEL_METADATA["score_threshold"]) & (pred.labels < len(self.prompts))
        pred = pred[keep]
        pred = pred[pred.scores.argsort(descending=True)[:MODEL_METADATA["max_detections"]]].cpu()
        result = {"image_width": width, "image_height": height, "prompts": list(self.prompts),
                  "detections": []}
        for box, confidence, index in zip(pred.bboxes.tolist(), pred.scores.tolist(), pred.labels.tolist()):
            if not all(math.isfinite(value) for value in box):
                raise RuntimeError("YOLO-World produced a nonfinite box")
            x1, y1, x2, y2 = box
            box = [max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)]
            if box[0] < box[2] and box[1] < box[3]:
                result["detections"].append(dict(label=self.prompts[index], confidence=confidence,
                                                 bbox_xyxy=box))
        validate(result)
        return result


@lru_cache(maxsize=1)
def load_detector():
    return Detector()


def set_text_prompts(prompts):
    load_detector().set_text_prompts(prompts)


def detect(image, prompts):
    return load_detector().detect(image, prompts)


def save_detections(result, output_path):
    validate(result)
    write_json(output_path, result)
