# Visual Token Pruning for Image Reasoning

Minimal single-image inference for the proposed method. The pipeline generates
query-aware cues, runs YOLO-World-L spatial grounding, builds a patch prior, and
scores CLIP patches using a trained visual importance Predictor. Global Top-K
keeps patches in their original order before LLaVA projection and decoding.

## Installation

Use Linux, Python 3.10 and an NVIDIA driver compatible with CUDA 12.1. From the
repository root, create the main environment and install the pinned packages:

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
mkdir -p third_party
git clone https://github.com/haotian-liu/LLaVA.git third_party/LLaVA
git -C third_party/LLaVA checkout c121f0432da27facab705978f83c4ada465e46fd
~~~

The main environment uses PyTorch 2.1.2+cu121, torchvision 0.16.2+cu121 and
Transformers 4.37.2. The loader imports the pinned LLaVA source directly.

Use a separate environment for the detector worker:

~~~bash
git clone https://github.com/AILab-CVC/YOLO-World.git third_party/YOLO-World
git -C third_party/YOLO-World checkout e723fc723c020f2a1def589d4f58345a368eae48
git -C third_party/YOLO-World submodule update --init --recursive
python3.10 -m venv .venv-yolo
.venv-yolo/bin/python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
.venv-yolo/bin/python -m pip install -r requirements-yolo.txt
export YOLO_PYTHON="$PWD/.venv-yolo/bin/python"
~~~

Build or install full MMCV 2.0.0 with CUDA ops into the worker environment.
For a source build, use CUDA toolkit 12.1, a compatible compiler and C++17
for the Torch 2.1 extension. Build a wheel from the official MMCV v2.0.0 source
with MMCV_WITH_OPS=1 and install that wheel into .venv-yolo. Validate with
.venv-yolo/bin/python -c 'import mmcv.ops' and .venv-yolo/bin/python -m pip check.
The worker uses MMDetection 3.0.0, MMYOLO 0.6.0 and Transformers 4.36.2.

## Model Preparation


Obtain weights and data from their upstream sources under the applicable terms.
Place them under these repository-relative paths:

| Path | Asset |
| --- | --- |
| model_cache/llava-v1.5-7b/ | liuhaotian/llava-v1.5-7b at revision 4481d270cc22fd5c4d1bb5df129622006ccd9234 |
| model_cache/clip-vit-large-patch14-336/ | openai/clip-vit-large-patch14-336 at revision ce19dc912ca5cd21c8a653c79e251e808ccabcd1 |
| model_cache/yolo-world-l/ | YOLO-World V2-L 640 CC-Lite weight yolo_world_v2_l_obj365v1_goldg_cc3mv2_pretrain-2f3a4a22.pth |
| model_cache/yolo-world-l/clip-text/ | openai/clip-vit-base-patch32 at revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 |


Provide the trained V2 Predictor state dict separately, for example
checkpoints/predictor.pt from your formal experiment. The ZIP ships no weights
or training code. The entire pipeline uses the supplied image and question
without a benchmark manifest or precomputed grounding cache.

## Run inference

From the repository root with the primary environment activated:

~~~bash
export YOLO_PYTHON="$PWD/.venv-yolo/bin/python"
python -m pipeline.run_inference --image /path/to/image.jpg   --question "What color is the bus?"   --predictor checkpoints/predictor.pt --keep-tokens 230
~~~

For the ScienceQA multiple-choice prompt, repeat --choice for each answer option
and pass --hint when applicable. The JSON output contains the answer, selected
patch indices and grounding prompts. This is a standalone inference example.
It does not reproduce aggregate benchmark metrics or historical latency runs.

## Repository Structure

```text
Visual-Token-Pruning-for-Image-Reasoning/
├── data_processing/                 # Cue extraction and patch grounding
│   ├── cache.py
│   ├── coordinate_transform.py
│   ├── cue_extractor.py
│   ├── detection_schema.py
│   ├── patch_grid.py
│   ├── patch_iou.py
│   └── yolo_world_detector.py
├── models/                          # Predictor, LLaVA/CLIP, and semantic encoder
│   ├── importance_predictor_v2.py
│   ├── llava_model.py
│   └── semantic_encoder.py
├── pipeline/                        # Single-image inference and selection
│   ├── inference.py
│   ├── m66_yolo_worker.py
│   ├── run_inference.py
│   └── topk.py
├── .gitignore
├── requirements.txt
├── requirements-yolo.txt
└── README.md
```

## Potential Issues

Ensure the worker interpreter can import mmcv.ops, and that model weights and
the Predictor state dict are available in the documented formats. Run the CLI
from the repository root. A CUDA GPU and enough memory for LLaVA and YOLO-World
are required.

## Citation

Cite [Visual Token Pruning for Image Reasoning](https://github.com/qif24212-zjr/Visual-Token-Pruning-for-Image-Reasoning).
