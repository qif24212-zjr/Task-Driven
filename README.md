# Task-Driven Visual Token Pruning for Image Reasoning 🚀
Our project builds a robust multimodal predictor upon the LLaVA architecture by incorporating semantic representations, YOLO-based object cues, and mask-based visual tokens. The pipeline consists of:

1. **Data Processing:** Extracting visual features, generating YOLO bounding boxes, and creating semantic masks.
2. **Token Generation:** Mapping questions to concepts and building token labels for multimodal alignment.
3. **Training:** Training a lightweight predictor to align visual tokens (including global/mask/semantic tokens) with the LLaVA language model.
4. **Evaluation:** Evaluating the model on multiple multimodal benchmarks (e.g., ScienceQA, VQAv2, MME) and benchmarking inference speed.

The framework is designed for efficient multimodal reasoning, utilizing both visual and textual cues.

#  1. Installation ⚙️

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

## Potential Issues
1.Missing packages: If you encounter `ModuleNotFoundError`, make sure all required dependencies are installed in the active environment.

2.CUDA compatibility: Ensure that your PyTorch installation is compatible with your CUDA environment.

3.Configuration paths: Check that the dataset paths and pretrained checkpoint paths (e.g., `predictor.pth`) are correctly set before running experiments.

# 2. Repository Structure 📁
```text
Task-Driven Visual Token Pruning for Image Reasoning/
├── run_inference.py                 # Single-image inference CLI
├── scripts/
│   └── m66_yolo_worker.py            # YOLO-World-L worker
├── src/
│   ├── inference.py                 # Cue-to-answer inference pipeline
│   ├── grounding/
│   │   ├── cache.py                 # Detection cache utilities
│   │   ├── coordinate_transform.py  # Box alignment with CLIP preprocessing
│   │   ├── cue_extractor.py         # Query-aware semantic cues
│   │   ├── detection_schema.py      # Detection result validation
│   │   ├── patch_grid.py            # CLIP patch grid
│   │   ├── patch_iou.py             # Patch-level spatial grounding prior
│   │   └── yolo_world_detector.py   # YOLO-World-L detector adapter
│   ├── models/
│   │   ├── importance_predictor_v2.py  # Visual token importance scoring
│   │   ├── llava_model.py              # LLaVA and CLIP loading
│   │   └── semantic_encoder.py        # Cue text embeddings
│   └── pruning/
│       └── topk.py                   # Global Top-K token selection
├── .gitignore
├── requirements.txt                 # Main inference environment
├── requirements-yolo.txt            # YOLO worker environment
└── README.md                        # Setup, weight layout, and inference example
```

# 3. Datasets 📦
The following datasets are used in our experiments. Please download them and update the paths in the configuration or script files accordingly.
### VQAv2 (Visual Question Answering v2)
- **Official website:**  http://visualqa.org/ 
### ScienceQA
- **Official repository:** https://scienceqa.github.io.
### MME (Multimodal Evaluation Benchmark)
- **Official repository:** https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation.
- # 4. Support 🛠️

If you meet issues, please open a GitHub issue with:
- Operating system and CUDA version
- Full error log
- Script and command-line arguments

If you need further assistance, please contact **Jiaren Zou** at [jiarenzou@acm.org](mailto:jiarenzou@acm.org).
[project repository](https://github.com/qif24212-zjr/Visual-Token-Pruning-for-Image-Reasoning).
Add confirmed publication metadata when available.
