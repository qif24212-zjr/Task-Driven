"""Local FP16 LLaVA-1.5 inference with its original CLIP vision tower."""
from functools import lru_cache
from pathlib import Path
import sys

import torch
from PIL import Image
from transformers import AutoTokenizer

PROJECT = Path(__file__).resolve().parents[1]
MODEL_CACHE = Path("./model_cache")
CHECKPOINT = MODEL_CACHE / "llava-v1.5-7b"
VISION_CHECKPOINT = MODEL_CACHE / "clip-vit-large-patch14-336"
VISION_REPO = "openai/clip-vit-large-patch14-336"
QUESTION = "Describe this image in detail."

sys.path.insert(0, str(PROJECT / "third_party" / "LLaVA"))
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM


@lru_cache(maxsize=1)
def load_model():
    """Load the full checkpoint once per process and resolve CLIP locally."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this FP16 inference setup")
    if not (VISION_CHECKPOINT / "pytorch_model.bin").is_file():
        raise FileNotFoundError(VISION_CHECKPOINT / "pytorch_model.bin")

    config = LlavaConfig.from_pretrained(CHECKPOINT, local_files_only=True)
    if config.mm_vision_tower != VISION_REPO:
        raise ValueError(f"Unexpected checkpoint vision tower: {config.mm_vision_tower}")
    config.mm_vision_tower = str(VISION_CHECKPOINT)

    tokenizer = AutoTokenizer.from_pretrained(
        CHECKPOINT, use_fast=False, local_files_only=True
    )
    model, loading = LlavaLlamaForCausalLM.from_pretrained(
        CHECKPOINT,
        config=config,
        torch_dtype=torch.float16,
        device_map="cuda",
        low_cpu_mem_usage=True,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Incomplete LLaVA checkpoint load: {loading}")
    tower = model.get_vision_tower()
    tower.load_model(device_map="cuda")
    tower.to(device=model.device, dtype=torch.float16)
    model.eval()
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError("Tokenizer and checkpoint vocabulary sizes differ")
    return tokenizer, model


def preprocess_image(image: Image.Image):
    """Apply the official LLaVA/CLIP preprocessing and move pixels to CUDA."""
    _, model = load_model()
    tower = model.get_vision_tower()
    pixels = process_images([image.convert("RGB")], tower.image_processor, model.config)
    return pixels.to(device=tower.device, dtype=tower.dtype)


@torch.inference_mode()
def encode_image(image: Image.Image):
    """Encode an image into projected tokens for the language model."""
    _, model = load_model()
    return model.encode_images(preprocess_image(image))


@torch.inference_mode()
def get_visual_features(image: Image.Image):
    """Return raw CLIP states, selected patch features and projected features."""
    _, model = load_model()
    tower = model.get_vision_tower()
    pixels = preprocess_image(image)
    outputs = tower.vision_tower(pixels, output_hidden_states=True)
    patches = tower.feature_select(outputs)
    return {
        "pixels": pixels,
        "last": outputs.hidden_states[-1],
        "penultimate": outputs.hidden_states[-2],
        "patch": patches,
        "projected": model.get_model().mm_projector(patches),
    }


@torch.inference_mode()
def generate(image: Image.Image, question: str, *, max_new_tokens: int = 192):
    """Generate a greedy answer using the official LLaVA v1 conversation format."""
    tokenizer, model = load_model()
    conversation = conv_templates["llava_v1"].copy()
    conversation.append_message(conversation.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{question}")
    conversation.append_message(conversation.roles[1], None)
    ids = tokenizer_image_token(
        conversation.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(model.device)
    output = model.generate(
        ids,
        images=preprocess_image(image),
        image_sizes=[image.size],
        do_sample=False,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def peak_memory_mib():
    return {
        "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
