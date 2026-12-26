import json
import os
import re
import subprocess

from PIL import Image
import torch
from transformers import AutoTokenizer, CLIPTextModel
from transformers.cache_utils import DynamicCache

from data_processing.coordinate_transform import trace_clip_preprocessing
from data_processing.cue_extractor import extract_cues
from data_processing.patch_iou import build_grounding_matrix
from models.importance_predictor_v2 import QueryImportancePredictor
from models.llava_model import (
    DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX, MODEL_CACHE, conv_templates,
    load_model, preprocess_image, tokenizer_image_token,
)
from models.semantic_encoder import FrozenSemanticEncoder
from pipeline.topk import global_topk

LIMIT = 32
OPTIONS = "ABCDE"
TEXT_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

TEMPLATE = (
    'Identify one to three concrete objects or regions explicitly referenced by the question. '
    'Avoid guessing possible answers, alternative objects or abstract attributes. '
    'For each object use a short noun phrase. Return only JSON, for example '
    '[{"cue":"color of the bus","prompt":"bus"}]. Question: {question}'
)

class Engine:
    def __init__(self):
        self.tok,self.model=load_model()
        self.net=self.model.get_model()
        self.lv=None
        self.extent=0
        def rotary(m,args,kwargs):
            kwargs['seq_len']=max(kwargs['seq_len'],self.extent)
            return args,kwargs
        self.handles=[l.self_attn.rotary_emb.register_forward_pre_hook(rotary,with_kwargs=True) for l in self.net.layers]

    def close(self):
        for h in self.handles:h.remove()

    def prompt(self,row):
        conv=conv_templates['llava_v1'].copy()
        conv.append_message(conv.roles[0],DEFAULT_IMAGE_TOKEN+'\n'+row['question'])
        conv.append_message(conv.roles[1],None)
        ids=tokenizer_image_token(conv.get_prompt(),self.tok,IMAGE_TOKEN_INDEX,return_tensors='pt')
        b=ids.tolist().index(IMAGE_TOKEN_INDEX)
        t=self.net.embed_tokens(ids[ids!=IMAGE_TOKEN_INDEX].cuda())
        return t,b

def finite(tensor, shape):
    if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
        raise RuntimeError(f"Expected finite {shape}, got {tuple(tensor.shape)}")
    return tensor

def prompt(row):
    choices = "\n".join(f"({letter}) {choice}" for letter, choice in zip(OPTIONS, row["choices"]))
    hint = f"\nContext: {row['hint']}" if row["hint"] else ""
    return f"{row['question']}{hint}\n{choices}\nAnswer with the option's letter from the given choices directly."

def decode(engine, text, visual, keep_tokens):
    embedded, pos = engine.prompt({"question": text})
    state = torch.cat([embedded[:pos], visual, embedded[pos:]])[None]
    length = state.shape[1]
    engine.extent = length
    positions = torch.arange(length, device=state.device)[None]
    cache = DynamicCache()
    generated = []
    layer_counts = []
    for step in range(LIMIT):
        for idx, layer in enumerate(engine.net.layers):
            width = state.shape[1]
            mask = None
            if step == 0:
                layer_counts.append(width - len(embedded))
                mask = torch.full((1, 1, width, width), torch.finfo(state.dtype).min,
                                  device=state.device, dtype=state.dtype).triu_(1)
            state = layer(state, attention_mask=mask, position_ids=positions,
                          past_key_value=cache, output_attentions=False, use_cache=True)[0]
            if cache.get_seq_length(idx) != length + step:
                raise RuntimeError("Unexpected KV cache length")
        logits = engine.model.lm_head(engine.net.norm(state[:, -1]))
        if not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite answer logits")
        token = logits.argmax(-1)
        generated.append(token)
        if token.item() == engine.tok.eos_token_id:
            break
        state = engine.net.embed_tokens(token)[None]
        positions = positions[:, -1:] + 1
        engine.extent += 1
    answer = engine.tok.decode(torch.cat(generated), skip_special_tokens=True).strip()
    if not answer or layer_counts != [keep_tokens] * len(engine.net.layers):
        raise RuntimeError("Empty answer or invalid attention-layer token counts")
    return answer, layer_counts

def parse_cue_pairs(raw):
    """Recover the generated cue objects in their original order."""
    pairs = []
    seen = set()
    for fragment in re.findall(r"\{[^{}]*\}", raw):
        try:
            item = json.loads(fragment)
        except ValueError:
            fields = {
                key: re.search(r'"' + key + r'"\s*:\s*("(?:[^"\\]|\\.)*")', fragment)
                for key in ("cue", "prompt")
            }
            if not fields["cue"]:
                continue
            item = {key: json.loads(match[1]) for key, match in fields.items() if match}
        cue = item.get("cue")
        if not isinstance(cue, str) or not cue.strip():
            continue
        detector_prompt = item.get("prompt")
        pair = (cue.strip(), detector_prompt.strip()
                if isinstance(detector_prompt, str) and detector_prompt.strip() else cue.strip())
        identity = tuple(value.casefold() for value in pair)
        if identity not in seen:
            pairs.append(pair)
            seen.add(identity)
        if len(pairs) == 3:
            break
    return pairs


def generate_cues(engine, question):
    attempts = (
        ("", 160),
        (" Return a valid JSON list with exactly one concrete noun phrase and a non-empty prompt.", 256),
        (" Return only a single JSON object with cue and prompt strings, both nonempty.", 256),
    )
    for suffix, limit in attempts:
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], TEMPLATE.replace("{question}", question) + suffix)
        conv.append_message(conv.roles[1], None)
        ids = engine.tok(conv.get_prompt(), return_tensors="pt").input_ids.to(engine.model.device)
        output = engine.model.generate(ids, pad_token_id=engine.tok.eos_token_id,
                                       do_sample=False, max_new_tokens=limit, num_beams=1)
        pairs = parse_cue_pairs(engine.tok.decode(output[0], skip_special_tokens=True))
        if pairs:
            return pairs
    raise ValueError("Cue generation returned no valid cue.")


def detect(image, prompts):
    worker = os.environ.get("YOLO_PYTHON")
    if not worker:
        raise RuntimeError("Set YOLO_PYTHON to the isolated YOLO-World Python interpreter.")
    request = json.dumps({"image": str(image), "prompts": list(dict.fromkeys(prompts))})
    response = subprocess.run([worker, "-u", "-m", "pipeline.m66_yolo_worker"],
                              input=request + "\n", stdout=subprocess.PIPE, text=True, check=True)
    ready, result = map(json.loads, response.stdout.splitlines())
    if not ready.get("ready"):
        raise RuntimeError("YOLO-World worker failed to initialize.")
    return result["detection"]


@torch.inference_mode()
def infer(image_path, question, hint, choices, checkpoint, keep_tokens):
    engine = Engine()
    try:
        text_path = MODEL_CACHE / "yolo-world-l" / "clip-text"
        tokenizer = AutoTokenizer.from_pretrained(text_path, local_files_only=True)
        text_model = CLIPTextModel.from_pretrained(text_path, local_files_only=True).eval()

        def pool(net, texts):
            return net(**tokenizer(texts, padding=True, truncation=True, max_length=77,
                                   return_tensors="pt")).pooler_output

        pairs = []
        for cue, detector_prompt in generate_cues(engine, question):
            ids = tokenizer(detector_prompt, add_special_tokens=False).input_ids
            if len(ids) > 75:
                detector_prompt = tokenizer.decode(ids[:75], skip_special_tokens=True).strip()
            pairs.append((cue, detector_prompt))
        cues = extract_cues("image", question, lambda _: pairs)
        prompts = [cue.detector_prompt for cue in cues]
        detection = detect(image_path, prompts)
        tower = engine.model.get_vision_tower()
        with Image.open(image_path) as image:
            _, geometry, _ = trace_clip_preprocessing(image, tower.image_processor, engine.model.config)
            patches = finite(tower(preprocess_image(image)), (1, 576, 1024))

        prior = torch.from_numpy(build_grounding_matrix(detection, geometry, prompts=prompts))
        prior = finite(prior, (576, len(cues))).to(patches.device)
        semantic_encoder = FrozenSemanticEncoder(
            text_model, pool, model_id="openai/clip-vit-base-patch32", revision=TEXT_REVISION)
        semantic, _ = semantic_encoder(cues)
        query = pool(text_model, [question])
        predictor = QueryImportancePredictor().to(patches.device).eval()
        predictor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        scores = predictor(patches, query.to(patches.device),
                           semantic.to(patches.device)[None], prior[None])
        selected, indices = global_topk(patches, finite(scores, (1, 576)), keep_tokens)
        projector = engine.net.mm_projector
        visual = projector(selected.to(next(projector.parameters()).dtype))[0]
        display = prompt({"question": question, "hint": hint, "choices": choices}) if choices else question
        answer, _ = decode(engine, display, finite(visual, (keep_tokens, 4096)), keep_tokens)
        return {"answer": answer, "retained_tokens": keep_tokens,
                "patch_indices": indices[0].tolist(), "detector_prompts": prompts}
    finally:
        engine.close()
