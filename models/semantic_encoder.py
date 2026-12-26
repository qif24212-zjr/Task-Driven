"""Frozen text features phi(c) prior to the learned projection."""
from collections.abc import Callable, Sequence
import torch
from torch import Tensor, nn

from data_processing.cue_extractor import Cue


class FrozenSemanticEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, encode_text: Callable[[nn.Module, list[str]], Tensor],
                 *, model_id: str, revision: str):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.encode_text = encode_text
        self.model_id, self.revision = model_id, revision

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, cues: Sequence[Cue]) -> tuple[Tensor, tuple[str, ...]]:
        if not cues:
            raise ValueError("At least one cue is required")
        features = self.encode_text(self.encoder, [cue.text for cue in cues])
        if features.ndim != 2 or features.shape[0] != len(cues):
            raise ValueError("Expected one feature vector per cue")
        return features, tuple(cue.cue_id for cue in cues)
