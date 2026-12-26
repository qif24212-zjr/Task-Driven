import torch
from torch import Tensor


def gather_tokens(tokens: Tensor, indices: Tensor) -> Tensor:
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))


def global_topk(tokens: Tensor, scores: Tensor, k: int = 230) -> tuple[Tensor, Tensor]:
    """Equation (8), with equal scores resolved by original patch index."""
    if tokens.ndim != 3 or scores.shape != tokens.shape[:2] or not 0 < k <= tokens.shape[1]:
        raise ValueError("Expected aligned [B,N,D], [B,N] and 0 < k <= N")
    if not torch.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    indices = scores.argsort(dim=1, descending=True, stable=True)[:, :k].sort(dim=1).values
    return gather_tokens(tokens, indices), indices
