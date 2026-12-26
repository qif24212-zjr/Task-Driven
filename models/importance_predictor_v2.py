"""Query-conditioned patch scoring for M6.6."""
import torch
from torch import nn
from torch.nn import functional as F


class QueryImportancePredictor(nn.Module):
    def __init__(self, visual_dim=1024, text_dim=512, affinity_dim=64):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(visual_dim), nn.Linear(visual_dim, affinity_dim, bias=False))
        self.query = nn.Linear(text_dim, affinity_dim, bias=False)
        self.cue = nn.Linear(text_dim, affinity_dim, bias=False)
        self.score = nn.Sequential(nn.Linear(2*affinity_dim+3, affinity_dim), nn.GELU(),
                                   nn.Linear(affinity_dim, 1))

    def components(self, visual, query, cues, prior, cue_mask=None):
        if (visual.ndim != 3 or query.ndim != 2 or cues.ndim != 3
                or query.shape[0] != visual.shape[0] or cues.shape[0] != visual.shape[0]
                or prior.shape != (visual.shape[0],visual.shape[1],cues.shape[1])):
            raise ValueError("Expected aligned visual, query, cue and prior inputs")
        device=visual.device
        if cue_mask is None:
            cue_mask=torch.ones(cues.shape[:2],dtype=torch.bool,device=device)
        else:
            cue_mask=cue_mask.to(device=device,dtype=torch.bool)
        if cue_mask.shape != cues.shape[:2] or not cue_mask.any(dim=-1).all():
            raise ValueError("Each question must have at least one valid cue")
        v=F.normalize(self.visual(visual.float()).float(),dim=-1)
        q=F.normalize(self.query(query.to(device=device,dtype=torch.float32)).float(),dim=-1)
        c=F.normalize(self.cue(cues.to(device=device,dtype=torch.float32)).float(),dim=-1)
        query_affinity=(v*q[:,None]).sum(-1,keepdim=True)
        cue_affinity=(v @ c.transpose(-1,-2)).float().masked_fill(~cue_mask[:,None],float("-inf"))
        attention=(4.0*cue_affinity).softmax(-1)
        strongest=cue_affinity.max(-1,keepdim=True).values
        grounding=(attention*torch.asinh(32.0*prior.to(device=device,dtype=torch.float32))).sum(-1,keepdim=True)
        weighted_query=8.0*v*q[:,None]
        joined=torch.cat((v*8.0,weighted_query,query_affinity,strongest,grounding),dim=-1)
        scores=self.score(joined).float().sigmoid().squeeze(-1)
        return scores,dict(query_affinity=query_affinity,cue_affinity=strongest,grounding=grounding)

    def forward(self, visual, query, cues, prior, cue_mask=None):
        return self.components(visual,query,cues,prior,cue_mask)[0]
