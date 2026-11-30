import torch
import torch.nn as nn
import math

class ClassEmbedder(nn.Module):
    def __init__(self, embed_dim, n_classes=1000, cond_drop_rate=0.1):
        super().__init__()
        
        # TODO: implement the class embeddering layer for CFG using nn.Embedding
        self.embedding = nn.Embedding(n_classes + 1, embed_dim)
        self.cond_drop_rate = cond_drop_rate
        self.num_classes = n_classes
        self.unconditional_class = n_classes

    def forward(self, x):
        if self.cond_drop_rate > 0 and self.training:
            # TODO: implement class drop with unconditional class
            drop = torch.rand(x.shape, device=x.device) < self.cond_drop_rate
            x = torch.where(drop, self.unconditional_class, x)
        
        # TODO: get embedding: N, embed_dim
        c = self.embedding(x)
        return c
