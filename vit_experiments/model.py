"""Vision Transformer for 28x28 grayscale images (trained from scratch)."""
import torch
import torch.nn as nn


class ViT(nn.Module):
    """Image -> non-overlapping p x p patches -> linear embedding (dim) + [CLS] token + learned
    position embeddings -> L pre-LayerNorm encoder blocks (h heads, MLP ratio 2, GELU)
    -> LayerNorm -> [CLS] -> FC 8. Patches are cut by reshaping, so no convolution is used."""

    def __init__(self, patch=4, dim=128, depth=6, heads=4, dropout=0.0, mlp_ratio=2,
                 num_classes=8, img=28):
        super().__init__()
        self.patch = patch
        n_patches = (img // patch) ** 2
        self.embed = nn.Linear(patch * patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)
        block = nn.TransformerEncoderLayer(dim, heads, mlp_ratio * dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        b, p = x.shape[0], self.patch
        x = x.unfold(2, p, p).unfold(3, p, p).reshape(b, -1, p * p)    # B x patches x p*p
        x = torch.cat([self.cls.expand(b, -1, -1), self.embed(x)], 1) + self.pos
        x = self.encoder(self.drop(x))
        return self.head(self.norm(x[:, 0]))


def build(cfg):
    return ViT(cfg["patch"], cfg["dim"], cfg["depth"], cfg["heads"], cfg["dropout"])
