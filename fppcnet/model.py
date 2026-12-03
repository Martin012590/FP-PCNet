"""3-D DenseNet LIM, explicit CS-MAT tokenization, shared-scale GIM and MMCF.

The manuscript does not uniquely specify an implementation. See
IMPLEMENTATION_NOTES.md for each resolved ambiguity and each preset.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    classes: int = 3
    channels: tuple = (256, 512, 1024, 1024)
    blocks: tuple = (6, 12, 24, 16)
    growth: int = 32
    stem_channels: int = 64
    stem_kernel: int = 7  # 70^3 -> 64^3, stride 1, no padding
    embedding: int = 1728
    depth: int = 12
    heads: int = 8
    ffn: int = 2048
    grid: int = 4
    tokenization: str = "channel"
    shared_transformer: bool = True
    dropout: float = 0.1
    checkpoint_layers: bool = True
    fusion: str = "all"
    hint_dim: int = 256

    def __post_init__(self):
        self.channels = tuple(self.channels)
        self.blocks = tuple(self.blocks)
        if len(self.channels) != 4 or len(self.blocks) != 4:
            raise ValueError("Exactly four LIM stages are required")
        if self.embedding % self.heads:
            raise ValueError("embedding must be divisible by heads")
        if self.tokenization not in ("spatial", "channel"):
            raise ValueError("tokenization must be spatial or channel")
        if self.fusion not in ("all", "gim", "final_lim_gim"):
            raise ValueError("Unknown fusion mode")

    def to_dict(self):
        return asdict(self)


class DenseLayer(nn.Module):
    def __init__(self, channels, growth):
        super().__init__()
        self.bottleneck = nn.Sequential(nn.BatchNorm3d(channels), nn.ReLU(),
                                        nn.Conv3d(channels, growth * 4, 1, bias=False))
        self.conv = nn.Sequential(nn.BatchNorm3d(growth * 4), nn.ReLU(),
                                  nn.Conv3d(growth * 4, growth, 3, padding=1, bias=False))

    def forward(self, x):
        h = self.bottleneck(x)
        y = self.conv(h)
        return torch.cat((x, y), dim=1)


class DenseBlock(nn.Module):
    def __init__(self, cin, cout, layers, growth):
        super().__init__()
        self.layers = nn.Sequential(*[DenseLayer(cin + i * growth, growth)
                                      for i in range(layers)])
        actual = cin + layers * growth
        self.projection = nn.Identity() if actual == cout else nn.Conv3d(actual, cout, 1)

    def forward(self, x):
        return self.projection(self.layers(x))


class ClassifierHead(nn.Module):
    def __init__(self, cin, hint_dim, classes):
        super().__init__()
        self.project = nn.Sequential(nn.Conv3d(cin, hint_dim, 1, bias=False), nn.ReLU())
        self.classifier = nn.Linear(hint_dim, classes)

    def forward(self, x):
        hint = F.adaptive_avg_pool3d(self.project(x), 1).flatten(1)
        return self.classifier(hint), hint


class LIM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, cfg.stem_channels, cfg.stem_kernel, bias=False),
                                  nn.BatchNorm3d(cfg.stem_channels), nn.ReLU())
        stages, transitions = [], []
        cin = cfg.stem_channels
        for i, (cout, count) in enumerate(zip(cfg.channels, cfg.blocks)):
            stages.append(DenseBlock(cin, cout, count, cfg.growth))
            if i < 3:
                reduced = cout // 2
                transitions.append(nn.Sequential(nn.BatchNorm3d(cout), nn.ReLU(),
                                                  nn.Conv3d(cout, reduced, 1, bias=False),
                                                  nn.AvgPool3d(2)))
                cin = reduced
        self.stages = nn.ModuleList(stages)
        self.transitions = nn.ModuleList(transitions)
        self.heads = nn.ModuleList([ClassifierHead(c, cfg.hint_dim, cfg.classes)
                                   for c in cfg.channels])

    def forward(self, x, classify=True):
        x = self.stem(x)
        features, logits, hints = [], [], []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            features.append(x)
            if classify:
                q, h = self.heads[i](x)
                logits.append(q)
                hints.append(h)
            if i < 3:
                x = self.transitions[i](x)
        return {"features": features, "logits": logits, "hints": hints}


class CSMAT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mode, self.grid = cfg.tokenization, cfg.grid
        # Spatial: B,C,g,g,g -> B,g^3,C -> B,g^3,d.
        # Channel (Figure 4): B,C,g,g,g -> B,C,g^3 -> B,C,d.
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(c if self.mode == "spatial" else cfg.grid ** 3,
                                    cfg.embedding), nn.GELU(),
                          nn.Linear(cfg.embedding, cfg.embedding)) for c in cfg.channels])
        # Learned channel-wise filtering after trilinear upsampling for F4.
        self.deep_filter = nn.Conv3d(cfg.channels[-1], cfg.channels[-1], 3,
                                     padding=1, groups=cfg.channels[-1])

    def forward(self, features):
        result = []
        for i, (x, project) in enumerate(zip(features, self.projections)):
            if i == 3:
                x = self.deep_filter(F.interpolate(x, (self.grid,) * 3,
                                                  mode="trilinear", align_corners=False))
            else:
                x = F.adaptive_avg_pool3d(x, self.grid)
            x = x.flatten(2)
            if self.mode == "spatial":
                x = x.transpose(1, 2)
            result.append(project(x))
        return result


class SharedViTEncoder(nn.Module):
    """One Transformer encoder shared by all four scale-specific token sets."""
    def __init__(self, cfg, max_tokens):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.embedding))
        self.pos = nn.Parameter(torch.zeros(1, max_tokens + 1, cfg.embedding))
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(
            cfg.embedding, cfg.heads, cfg.ffn, cfg.dropout, activation="gelu",
            batch_first=True, norm_first=True) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.embedding)
        self.checkpoint_layers = cfg.checkpoint_layers
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        b, n, _ = x.shape
        x = torch.cat((self.cls.expand(b, -1, -1), x), 1) + self.pos[:, :n + 1]
        for layer in self.layers:
            if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.norm(x[:, 0])


class ViTBranch(nn.Module):
    """Independent ViT branch retained for explicit non-paper ablations."""
    def __init__(self, cfg, tokens):
        super().__init__()
        self.encoder = SharedViTEncoder(cfg, tokens)
        self.head = nn.Linear(cfg.embedding, cfg.classes)

    def forward(self, x):
        return self.head(self.encoder(x))


class GIM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.align = CSMAT(cfg)
        self.shared = cfg.shared_transformer
        tokens = ([cfg.grid ** 3] * 4 if cfg.tokenization == "spatial" else cfg.channels)
        if self.shared:
            self.encoder = SharedViTEncoder(cfg, max(tokens))
            self.head = nn.Linear(cfg.embedding, cfg.classes)
            self.branches = nn.ModuleList()
        else:
            self.encoder = None
            self.head = None
            self.branches = nn.ModuleList([ViTBranch(cfg, n) for n in tokens])

    def forward(self, features):
        tokens = self.align(features)
        if self.shared:
            scale_cls = [self.encoder(t) for t in tokens]
            global_cls = torch.stack(scale_cls, dim=0).mean(dim=0)
            logits = [self.head(global_cls)]
        else:
            logits = [self.branches[i](t) for i, t in enumerate(tokens)]
        return {"logits": logits, "token_shapes": [tuple(t.shape) for t in tokens]}


class FPPCNet(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.lim, self.gim = LIM(self.cfg), GIM(self.cfg)

    def freeze_lim(self):
        self.lim.requires_grad_(False)
        self.lim.eval()

    def train(self, mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.lim.parameters()):
            self.lim.eval()
        return self

    def forward(self, x, stage="full"):
        if stage not in ("lim", "gim", "full"):
            raise ValueError("stage must be lim, gim or full")
        if stage == "gim":
            with torch.no_grad():
                local = self.lim(x)
        else:
            local = self.lim(x)
        if stage == "lim":
            return local
        global_result = self.gim(local["features"])
        qs = global_result["logits"]
        if self.cfg.fusion == "all":
            qs = local["logits"] + qs
        elif self.cfg.fusion == "final_lim_gim":
            qs = local["logits"][-1:] + qs
        probs = torch.stack([q.float().softmax(-1) for q in qs]).mean(0)
        return {"probabilities": probs, "lim_logits": local["logits"],
                "gim_logits": global_result["logits"],
                "feature_shapes": [tuple(f.shape) for f in local["features"]],
                "token_shapes": global_result["token_shapes"], "fusion_branches": len(qs)}


def self_distillation_loss(out, labels, alpha=0.5, hint_weight=0.5, temperature=1.0,
                           enabled=True):
    logits, hints = out["logits"], out["hints"]
    # Teacher must receive its own CE gradient; teacher targets are detached.
    teacher_ce = F.cross_entropy(logits[-1], labels)
    if not enabled:
        return teacher_ce
    target = (logits[-1].detach().float() / temperature).softmax(-1)
    teacher_hint = F.normalize(hints[-1].detach().float(), dim=1)
    losses = []
    for q, h in zip(logits[:-1], hints[:-1]):
        ce = F.cross_entropy(q, labels)
        kl = F.kl_div((q.float() / temperature).log_softmax(-1), target,
                      reduction="batchmean") * temperature ** 2
        hint = (F.normalize(h.float(), dim=1) - teacher_hint).square().sum(1).mean()
        losses.append((1 - alpha) * ce + alpha * kl + hint_weight * hint)
    return teacher_ce + torch.stack(losses).sum()
