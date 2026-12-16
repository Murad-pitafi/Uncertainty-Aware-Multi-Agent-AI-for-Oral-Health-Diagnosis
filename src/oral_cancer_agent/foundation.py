"""
Pretrained foundation backbones fine-tuned with LoRA (or DoRA / AdaLoRA), fused with the risk factors.

  dinov2_b    DINOv2 ViT-B/14 (timm 'vit_base_patch14_dinov2.lvd142m'), 768-d CLS token
  dinov2_l    DINOv2 ViT-L/14 (timm 'vit_large_patch14_dinov2.lvd142m'), 1024-d CLS token
  biomedclip  BiomedCLIP ViT-B/16 image tower (open_clip, hf-hub:microsoft/BiomedCLIP...), 512-d embedding
  vit_b       supervised ViT-B/16 (timm 'vit_base_patch16_384.augreg_in21k_ft_in1k'), 768-d CLS token
  medsiglip   MedSigLIP-448 image tower (transformers, google/medsiglip-448, gated), pooled output

The backbone is frozen; only the low-rank adapters on the attention projections, the risk-factor MLP
and the classifier are trained. Checkpoints store only those trainable tensors, so a fold of DINOv2-L is
a few MB instead of 1.2 GB; the frozen base is rebuilt from the same pretrained weights when loading.
"""
import torch
import torch.nn as nn

FOUNDATION = {
    # name: (loader, LoRA target regex, normalisation mean, std)
    "dinov2_b": ("timm:vit_base_patch14_dinov2.lvd142m", r".*blocks\.\d+\.attn\.(qkv|proj)",
                 (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "dinov2_l": ("timm:vit_large_patch14_dinov2.lvd142m", r".*blocks\.\d+\.attn\.(qkv|proj)",
                 (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "biomedclip": ("openclip:hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                   r".*trunk\.blocks\.\d+\.attn\.(qkv|proj)",
                   (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    # supervised ViT-B/16 (ImageNet-21k -> 1k, AugReg): same architecture family as DINOv2, label-supervised
    # pretraining instead of self-supervised -> isolates what the pretraining objective buys
    "vit_b": ("timm:vit_base_patch16_384.augreg_in21k_ft_in1k", r".*blocks\.\d+\.attn\.(qkv|proj)",
              (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    # DINOv3 (Meta 2025, successor of DINOv2), ViT-B/16 with RoPE and 4 register tokens
    "dinov3_b": ("timm:vit_base_patch16_dinov3.lvd1689m", r".*blocks\.\d+\.attn\.(qkv|proj)",
                 (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # ConvNeXt-V2-B (FCMAE pretraining, ImageNet-22k -> 1k fine-tuned at 384 px): the modern CNN reference;
    # full fine-tuning only (no attention layers for LoRA)
    "convnextv2_b": ("timm:convnextv2_base.fcmae_ft_in22k_in1k_384", None,
                     (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "medsiglip": ("hf:google/medsiglip-448", r".*encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|out_proj)",
                  (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def is_foundation(name):
    return name in FOUNDATION


def norm_for(name):
    if name in FOUNDATION:
        return FOUNDATION[name][2], FOUNDATION[name][3]
    return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class _HFVision(nn.Module):
    """transformers vision tower -> pooled vector."""

    def __init__(self, tower):
        super().__init__()
        self.tower = tower

    def forward(self, x):
        out = self.tower(pixel_values=x)
        return out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]


def load_backbone(name, img_size, pretrained=True, grad_ckpt=False, _override=None, drop_path=0.0):
    """Returns (module mapping images -> (B, D) features, D)."""
    if _override is not None:            # tests: a randomly initialised module with the same layer names
        return _override
    import os
    if os.environ.get("ORAL_TINY_BACKBONE"):   # offline smoke test of the whole pipeline, never for results
        import timm
        m = timm.create_model("vit_small_patch14_dinov2", pretrained=False, num_classes=0, img_size=img_size)
        return m, m.num_features
    spec = FOUNDATION[name][0]
    kind, ref = spec.split(":", 1)
    if kind == "timm":
        import timm
        kw = {"drop_path_rate": drop_path} if drop_path else {}
        if "convnext" not in ref:            # CNNs take any input size and reject the img_size argument
            kw["img_size"] = img_size
        m = timm.create_model(ref, pretrained=pretrained, num_classes=0, **kw)
        if grad_ckpt:
            m.set_grad_checkpointing(True)
        return m, m.num_features
    if kind == "openclip":
        import open_clip
        model, _ = open_clip.create_model_from_pretrained(ref) if pretrained else (open_clip.create_model(ref), None)
        vis = model.visual
        if grad_ckpt and hasattr(vis, "trunk"):
            vis.trunk.set_grad_checkpointing(True)
        with torch.no_grad():
            d = vis(torch.zeros(1, 3, 224, 224)).shape[-1]
        return vis, d
    if kind == "hf":
        # vision tower only (MedSigLIP's text tower is never loaded); HF_TOKEN must allow the gated repo
        from transformers import SiglipVisionConfig, SiglipVisionModel
        m = (SiglipVisionModel.from_pretrained(ref) if pretrained
             else SiglipVisionModel(SiglipVisionConfig.from_pretrained(ref)))
        if grad_ckpt:
            m.gradient_checkpointing_enable()
        return _HFVision(m), m.config.hidden_size
    raise ValueError(spec)


def add_adapters(module, name, method="lora", rank=16, alpha=32, dropout=0.1, total_steps=1000):
    """Inject LoRA / DoRA / AdaLoRA adapters into the attention projections and freeze everything else.
    Returns (module, config, adalora tuner or None)."""
    if method == "full":                  # full fine-tuning: every backbone weight trains (layer-wise LR decay in train.py)
        for p in module.parameters():
            p.requires_grad = True
        return module, None, None
    from peft import AdaLoraConfig, LoraConfig, inject_adapter_in_model
    target = FOUNDATION[name][1] if name in FOUNDATION else r".*attn\.(qkv|proj)"
    if target is None:
        raise ValueError(f"{name} has no attention layers for {method}; use --adapter full")
    tuner = None
    if method == "adalora":
        from peft.tuners.adalora import AdaLoraModel
        cfg = AdaLoraConfig(init_r=rank, target_r=max(2, rank // 2), lora_alpha=alpha, lora_dropout=dropout,
                            target_modules=target, total_step=total_steps, tinit=int(0.1 * total_steps),
                            tfinal=int(0.2 * total_steps), deltaT=10)
        tuner = AdaLoraModel(module, cfg, "default")
        module = tuner
    else:
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=target,
                         use_dora=(method == "dora"))
        module = inject_adapter_in_model(cfg, module)
    for n, p in module.named_parameters():
        p.requires_grad = "lora_" in n
    if not any(p.requires_grad for p in module.parameters()):
        raise RuntimeError(f"no adapter was injected into {name}: target pattern {target!r} matched nothing")
    return module, cfg, tuner


class FoundationNet(nn.Module):
    """
    Frozen pretrained backbone + adapters -> z_img; risk factors -> small MLP -> z_meta;
    logits = W [z_img ; z_meta] + b. Same interface as OralCancerNet (features / attention / meta / head).
    """

    def __init__(self, backbone, num_classes=4, img_size=448, n_meta=0, meta_hidden=32, dropout=0.2,
                 adapter="lora", rank=16, alpha=32, total_steps=1000, pretrained=True, grad_ckpt=False,
                 _override=None, drop_path=0.0, lesion_aux=False):
        super().__init__()
        self.backbone_name, self.n_meta, self.adapter = backbone, n_meta, adapter
        feats, dim = load_backbone(backbone, img_size, pretrained, grad_ckpt, _override,
                                    drop_path=drop_path if adapter == "full" else 0.0)
        self.features, self.adapter_cfg, tuner = add_adapters(feats, backbone, adapter, rank, alpha,
                                                              total_steps=total_steps)
        object.__setattr__(self, "_tuner", tuner)   # same module as self.features; not registered twice
        self.attention = nn.Identity()   # keeps train.py's parameter groups unchanged
        self.meta = None
        fused = dim
        if n_meta:
            self.meta = nn.Sequential(nn.Linear(n_meta, meta_hidden), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                      nn.Linear(meta_hidden, meta_hidden), nn.ReLU(inplace=True))
            fused += meta_hidden
        self.head = nn.Sequential(nn.LayerNorm(fused), nn.Dropout(dropout), nn.Linear(fused, num_classes))
        # training-only lesion pointer: one logit per ViT patch, supervised by the annotated lesion mask
        self.aux_head = None
        self.last_aux = None
        if lesion_aux:
            if not hasattr(self.features, "forward_features") or not hasattr(self.features, "num_prefix_tokens"):
                raise ValueError(f"--lesion-aux needs a timm ViT backbone; {backbone} is not one")
            self.aux_head = nn.Linear(dim, 1)

    def forward(self, x, meta=None):
        if self.aux_head is not None:
            tokens = self.features.forward_features(x)                  # (B, prefix + N, D), normed
            patches = tokens[:, self.features.num_prefix_tokens:]
            side = int(round(patches.shape[1] ** 0.5))
            with torch.autocast(device_type=x.device.type, enabled=False):   # fp32: its weight gradient sums
                aux = self.aux_head(patches.float())                         # over B x 1,024 patches -> fp16 overflow
            self.last_aux = aux.squeeze(-1).reshape(x.size(0), side, side)
            z = self.features.forward_head(tokens)                      # same pooled vector as features(x)
        else:
            z = self.features(x)
        if z.dim() > 2:
            z = z[:, 0]
        if self.meta is not None:
            if meta is None or meta.shape[-1] != self.n_meta:
                meta = torch.zeros(x.size(0), self.n_meta, device=x.device, dtype=z.dtype)
            z = torch.cat([z, self.meta(meta.to(z.dtype))], dim=1)
        return self.head(z)

    def after_step(self, step):
        """AdaLoRA re-allocates its rank budget during training."""
        if self._tuner is not None:
            self._tuner.update_and_allocate(step)

    def trainable_state_dict(self):
        # adapters (and AdaLoRA's rank buffers) + everything outside the frozen backbone; chosen by name,
        # so it also works on the EMA copy, whose parameters all have requires_grad=False
        if self.adapter == "full":
            return dict(self.state_dict())
        return {k: v for k, v in self.state_dict().items() if "lora_" in k or not k.startswith("features.")}

    def layer_groups(self, base_lr, decay):
        """Full fine-tuning: one parameter group per depth; lr = base_lr * decay^(depth from the top).
        Embeddings get the smallest LR, the last block the largest (BEiT/MAE-style layer-wise LR decay)."""
        import re
        named = [(n, p) for n, p in self.features.named_parameters() if p.requires_grad]
        def depth(n):
            if (m := re.search(r"stages\.(\d+)\.(?:blocks\.(\d+)\.)?", n)):    # ConvNeXt: stage 2 split by 3 blocks
                st, bl = int(m.group(1)), int(m.group(2) or 0)
                return {0: 1, 1: 2, 3: 12}.get(st, 3 + bl // 3)
            if (m := re.search(r"(?:blocks|layers)\.(\d+)\.", n)):
                return int(m.group(1)) + 1
            return None
        n_layers = max([d for d in (depth(n) for n, _ in named) if d is not None] or [0])
        groups = {}
        for n, p in named:
            d = depth(n)
            if d is None:
                d = 0 if any(k in n for k in ("patch_embed", "cls_token", "pos_embed", "reg_token", "embeddings",
                                              "stem", "rope")) \
                    else n_layers + 1
            no_wd = p.ndim == 1 or n.endswith(".bias") or any(k in n for k in ("cls_token", "pos_embed", "reg_token"))
            g = groups.setdefault((d, no_wd), {"params": [], "lr": base_lr * decay ** (n_layers + 1 - d),
                                               "no_wd": no_wd})
            g["params"].append(p)
        return list(groups.values())

    def n_trainable(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad), sum(p.numel() for p in self.parameters())
