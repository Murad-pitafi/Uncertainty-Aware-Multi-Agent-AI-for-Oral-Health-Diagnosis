"""
EfficientNet-B4 + attention, as specified in the proposal (Section 11.3).

Attention is CBAM (Woo et al., ECCV 2018) on the final feature map: channel
attention re-weights the 1,792 feature channels, then spatial attention produces a
map over the image. The spatial map is returned by forward_with_attention() so the
dashboard and the vision-language agent can show where the model looked.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        pooled = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return torch.sigmoid(self.conv(pooled))


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        attn = self.sa(x)
        return x * attn, attn


BACKBONES = ("efficientnet_b4", "convnext_tiny", "efficientnet_v2_s")


def _backbone(name, pretrained):
    """Returns (feature extractor -> (B, C, h, w), C)."""
    import torchvision.models as tvm
    if name == "efficientnet_b4":
        m = tvm.efficientnet_b4(weights=tvm.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None)
        return m.features, m.classifier[1].in_features
    if name == "efficientnet_v2_s":
        m = tvm.efficientnet_v2_s(weights=tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
        return m.features, m.classifier[1].in_features
    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        return m.features, 768
    raise ValueError(f"Unknown backbone {name!r}; choose from {BACKBONES}")


class OralCancerNet(nn.Module):
    """
    Image branch: backbone -> CBAM -> global average pooling -> z_img.
    Optional metadata branch (age, sex, smoking, betel quid, alcohol): a small MLP -> z_meta.
    Late fusion: logits = W [z_img ; z_meta] + b.
    """

    def __init__(self, num_classes=4, pretrained=True, dropout=0.4, backbone="efficientnet_b4", n_meta=0,
                 meta_hidden=32):
        super().__init__()
        self.backbone_name, self.n_meta = backbone, n_meta
        self.features, channels = _backbone(backbone, pretrained)
        self.attention = CBAM(channels)
        self.meta = None
        fused = channels
        if n_meta:
            self.meta = nn.Sequential(nn.Linear(n_meta, meta_hidden), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                      nn.Linear(meta_hidden, meta_hidden), nn.ReLU(inplace=True))
            fused += meta_hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(fused, num_classes))

    def forward_with_attention(self, x, meta=None):
        f, attn = self.attention(self.features(x))
        z = F.adaptive_avg_pool2d(f, 1).flatten(1)
        if self.meta is not None:
            if meta is None or meta.shape[-1] != self.n_meta:
                meta = torch.zeros(x.size(0), self.n_meta, device=x.device, dtype=z.dtype)
            z = torch.cat([z, self.meta(meta.to(z.dtype))], dim=1)
        return self.head(z), attn

    def forward(self, x, meta=None):
        return self.forward_with_attention(x, meta)[0]


def model_name(backbone="efficientnet_b4", n_meta=0, img_size=380):
    """Name used in results/: e.g. efficientnet_b4_cbam_meta_448."""
    return f"{backbone}_cbam{'_meta' if n_meta else ''}_{img_size}"


def build_from_checkpoint(ck, num_classes=4):
    if ck.get("foundation"):
        from oral_cancer_agent.foundation import FoundationNet
        m = FoundationNet(ck["backbone"], num_classes=num_classes, img_size=ck.get("img_size", 448),
                          n_meta=len(ck.get("meta_cols") or []), adapter=ck.get("adapter", "lora"),
                          rank=ck.get("lora_rank", 16), alpha=2 * ck.get("lora_rank", 16), pretrained=True,
                          lesion_aux=ck.get("lesion_aux", False))
        missing, unexpected = m.load_state_dict(ck["model"], strict=False)
        bad = [k for k in missing if k in m.trainable_state_dict()] + list(unexpected)
        if bad:
            raise RuntimeError(f"checkpoint does not match the model: {bad[:5]}")
        return m
    m = OralCancerNet(num_classes=num_classes, pretrained=False, backbone=ck.get("backbone", "efficientnet_b4"),
                      n_meta=len(ck.get("meta_cols") or []))
    m.load_state_dict(ck["model"])
    return m
