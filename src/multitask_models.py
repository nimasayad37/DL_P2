from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import src.classification_models as _cls_mod
except ImportError:
    import classification_models as _cls_mod

AblationCNN = _cls_mod.AblationCNN
_BaseConvBlock = getattr(_cls_mod, "ConvBlock", nn.Module)


class ConvBlock(_BaseConvBlock):
    """Lightweight depthwise-separable U-Net decoder refinement block."""

    def __init__(self, in_channels: int, out_channels: int):
        nn.Module.__init__(self)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class ConvBlock(nn.Module):
    """Lightweight depthwise-separable U-Net decoder refinement block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            # Depthwise + pointwise 1
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            # Depthwise + pointwise 2
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _resolve_checkpoint_path(ckpt_path: str | Path | None = None) -> Path:
    if ckpt_path is not None:
        candidate = Path(ckpt_path)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Classification checkpoint not found at: {candidate}")

    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        repo_root / "checkpoints" / "classification_model_final.pth",
        repo_root / "checkpoints" / "classification_final.pth",
        Path("checkpoints/classification_model_final.pth"),
        Path("checkpoints/classification_final.pth"),
        Path("../checkpoints/classification_model_final.pth"),
        Path("../checkpoints/classification_final.pth"),
        Path("/content/drive/MyDrive/DL_P2/checkpoints/classification_model_final.pth"),
        Path("/content/drive/MyDrive/DL_P2_colab/checkpoints/classification_model_final.pth"),
    ]
    for path in candidates:
        if path.is_file():
            return path

    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not find `classification_model_final.pth`. Searched:\n  - " + searched
    )


class MultiTaskCNN(AblationCNN):
    """Joint Classification + Segmentation U-Net built on the AblationCNN backbone."""

    def __init__(
        self,
        num_classes: int | None = None,
        checkpoint_path: str | Path | None = None,
        load_pretrained: bool = True,
        dropout: float | None = None,
        use_dw_sep: bool = True,
        use_residual: bool = True,
        use_silu: bool = True,
        use_se: bool = True,
    ):
        resolved_ckpt: Path | None = None
        if load_pretrained:
            resolved_ckpt = _resolve_checkpoint_path(checkpoint_path)
            ckpt = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)

            if dropout is None and isinstance(ckpt, dict):
                saved_cfg = ckpt.get("config", {})
                if isinstance(saved_cfg, dict) and "dropout" in saved_cfg:
                    dropout = float(saved_cfg["dropout"])

            if num_classes is None:
                state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                if "classifier.3.weight" in state:
                    num_classes = int(state["classifier.3.weight"].shape[0])

        if dropout is None:
            dropout = 0.319
        if num_classes is None:
            num_classes = 2

        super().__init__(
            num_classes=num_classes,
            dropout=dropout,
            use_dw_sep=use_dw_sep,
            use_residual=use_residual,
            use_silu=use_silu,
            use_se=use_se,
        )

        # 5 U-Net decoder stages (one ConvBlock per encoder skip connection f4..f0)
        # Encoder channels: f0=32 (112x112), f1=64 (56x56), f2=128 (28x28), f3=128 (14x14), f4=256 (7x7), f5=256 (3x3)
        self.dec5 = ConvBlock(256 + 256, 128)  # 3x3 -> 7x7 + f4
        self.dec4 = ConvBlock(128 + 128, 128)  # 7x7 -> 14x14 + f3
        self.dec3 = ConvBlock(128 + 128, 64)   # 14x14 -> 28x28 + f2
        self.dec2 = ConvBlock(64 + 64, 32)     # 28x28 -> 56x56 + f1
        self.dec1 = ConvBlock(32 + 32, 16)     # 56x56 -> 112x112 + f0

        # Final output layers after 112x112 -> 224x224 upsampling (one 3x3 conv + one 1x1 conv)
        self.seg_refine = nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False)
        self.seg_bn = nn.BatchNorm2d(16)
        self.seg_act = nn.SiLU(inplace=True)
        self.seg_head = nn.Conv2d(16, 1, kernel_size=1)

        if resolved_ckpt is not None:
            self.load_classification_checkpoint(resolved_ckpt)

    def load_classification_checkpoint(self, checkpoint_path: str | Path | None = None) -> None:
        source_path = _resolve_checkpoint_path(checkpoint_path)
        ckpt = torch.load(source_path, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

        model_state = self.state_dict()
        loaded_keys = []
        skipped_keys = []

        for key, value in state.items():
            if key in model_state and model_state[key].shape == value.shape:
                model_state[key] = value
                loaded_keys.append(key)
            else:
                skipped_keys.append(key)

        self.load_state_dict(model_state)
        best_f1 = ckpt.get("best_val_f1") if isinstance(ckpt, dict) else None
        f1_info = f" (best_val_f1={best_f1:.4f})" if isinstance(best_f1, (int, float)) else ""
        print(
            f"[MultiTaskCNN] Loaded {len(loaded_keys)} parameter tensors from {source_path}{f1_info}. "
            f"Skipped mismatched keys: {skipped_keys}"
        )

    @staticmethod
    def _upsample_and_concat(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        input_size = x.shape[-2:]

        # Shared encoder
        f0 = self.features[0](x)    # [B, 32, 112, 112]
        f1 = self.features[1](f0)   # [B, 64, 56, 56]
        f2 = self.features[2](f1)   # [B, 128, 28, 28]
        f3 = self.features[3](f2)   # [B, 128, 14, 14]
        f4 = self.features[4](f3)   # [B, 256, 7, 7]
        f5 = self.features[5](f4)   # [B, 256, 3, 3]

        # Classification head
        class_logits = self.classifier(f5)

        # U-Net segmentation decoder
        d5 = self.dec5(self._upsample_and_concat(f5, f4))  # [B, 128, 7, 7]
        d4 = self.dec4(self._upsample_and_concat(d5, f3))  # [B, 128, 14, 14]
        d3 = self.dec3(self._upsample_and_concat(d4, f2))  # [B, 64, 28, 28]
        d2 = self.dec2(self._upsample_and_concat(d3, f1))  # [B, 32, 56, 56]
        d1 = self.dec1(self._upsample_and_concat(d2, f0))  # [B, 16, 112, 112]

        d0 = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)  # [B, 16, 224, 224]
        d0 = self.seg_act(self.seg_bn(self.seg_refine(d0)))
        seg_logits = self.seg_head(d0)  # [B, 1, 224, 224]

        return class_logits, seg_logits

class AttentionGate(nn.Module):
    """Attention gate for U-Net skip connections."""

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int | None = None):
        super().__init__()
        if inter_channels is None:
            inter_channels = max(skip_channels // 4, 8)

        self.W_g = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.act = nn.SiLU(inplace=True)
    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        g: gating signal from coarser decoder stage [B, gate_channels, H_g, W_g]
        x: skip connection from encoder [B, skip_channels, H_x, W_x]
        """
        g_up = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        attn = self.psi(self.act(self.W_g(g_up) + self.W_x(x)))

        return x * attn

class AttentionMultiTaskCNN(MultiTaskCNN):
    """MultiTaskCNN with Attention Gates on every encoder-decoder skip connection."""

    def __init__(
        self,
        num_classes: int | None = None,
        checkpoint_path: str | Path | None = None,
        load_pretrained: bool = True,
        dropout: float | None = None,
        use_dw_sep: bool = True,
        use_residual: bool = True,
        use_silu: bool = True,
        use_se: bool = True,
    ):
        super().__init__(
            num_classes=num_classes,
            checkpoint_path=checkpoint_path,
            load_pretrained=load_pretrained,
            dropout=dropout,
            use_dw_sep=use_dw_sep,
            use_residual=use_residual,
            use_silu=use_silu,
            use_se=use_se,
        )

        # Attention gates matching (gate_channels, skip_channels) at each decoder stage
        # Attach gates onto dec5..dec1 so inside_blocks includes their 1x1 convs
        self.dec5.att = AttentionGate(gate_channels=256, skip_channels=256)
        self.dec4.att = AttentionGate(gate_channels=128, skip_channels=128)
        self.dec3.att = AttentionGate(gate_channels=128, skip_channels=128)
        self.dec2.att = AttentionGate(gate_channels=64, skip_channels=64)
        self.dec1.att = AttentionGate(gate_channels=32, skip_channels=32)

    def _gate_upsample_and_concat(
        self, gate: torch.Tensor, skip: torch.Tensor, att_module: AttentionGate
    ) -> torch.Tensor:
        gated_skip = att_module(gate, skip)
        gate_up = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([gate_up, gated_skip], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        input_size = x.shape[-2:]

        # Identical shared encoder
        f0 = self.features[0](x)
        f1 = self.features[1](f0)
        f2 = self.features[2](f1)
        f3 = self.features[3](f2)
        f4 = self.features[4](f3)
        f5 = self.features[5](f4)

        # Classification head
        class_logits = self.classifier(f5)

        # Attention-gated U-Net segmentation decoder
        d5 = self.dec5(self._gate_upsample_and_concat(f5, f4, self.dec5.att5))
        d4 = self.dec4(self._gate_upsample_and_concat(d5, f3, self.dec4.att4))
        d3 = self.dec3(self._gate_upsample_and_concat(d4, f2, self.dec3.att3))
        d2 = self.dec2(self._gate_upsample_and_concat(d3, f1, self.dec2.att2))
        d1 = self.dec1(self._gate_upsample_and_concat(d2, f0, self.dec1.att1))
        

        d0 = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)
        d0 = self.seg_act(self.seg_bn(self.seg_refine(d0)))
        seg_logits = self.seg_head(d0)

        return class_logits, seg_logits