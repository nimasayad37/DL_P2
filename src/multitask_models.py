from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from .classification_models import AblationCNN


class ConvBlock(nn.Module):
    """
    UNet decoder block

    The spatial size is unchanged; the channels go from in_channels to out_channels.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _resolve_checkpoint_path(ckpt_path: str | Path | None = None) -> Path:
    """Resolve the classification checkpoint path across project root, Drive, and cwd."""
    repo_root = Path(__file__).resolve().parents[1]
    candidates = []
    if ckpt_path is not None:
        p = Path(ckpt_path)
        candidates.extend([p, repo_root / p])

    candidates.extend([
        repo_root / "checkpoints" / "classification_model_final.pth",
        repo_root / "checkpoints" / "classification_final.pth",
        Path("checkpoints/classification_model_final.pth"),
        Path("checkpoints/classification_final.pth"),
        Path("/content/drive/MyDrive/DL_P2/checkpoints/classification_model_final.pth"),
        Path("/content/drive/MyDrive/DL_P2_colab/checkpoints/classification_model_final.pth"),
    ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not find classification checkpoint. Checked:\n"
        + "\n".join(f"  - {c}" for c in candidates)
    )


class MultiTaskCNN(AblationCNN):
    """
    AblationCNN (initialized from checkpoints/classification_model_final.pth)
    + UNet segmentation head (two-headed network).

    forward(x) returns (class_logits [B, num_classes], segmentation_logits [B, 1, H, W]).
    """

    def __init__(
        self,
        num_classes: int | None = None,
        checkpoint_path: str | Path | None = "checkpoints/classification_model_final.pth",
        load_pretrained: bool = True,
        dropout: float | None = None,
        use_dw_sep: bool = True,
        use_residual: bool = True,
        use_silu: bool = True,
        use_se: bool = True,
    ):
        ckpt = None
        resolved_ckpt = None
        if load_pretrained:
            resolved_ckpt = _resolve_checkpoint_path(checkpoint_path)
            ckpt = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)

            # Infer dropout from checkpoint if not explicitly overridden
            if dropout is None:
                saved_dropouts = ckpt.get("dropout_rates", {})
                dropout = next(iter(saved_dropouts.values()), 0.319)

            # Infer num_classes from checkpoint head if not explicitly provided
            if num_classes is None:
                state = ckpt.get("model_state_dict", ckpt)
                if "classifier.3.weight" in state:
                    num_classes = state["classifier.3.weight"].shape[0]

        if num_classes is None:
            num_classes = 2
        if dropout is None:
            dropout = 0.319

        super().__init__(
            num_classes=num_classes,
            dropout=dropout,
            use_dw_sep=use_dw_sep,
            use_residual=use_residual,
            use_silu=use_silu,
            use_se=use_se,
        )

        # Encoder feature channels:
        # f0: 32 (H/2), f1: 64 (H/4), f2: 128 (H/8), f3: 128 (H/16), f4: 256 (H/32), f5: 256 (H/64)
        self.up5 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.dec5 = ConvBlock(256 + 256, 256)

        self.up4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(128 + 128, 128)

        self.up3 = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(128 + 128, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(64 + 64, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(32 + 32, 32)

        self.up0 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec0 = ConvBlock(16, 16)

        self.seg_head = nn.Conv2d(16, 1, kernel_size=1)

        if ckpt is not None:
            self.load_classification_checkpoint(ckpt, source_path=resolved_ckpt)

    def load_classification_checkpoint(
        self, ckpt_or_path: dict | str | Path, source_path: Path | None = None
    ) -> None:
        """Load matching encoder (and classifier head if num_classes matches) parameters."""
        if not isinstance(ckpt_or_path, dict):
            source_path = _resolve_checkpoint_path(ckpt_or_path)
            ckpt = torch.load(source_path, map_location="cpu", weights_only=False)
        else:
            ckpt = ckpt_or_path

        raw_state = ckpt.get("model_state_dict", ckpt)
        own_state = self.state_dict()

        compatible_state = {}
        skipped_keys = []
        for k, v in raw_state.items():
            if k in own_state and own_state[k].shape == v.shape:
                compatible_state[k] = v
            else:
                skipped_keys.append(k)

        self.load_state_dict(compatible_state, strict=False)
        best_f1 = ckpt.get("best_val_f1", None)
        f1_str = f" (best_val_f1={best_f1:.4f})" if isinstance(best_f1, (int, float)) else ""
        print(
            f"[MultiTaskCNN] Loaded {len(compatible_state)} parameter tensors from "
            f"{source_path or 'checkpoint'}{f1_str}. "
            f"Skipped mismatched keys: {skipped_keys}",
            flush=True,
        )

    @staticmethod
    def _upsample_and_concat(
        up_layer: nn.Module, x: torch.Tensor, skip: torch.Tensor, mode: str = "bilinear"
    ) -> torch.Tensor:
        x = up_layer(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode=mode, align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x: torch.Tensor):
        input_size = x.shape[-2:]

        # 1. Encoder forward pass (tap each of the 6 AblationCNN blocks)
        f0 = self.features[0](x)   # [B, 32, 112, 112]
        f1 = self.features[1](f0)  # [B, 64, 56, 56]
        f2 = self.features[2](f1)  # [B, 128, 28, 28]
        f3 = self.features[3](f2)  # [B, 128, 14, 14]
        f4 = self.features[4](f3)  # [B, 256, 7, 7]
        f5 = self.features[5](f4)  # [B, 256, 3, 3]

        # 2. Classification head
        class_logits = self.classifier(f5)

        # 3. U-Net decoder with skip connections
        d5 = self.dec5(self._upsample_and_concat(self.up5, f5, f4))  # [B, 256, 7, 7]
        d4 = self.dec4(self._upsample_and_concat(self.up4, d5, f3))  # [B, 128, 14, 14]
        d3 = self.dec3(self._upsample_and_concat(self.up3, d4, f2))  # [B, 128, 28, 28]
        d2 = self.dec2(self._upsample_and_concat(self.up2, d3, f1))  # [B, 64, 56, 56]
        d1 = self.dec1(self._upsample_and_concat(self.up1, d2, f0))  # [B, 32, 112, 112]

        d0 = self.up0(d1)
        if d0.shape[-2:] != input_size:
            d0 = F.interpolate(d0, size=input_size, mode="bilinear", align_corners=False)
        d0 = self.dec0(d0)  # [B, 16, 224, 224]

        seg_logits = self.seg_head(d0)  # [B, 1, 224, 224]
        return class_logits, seg_logits