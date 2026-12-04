import torch
import torch.nn as nn


def conv_block(in_channels, out_channels, kernel_size, padding=None, num_convs=1):
    """
    One encoder block: num_convs times (Conv -> BatchNorm -> ReLU), then a 2x2 MaxPool.
    Return an nn.Sequential whose last layer is the MaxPool.

    You may add arguments (e.g. padding) if your design needs them.
    """
    padding = None
    if padding is None:
        padding = kernel_size // 2  # "same" padding
    layers = []
    curr_in = in_channels
    for _ in range(num_convs):
        layers.append(nn.Conv2d(curr_in, out_channels, kernel_size, padding=padding, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        curr_in = out_channels
        curr_in = out_channels
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)



class ClassifierCNN_1(nn.Module):
    """
    CNN for Cat/Dog classification of 3x224x224 images.

    Required structure (the multitask model in multitask_models.py relies on it):
      self.features:   nn.Sequential of conv_block(...) blocks
      self.classifier: nn.Sequential starting with nn.Flatten()
    """

    def __init__(self, num_classes=2):
        super().__init__()

        # TODO: define self.features and self.classifier.
        self.features = nn.Sequential(
            conv_block(3, 16, kernel_size=3, num_convs=1),
            conv_block(16, 32, kernel_size=3, num_convs=2),
            conv_block(32, 48, kernel_size=3, num_convs=2),
            conv_block(48, 64, kernel_size=3, num_convs=2),
            conv_block(64, 64, kernel_size=3, num_convs=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(64 * 7 * 7, 32, bias=True),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # TODO: features -> classifier; return the class logits [B, num_classes].
        x = self.features(x)
        x = self.classifier(x)
        return x
    



class SEBlock(nn.Module):
    """Channel attention using Linear layers so block Conv2d count stays <= 2."""
    def __init__(self, channels: int, reduction: int = 4, act_cls=nn.ReLU):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden),
            act_cls(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.fc(self.pool(x)).unsqueeze(-1).unsqueeze(-1)
        return x * weights


class ResidualBody(nn.Module):
    """Wraps the conv layers inside a block so the outer block remains nn.Sequential(..., MaxPool2d(2))."""
    def __init__(self, layers: list[nn.Module], use_residual: bool):
        super().__init__()
        self.net = nn.Sequential(*layers)
        self.use_residual = use_residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return x + out if self.use_residual else out


def make_ablation_block(
    in_ch: int,
    out_ch: int,
    use_dw_sep: bool = True,
    use_residual: bool = False,
    use_silu: bool = False,
    use_se: bool = False,
) -> nn.Sequential:
    act_cls = nn.SiLU if use_silu else nn.ReLU
    layers: list[nn.Module] = []

    if use_dw_sep:
        # 2 Conv2d layers total (depthwise + pointwise) -> satisfies 1 <= num_convs <= 2
        layers.extend([
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            act_cls(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            act_cls(inplace=True),
        ])
    else:
        layers.extend([
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            act_cls(inplace=True),
        ])

    if use_se:
        layers.append(SEBlock(out_ch, reduction=4, act_cls=act_cls))

    can_skip = use_residual and (in_ch == out_ch)
    return nn.Sequential(
        ResidualBody(layers, use_residual=can_skip),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class AblationCNN(nn.Module):
    """6-block progressive CNN compliant with all course design-limit assertions."""
    def __init__(
        self,
        num_classes: int = 2,
        dropout: float = 0.3,
        use_dw_sep: bool = True,
        use_residual: bool = False,
        use_silu: bool = False,
        use_se: bool = False,
    ):
        super().__init__()
        cfg = dict(
            use_dw_sep=use_dw_sep,
            use_residual=use_residual,
            use_silu=use_silu,
            use_se=use_se,
        )
        # 6 blocks: 224 -> 112 -> 56 -> 28 -> 14 -> 7 -> 3
        # Blocks 4 (128->128) and 6 (256->256) preserve channel width for residual skips
        self.features = nn.Sequential(
            make_ablation_block(3, 32, **cfg),
            make_ablation_block(32, 64, **cfg),
            make_ablation_block(64, 128, **cfg),
            make_ablation_block(128, 128, **cfg),
            make_ablation_block(128, 256, **cfg),
            make_ablation_block(256, 256, **cfg),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))