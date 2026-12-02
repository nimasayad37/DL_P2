import torch
import torch.nn as nn
import torch.nn.functional as F

from .classification_models import ClassifierCNN


class ConvBlock(nn.Module):
    """
    UNet decoder block

    The spatial size is unchanged; the channels go from in_channels to out_channels.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        # TODO: define self.block
        raise NotImplementedError("TODO: complete this part")

    def forward(self, x):
        return self.block(x)


class MultiTaskCNN(ClassifierCNN):
    """
    ClassifierCNN + UNet segmentation head (two-headed network).

    forward(x) returns (class_logits [B, num_classes], segmentation_logits [B, 1, H, W]).
    """

    def __init__(self, num_classes=2):
        super().__init__(num_classes=num_classes)

        # TODO: define the decoder layers.
        raise NotImplementedError("TODO: complete this part")

    def forward(self, x):
        # TODO
        raise NotImplementedError("TODO: complete this part")
