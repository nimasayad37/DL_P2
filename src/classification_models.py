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
    
