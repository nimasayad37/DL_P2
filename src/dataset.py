"""Datasets and preprocessing for both parts of the project (provided, nothing to implement here)."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGE_SIZE = 224
PAD = 18
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["Cat", "Dog"]

CAT_BREEDS = frozenset({
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British_Shorthair",
    "Egyptian_Mau",
    "Maine_Coon",
    "Persian",
    "Ragdoll",
    "Russian_Blue",
    "Siamese",
    "Sphynx",
})


def animal_label_from_image_id(image_id):
    """
    Return 0 (Cat) or 1 (Dog) for an image ID such as 'Bengal_12' or 'pug_7'.
    """
    breed_name = image_id.rsplit("_", 1)[0]
    return 0 if breed_name in CAT_BREEDS else 1


def classification_transform(train):
    """
    Resize to 224x224, (train only) pad + random crop, convert to a tensor and normalize.
    """
    steps = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if train:
        steps += [transforms.Pad(PAD), transforms.RandomCrop(IMAGE_SIZE)]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class PetClassificationDataset(Dataset):
    """
    Oxford-IIIT Pet images with a Cat (0) / Dog (1) label.

    Each item is (image, label):
      image: float tensor [3, 224, 224], normalized with ImageNet statistics
      label: long tensor (scalar), 0 = Cat, 1 = Dog
    """

    def __init__(self, image_ids, data_root, train=False):
        self.image_ids = list(image_ids)
        self.data_root = Path(data_root)
        self.image_dir = self.data_root / "images"
        self.train = train
        self.transform = classification_transform(train)
        self.targets = [animal_label_from_image_id(image_id) for image_id in self.image_ids]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        with Image.open(self.image_dir / f"{image_id}.jpg") as source:
            image = source.convert("RGB")

        image = self.transform(image)
        label = torch.tensor(self.targets[idx], dtype=torch.long)
        return image, label


class PetMultiTaskDataset(PetClassificationDataset):
    """
    Oxford-IIIT Pet images with a Cat/Dog label and a binary pet mask.

    Each item is (image, label, mask):
      image: float tensor [3, 224, 224], normalized with ImageNet statistics
      label: long tensor (scalar), 0 = Cat, 1 = Dog
      mask:  float tensor [1, 224, 224] with values in {0, 1} (1 = pet)
    """

    def __init__(self, image_ids, data_root, train=False):
        super().__init__(image_ids, data_root, train=train)
        self.mask_dir = self.data_root / "annotations" / "trimaps"
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        with Image.open(self.image_dir / f"{image_id}.jpg") as source:
            image = source.convert("RGB")
        with Image.open(self.mask_dir / f"{image_id}.png") as source:
            trimap = source.convert("L")

        image = TF.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BILINEAR)
        trimap = TF.resize(trimap, (IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.NEAREST)

        if self.train:
            image = TF.pad(image, PAD)
            trimap = TF.pad(trimap, PAD, fill=2)
            top, left, height, width = transforms.RandomCrop.get_params(
                image, output_size=(IMAGE_SIZE, IMAGE_SIZE)
            )
            image = TF.crop(image, top, left, height, width)
            trimap = TF.crop(trimap, top, left, height, width)

        image = self.normalize(TF.to_tensor(image))
        mask = torch.from_numpy(np.array(trimap, dtype=np.uint8)).ne(2).float().unsqueeze(0)
        label = torch.tensor(self.targets[idx], dtype=torch.long)
        return image, label, mask
