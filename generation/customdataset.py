"""
Generic dataset folder wrapper for loading ImageFolder-style datasets.
"""

import os
import json
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets
import torch


class GenericDatasetFolder(Dataset):
    """
    Generic dataset loader for ImageFolder-style directory structure:

        root/
        ├── train/
        │     ├── class1/
        │     │      └── image1.jpeg, image2.jpeg, ...
        │     └── class2/
        │            └── ...
        └── val/
               ├── class1/
               └── class2/

    Args:
        root (str): Root directory of the dataset.
        train (bool): If True, load the 'train' split; otherwise 'validation' or 'val'.
        transform (callable, optional): Transforms to apply to images.
        download (bool, optional): Not implemented (placeholder for compatibility).
        base_prompt (str, optional): Prefix for caption generation.
        caption_file (str, optional): Path to a JSON file containing captions.
    """
    def __init__(self, root, train=True, transform=None, download=False,
                 base_prompt="A photo of a ", caption_file=None):
        self.root = root
        self.train = train
        self.transform = transform
        self.base_prompt = base_prompt
        self.caption_file = caption_file

        self.split = "train" if self.train else "validation"

        self.dataset = datasets.ImageFolder(root=self.root, transform=self.transform)
        print(f"Number of samples in {self.split} set: {len(self.dataset)}")

        self.classes = self.dataset.classes
        self.num_classes = len(self.classes)

        if self.caption_file is not None:
            with open(self.caption_file, "r") as f:
                self.captions = json.load(f)
        else:
            self.captions = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        image_path = self.dataset.samples[index][0]
        pseudo_path = image_path.replace(os.sep, "_")

        if self.captions is not None:
            caption = self.captions.get(pseudo_path, f"{self.base_prompt}{self.classes[label]}")
        else:
            caption = f"{self.base_prompt}{self.classes[label]}"

        return {
            "index": index,
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "caption": caption,
            "path": pseudo_path
        }
