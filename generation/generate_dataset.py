"""
Generate synthetic dataset using Stable unCLIP.
Creates CLIP-conditioned synthetic images and saves their embeddings for distillation training.

Usage:
    accelerate launch --num_processes <N> generate_dataset.py \
        --dataset CIFAR10 \
        --data_path ./data \
        --output_dir ./data/CIFAR10_unclip \
        --model_name stabilityai/stable-diffusion-2-1-unclip \
        --batch_size 12 --num_samples 4 --num_steps 20
"""

import os
import sys
import argparse
from pathlib import Path
import time
import random
import numpy as np
import torch
import cv2
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from datetime import datetime, timedelta
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as tfms
from torchvision.datasets import ImageFolder
from diffusers import StableUnCLIPImg2ImgPipeline, DDIMScheduler
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

from customdataset import GenericDatasetFolder
from sampling import unclip_sampling


class DatasetWrapper(Dataset):
    """
    Wraps an existing dataset to produce a standardized dictionary output
    compatible with the generation pipeline.
    """
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset
        self.base_prompt = getattr(original_dataset, 'base_prompt', "")
        self.classes = getattr(original_dataset, 'classes', [])

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, idx):
        data = self.original_dataset[idx]

        if isinstance(data, dict):
            anchor_image = data["image"]
            label = data["label"]
            path = data.get("path", "unknown")
        elif isinstance(data, (tuple, list)):
            anchor_image, label = data[0], data[1] if len(data) >= 2 else -1
            path = "unknown"
            if hasattr(self.original_dataset, 'samples'):
                try:
                    path = os.path.basename(str(self.original_dataset.samples[idx][0]))
                except:
                    pass
            elif hasattr(self.original_dataset, 'dataset') and hasattr(self.original_dataset.dataset, 'samples'):
                try:
                    path = os.path.basename(str(self.original_dataset.dataset.samples[idx][0]))
                except:
                    pass
        else:
            anchor_image = data
            label = -1
            path = "unknown"

        if isinstance(path, Path):
            path = str(path)

        return {
            "image": anchor_image,
            "label": label,
            "path": path,
            "caption": "",
        }


def get_diffusion_pipe(model_name, device):
    """Load the Stable unCLIP pipeline."""
    print(f"Loading model: {model_name}")
    if model_name == "stabilityai/stable-diffusion-2-1-unclip":
        pipe = StableUnCLIPImg2ImgPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float16
        ).to(device)
    else:
        raise ValueError(f"Unsupported model: {model_name}. "
                         f"Use 'stabilityai/stable-diffusion-2-1-unclip'.")
    return pipe


def postprocess(images, image_size):
    """Resize generated images to the target size."""
    images = [(img * 255.0).astype(np.uint8) for img in images]
    images = [cv2.resize(img, (image_size, image_size)) for img in images]
    return images


def save_to_directory(output_dir, generation_type, original_path, class_label,
                      image_data, repeat_idx, embedding_data=None):
    """
    Save a generated image and optionally its CLIP embedding.

    Args:
        output_dir: Base output directory
        generation_type: Type of generation (e.g., 'unclip')
        original_path: Path or basename of the original source image
        class_label: Class label (0-indexed)
        image_data: Generated image (PIL or numpy array)
        repeat_idx: Index of the repeat/sample
        embedding_data: Optional CLIP embedding tensor
    """
    save_directory = os.path.join(output_dir, generation_type)
    Path(save_directory).mkdir(parents=True, exist_ok=True)
    original_filename = Path(original_path).stem
    new_filename_stem = f"class_{class_label + 1:03d}_{original_filename}_{repeat_idx}"

    # Save image
    img_save_path = os.path.join(save_directory, f"{new_filename_stem}.png")
    try:
        if not isinstance(image_data, Image.Image):
            image_data = Image.fromarray(image_data)
        image_data.save(img_save_path)
    except Exception as e:
        print(f"Error saving image {img_save_path}: {e}")

    # Save embedding
    if embedding_data is not None:
        embedding_dir = os.path.join(output_dir, f"{generation_type}_embeddings")
        Path(embedding_dir).mkdir(parents=True, exist_ok=True)
        embedding_save_path = os.path.join(embedding_dir, f"{new_filename_stem}.pt")
        torch.save(embedding_data.cpu(), embedding_save_path)


def generate(dist, dataloader, pipe, args, split, overall_progress, prompt=""):
    """
    Generate synthetic images using the unCLIP pipeline.

    For each batch, encodes images via CLIP, generates new images via diffusion,
    and saves both images and embeddings.
    """
    embeddings = None
    for repeat in range(args.num_samples):
        if dist.is_main_process:
            overall_progress.set_description(
                f"Generating {split} (repeat {repeat + 1}/{args.num_samples})"
            )

        for i, batch in enumerate(dataloader):
            images = torch.cat(batch["image"]["pixel_values"], dim=0)
            paths = np.array(batch["path"])
            labels = np.array(batch["label"])

            # Compute CLIP embeddings
            dtype = next(pipe.image_encoder.parameters()).dtype
            images_for_embeds = images.to(device=args.device, dtype=dtype)
            with torch.no_grad():
                embeddings = pipe.image_encoder(images_for_embeds).image_embeds

            # Generate images via unCLIP
            samples, _ = unclip_sampling(
                pipe=pipe, images=images, prompt=prompt, num_inference_steps=args.num_steps,
                batch_size=len(images), device=args.device, num_samples=1,
                guidance_scale=args.guidance_scale, noise_level=0, output_type="image",
                prefix=f"[{split}] {i + 1}/{len(dataloader)}",
            )
            samples = postprocess(samples, args.image_size)

            # Save generated images and embeddings
            for j, img in enumerate(samples):
                save_to_directory(
                    output_dir=args.output_dir,
                    generation_type="unclip",
                    original_path=paths[j],
                    class_label=labels[j],
                    image_data=img,
                    repeat_idx=repeat,
                    embedding_data=embeddings[j] if embeddings is not None else None
                )

            if dist.is_main_process:
                overall_progress.update(1)
                if overall_progress.n > 5 and overall_progress.total is not None:
                    rate = overall_progress.format_dict.get('rate')
                    if rate and rate > 0:
                        remaining_time = (overall_progress.total - overall_progress.n) / rate
                        end_time = datetime.now() + timedelta(seconds=remaining_time)
                        overall_progress.set_postfix_str(
                            f"Estimated finish: {end_time.strftime('%Y-%m-%d %H:%M:%S')}"
                        )


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic dataset using Stable unCLIP")
    parser.add_argument("--num_samples", type=int, default=4,
                        help="Number of synthetic images per real image")
    parser.add_argument("--model_name", type=str, default="stabilityai/stable-diffusion-2-1-unclip",
                        help="Diffusion model name")
    parser.add_argument("--num_steps", type=int, default=20,
                        help="Number of diffusion steps")
    parser.add_argument("--guidance_scale", type=float, default=5.0,
                        help="Classifier-free guidance scale")
    parser.add_argument("--dataset", type=str, default="CIFAR10",
                        help="Dataset name")
    parser.add_argument("--data_path", type=str, default="./data",
                        help="Root directory of datasets")
    parser.add_argument("--image_size", type=int, default=224,
                        help="Output image size")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size")
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Output directory for generated data")
    parser.add_argument("--train_split", type=str, default="train",
                        help="Training split directory name (e.g., train, train_10)")

    args = parser.parse_args()

    # Initialize distributed training
    timeout_in_hours = timedelta(hours=2)
    init_kwargs = InitProcessGroupKwargs(timeout=timeout_in_hours)
    accelerator = Accelerator(kwargs_handlers=[init_kwargs])
    args.device = accelerator.device

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Set random seeds
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Config: {vars(args)}")

    # Load model
    pipe = get_diffusion_pipe(args.model_name, args.device)
    custom_transform = pipe.feature_extractor

    # Load dataset
    if accelerator.is_main_process:
        print("Main process is preparing the dataset...")

    train_dir = os.path.join(args.data_path, args.dataset, args.train_split)
    val_dir = os.path.join(args.data_path, args.dataset, 'val')

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    original_train_dataset = ImageFolder(root=train_dir, transform=custom_transform)

    if os.path.exists(val_dir):
        original_val_dataset = ImageFolder(root=val_dir, transform=custom_transform)
    else:
        original_val_dataset = original_train_dataset

    accelerator.wait_for_everyone()

    train_dataset = DatasetWrapper(original_train_dataset)
    val_dataset = DatasetWrapper(original_val_dataset)

    train_dataloader = DataLoader(
        train_dataset, args.batch_size, shuffle=True, num_workers=1,
        pin_memory=True, drop_last=True
    )

    # Calculate total batches for progress bar
    total_batches = len(train_dataloader) * args.num_samples

    overall_progress = tqdm(
        total=total_batches,
        desc="Overall Progress",
        disable=not accelerator.is_main_process,
        dynamic_ncols=True
    )

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print("\n" + "=" * 30)
        print("Pre-processing complete. Starting image generation...")
        print("=" * 30)
        generation_start_time = datetime.now()

    # Generate images
    generate(accelerator, train_dataloader, pipe, args, "train", overall_progress)

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        generation_end_time = datetime.now()
        generation_duration = generation_end_time - generation_start_time
        print("\n" + "=" * 30)
        print("Image generation finished.")
        print(f"Total generation time: {generation_duration}")
        print("=" * 30)
        overall_progress.close()

    print(f"Generated samples are saved to {args.output_dir}")


if __name__ == "__main__":
    main()
