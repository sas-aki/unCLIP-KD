"""
Main training script for unCLIP-KD distillation.
Supports Distributed Data Parallel (DDP) training.
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import random
import numpy as np

import warnings
warnings.filterwarnings(
    "ignore",
    message="The epoch parameter in `scheduler.step\\(\\)` was not necessary.*",
    category=UserWarning
)

from dataset import UnclipAndRealDataset
from model import PreActSEResNet18, ViT_Small_Patch16_224, AlexNet_224, ConvNetV3_224, MobileNetV2_224
from trainer import Trainer


def setup_ddp():
    """Initialize Distributed Data Parallel environment."""
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))


def main(args):
    setup_ddp()
    local_rank = int(os.environ['LOCAL_RANK'])
    is_main_process = local_rank == 0

    # Set random seeds for reproducibility
    torch.manual_seed(args.random_seed)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Data augmentation for training
    train_transforms_list = [
        transforms.RandomResizedCrop(args.train_image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=args.normalization_mean, std=args.normalization_std)
    ]
    train_transform = transforms.Compose(train_transforms_list)

    # Validation transform
    val_transform = transforms.Compose([
        transforms.Resize(args.val_image_size),
        transforms.CenterCrop(args.val_image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=args.normalization_mean, std=args.normalization_std)
    ])

    # Create datasets
    train_dataset = UnclipAndRealDataset(
        root_dir=args.data_root,
        dataset_name=args.dataset,
        split=args.train_split,
        transform=train_transform,
        embedding_dim=args.embedding_dim,
        num_gen_images_per_real=args.num_gen_images_per_real,
        unclip_dataset_suffix=args.unclip_dataset_suffix
    )
    val_dataset = UnclipAndRealDataset(
        root_dir=args.data_root,
        dataset_name=args.dataset,
        split='val',
        transform=val_transform,
        embedding_dim=args.embedding_dim,
        unclip_dataset_suffix=args.unclip_dataset_suffix
    )

    # Create distributed samplers and data loaders
    train_sampler = DistributedSampler(train_dataset)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, sampler=val_sampler,
        num_workers=args.num_workers, pin_memory=True
    )

    if is_main_process:
        print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
        print(f"Model: {args.model}")
        print(f"Embedding Dim: {args.embedding_dim}")
        print(f"Embedding Loss Weight: {args.embedding_loss_weight}")
        print(f"Use Synthetic Labels: {args.use_synthetic_labels}")
        print(f"Num Gen Images per Real: {args.num_gen_images_per_real}")

    # Build model
    model_builders = {
        'resnet18': PreActSEResNet18,
        'vit_s_16': ViT_Small_Patch16_224,
        'alexnet': AlexNet_224,
        'convnetv3': ConvNetV3_224,
        'mobilenet': MobileNetV2_224,
    }
    if args.model not in model_builders:
        raise ValueError(f"Unknown model name: {args.model}")

    model = model_builders[args.model](
        num_classes=len(train_dataset.classes),
        embedding_dim=args.embedding_dim
    ).to(local_rank)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # Loss functions
    criterion_label = nn.CrossEntropyLoss()
    criterion_embedding = nn.CosineEmbeddingLoss()

    # Optimizer
    if args.optimizer.lower() == 'adamw':
        if is_main_process:
            print(f"Using AdamW optimizer. LR: {args.learning_rate}, WeightDecay: {args.weight_decay}")
        optimizer = optim.AdamW(
            model.parameters(), lr=args.learning_rate,
            betas=args.adam_betas, eps=args.adam_eps, weight_decay=args.weight_decay
        )
    else:
        if is_main_process:
            print(f"Using SGD optimizer. LR: {args.learning_rate}, WeightDecay: {args.weight_decay}, Momentum: {args.momentum}")
        optimizer = optim.SGD(
            model.parameters(), lr=args.learning_rate,
            momentum=args.momentum, weight_decay=args.weight_decay
        )

    # Learning rate scheduler with optional warmup
    if args.warmup_epochs > 0 and args.epochs > args.warmup_epochs:
        if is_main_process:
            print(f"Using {args.warmup_epochs} epochs of Linear Warmup.")
        warmup_scheduler = LinearLR(
            optimizer, start_factor=1e-6, end_factor=1.0, total_iters=args.warmup_epochs
        )
        main_scheduler = CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.warmup_epochs, eta_min=args.min_lr
        )
        scheduler = SequentialLR(
            optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[args.warmup_epochs]
        )
    else:
        if args.warmup_epochs > 0 and is_main_process:
            print(f"Warning: warmup_epochs ({args.warmup_epochs}) >= epochs ({args.epochs}). Disabling warmup.")
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    # Initialize trainer and start training
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion_label=criterion_label,
        criterion_embedding=criterion_embedding,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        local_rank=local_rank,
        is_main_process=is_main_process,
        embedding_loss_weight=args.embedding_loss_weight,
        use_synthetic_labels=args.use_synthetic_labels,
        log_interval=args.log_interval
    )

    trainer.train()

    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='unCLIP-KD Distillation Training with DDP')

    # Model
    parser.add_argument('--model', type=str, default='resnet18',
                        choices=['resnet18', 'vit_s_16', 'alexnet', 'convnetv3', 'mobilenet'],
                        help='Model architecture to use')

    # Data
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Root directory of datasets')
    parser.add_argument('--dataset', type=str, default='CIFAR10',
                        help='Dataset name (e.g., CIFAR10, CIFAR100, STL10, OxfordFlowers, TinyImageNet)')
    parser.add_argument('--train_split', type=str, default='train',
                        help='Training data split name (e.g., train, train_1, train_10)')

    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size per GPU')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.1,
                        help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='Weight decay')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                        help='Minimum learning rate for CosineAnnealingLR')

    # Embedding / distillation
    parser.add_argument('--embedding_loss_weight', type=float, default=1.0,
                        help='Weight of embedding (CLIP) loss')
    parser.add_argument('--embedding_dim', type=int, default=1024,
                        help='Embedding vector dimension')
    parser.add_argument('--num_gen_images_per_real', type=int, default=1,
                        help='Max number of generated images per real image in dataset (0: real images only)')
    parser.add_argument('--unclip_dataset_suffix', type=str, default='_unclip',
                        help='Directory suffix for generated images')
    parser.add_argument('--use_synthetic_labels', action='store_true',
                        help='Use synthetic image labels for classification loss')

    # Optimizer
    parser.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'adamw'],
                        help='Optimizer type')
    parser.add_argument('--warmup_epochs', type=int, default=0,
                        help='Number of warmup epochs (0: no warmup)')
    parser.add_argument('--adam_betas', type=float, nargs=2, default=[0.9, 0.999],
                        help='AdamW beta parameters')
    parser.add_argument('--adam_eps', type=float, default=1e-8,
                        help='AdamW epsilon parameter')

    # Image preprocessing
    parser.add_argument('--train_image_size', type=int, default=224)
    parser.add_argument('--val_image_size', type=int, default=224)
    parser.add_argument('--normalization_mean', type=tuple, default=(0.48145466, 0.4578275, 0.40821073))
    parser.add_argument('--normalization_std', type=tuple, default=(0.26862954, 0.26130258, 0.27577711))

    # Misc
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--log_interval', type=int, default=100,
                        help='Log output interval (in batches)')

    args = parser.parse_args()

    main(args)
