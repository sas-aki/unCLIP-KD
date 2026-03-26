"""
Training and validation loop for unCLIP-KD distillation.
"""

import torch
from tqdm import tqdm
import sys
import time
import datetime


class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion_label, criterion_embedding,
                 optimizer, scheduler, epochs, local_rank, is_main_process,
                 embedding_loss_weight=1.0, use_synthetic_labels=False, log_interval=100):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion_label = criterion_label
        self.criterion_embedding = criterion_embedding
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.epochs = epochs
        self.local_rank = local_rank
        self.is_main_process = is_main_process
        self.embedding_loss_weight = embedding_loss_weight
        self.use_synthetic_labels = use_synthetic_labels
        self.log_interval = log_interval
        self.best_accuracy = 0.0

    def train(self):
        """Main training loop."""
        for epoch in range(self.epochs):
            self.train_loader.sampler.set_epoch(epoch)

            self.train_one_epoch(epoch)
            current_accuracy = self.validate(epoch)

            if self.is_main_process and current_accuracy > self.best_accuracy:
                self.best_accuracy = current_accuracy
                print(f"New best accuracy: {self.best_accuracy:.2f}% at epoch {epoch+1}")

            self.scheduler.step()

        if self.is_main_process:
            print("\n============================================================")
            print(f"Training finished. Best Validation Accuracy: {self.best_accuracy:.2f}%")
            print("============================================================")

    def train_one_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0

        if self.is_main_process and sys.stdout.isatty():
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Training]")
        else:
            pbar = self.train_loader

        epoch_start_time = time.time()

        for i, batch in enumerate(pbar):
            images = batch['image'].to(self.local_rank, non_blocking=True)
            labels = batch['label'].to(self.local_rank, non_blocking=True)
            target_embeddings = batch['embedding'].to(self.local_rank, non_blocking=True)
            is_real_mask = batch['is_real'].to(self.local_rank, non_blocking=True)

            outputs, features = self.model(images, return_features=True)
            predicted_embeddings = features[-1]

            target = torch.ones(images.size(0)).to(self.local_rank)

            # Embedding loss (computed on all images: real + synthetic)
            loss_emb = self.criterion_embedding(predicted_embeddings, target_embeddings, target)

            # Classification loss
            if self.use_synthetic_labels:
                # Use all labels (real + synthetic) for classification loss
                loss_lab = self.criterion_label(outputs, labels)
            else:
                # Use only real image labels for classification loss
                if is_real_mask.any():
                    real_outputs = outputs[is_real_mask]
                    real_labels = labels[is_real_mask]
                    loss_lab = self.criterion_label(real_outputs, real_labels)
                else:
                    loss_lab = torch.tensor(0.0, device=self.local_rank)

            # Total loss
            loss = loss_lab + self.embedding_loss_weight * loss_emb

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

            if self.is_main_process:
                batches_done = i + 1
                time_elapsed = time.time() - epoch_start_time

                if batches_done > 0:
                    batches_left = len(self.train_loader) - batches_done
                    time_per_batch = time_elapsed / batches_done
                    eta_seconds = time_per_batch * batches_left
                    eta_formatted = str(datetime.timedelta(seconds=int(eta_seconds)))
                else:
                    eta_formatted = "Calculating..."

                current_lr = self.optimizer.param_groups[0]['lr']
                if isinstance(pbar, tqdm):
                    pbar.set_postfix({
                        'Loss': f'{loss.item():.4f}',
                        'LR': f'{current_lr:.6f}',
                        'ETA': eta_formatted
                    })
                elif (i + 1) % self.log_interval == 0:
                    print(f"Epoch {epoch+1}/{self.epochs} | Batch {i+1}/{len(self.train_loader)} | "
                          f"Loss: {loss.item():.4f} (Label: {loss_lab.item():.4f}, Emb: {loss_emb.item():.4f}) | "
                          f"LR: {current_lr:.6f} | ETA: {eta_formatted}")

        if self.is_main_process:
            avg_loss = total_loss / len(self.train_loader)
            epoch_duration = str(datetime.timedelta(seconds=int(time.time() - epoch_start_time)))
            print(f"Epoch {epoch+1} Train Avg Loss: {avg_loss:.4f} | Duration: {epoch_duration}")

    def validate(self, epoch):
        """Validate and return accuracy."""
        self.model.eval()
        total_correct = 0
        total_samples = 0

        if self.is_main_process and sys.stdout.isatty():
            pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Validation]")
        else:
            pbar = self.val_loader

        with torch.no_grad():
            for batch in pbar:
                images = batch['image'].to(self.local_rank, non_blocking=True)
                labels = batch['label'].to(self.local_rank, non_blocking=True)

                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)

                total_samples += labels.size(0)
                total_correct += (predicted == labels).sum().item()

        total_correct_tensor = torch.tensor(total_correct).to(self.local_rank)
        total_samples_tensor = torch.tensor(total_samples).to(self.local_rank)

        torch.distributed.all_reduce(total_correct_tensor, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(total_samples_tensor, op=torch.distributed.ReduceOp.SUM)

        accuracy = 100 * total_correct_tensor.item() / total_samples_tensor.item()

        if self.is_main_process:
            print(f"Epoch {epoch+1} Validation Accuracy: {accuracy:.2f}%")

        return accuracy
