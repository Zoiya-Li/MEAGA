"""
Training script for MSEGA model (End-to-End version)
Based on Algorithm 1 in the paper, with classification head for E2E training
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pickle

from config import Config
from models.msega import MSEGA
from losses.iell import InterpretableEmbeddingLearningLoss
from dataset import TripletBrainTumorDataset, get_train_transform, get_val_transform


class MSEGAWithClassifier(nn.Module):
    """MSEGA model with classification head for end-to-end training"""

    def __init__(self, base_model, feature_dim=1024, num_classes=2):
        super().__init__()
        self.base_model = base_model
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_dim, num_classes)
        )

    def forward(self, x, return_attention=False):
        if return_attention:
            features, attention = self.base_model(x, return_attention=True)
            logits = self.classifier(features)
            return features, attention, logits
        else:
            features = self.base_model(x, return_attention=False)
            logits = self.classifier(features)
            return features, logits


class MSEGATrainer:
    """Trainer for MSEGA model with E2E classification"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')

        # Create checkpoint directory
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

        # Initialize base model
        base_model = MSEGA(
            img_channels=config.IMG_CHANNELS,
            feature_dim=config.FEATURE_DIM,
            channel_dim=config.CHANNEL_DIM
        )

        # Wrap with classifier
        self.model = MSEGAWithClassifier(
            base_model=base_model,
            feature_dim=config.FEATURE_DIM,
            num_classes=2
        ).to(self.device)

        # Initialize loss functions
        self.criterion_iell = InterpretableEmbeddingLearningLoss(
            margin=config.MARGIN,
            lambda_emb=config.LAMBDA_EMB,
            lambda_reg=config.LAMBDA_REG,
            smoothing_factor=config.SMOOTHING_FACTOR
        ).to(self.device)

        self.criterion_ce = nn.CrossEntropyLoss()

        # Initialize optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.LEARNING_RATE
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=config.LR_FACTOR,
            patience=config.LR_PATIENCE,
            min_lr=config.MIN_LR
        )

        # Mixed precision training
        self.use_amp = config.USE_MIXED_PRECISION and self.device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None

        # Initialize dataloaders
        self.train_loader = self._create_dataloader('train')
        self.val_loader = self._create_dataloader('valid')

        # Training history
        self.history = {
            'train_loss': [],
            'val_accuracy': []
        }

        self.best_val_acc = 0.0
        self.current_epoch = 0

    def _create_dataloader(self, split):
        """Create dataloader for given split"""
        if split == 'train':
            data_dir = self.config.TRAIN_DIR
            transform = get_train_transform(self.config.IMG_SIZE)
            shuffle = True
        else:
            data_dir = self.config.VALID_DIR
            transform = get_val_transform(self.config.IMG_SIZE)
            shuffle = False

        dataset = TripletBrainTumorDataset(
            data_dir=data_dir,
            transform=transform,
            with_masks=True,
            img_size=self.config.IMG_SIZE
        )

        use_pin_memory = (self.device.type == 'cuda')
        num_workers = 4 if self.device.type == 'cuda' else 0

        dataloader = DataLoader(
            dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=use_pin_memory
        )

        return dataloader

    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        epoch_losses = []
        correct = 0
        total = 0
        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.NUM_EPOCHS}')

        for batch_idx, triplet in enumerate(pbar):
            # Move data to device
            anchor_img = triplet['anchor']['image'].to(self.device)
            positive_img = triplet['positive']['image'].to(self.device)
            negative_img = triplet['negative']['image'].to(self.device)

            anchor_mask = triplet['anchor']['mask'].to(self.device)
            positive_mask = triplet['positive']['mask'].to(self.device)
            negative_mask = triplet['negative']['mask'].to(self.device)

            anchor_label = triplet['anchor']['label'].to(self.device)
            positive_label = triplet['positive']['label'].to(self.device)
            negative_label = triplet['negative']['label'].to(self.device)

            # Forward pass with mixed precision
            with autocast(enabled=self.use_amp):
                # Get features, attention maps, and logits
                anchor_feat, anchor_att, anchor_logits = self.model(anchor_img, return_attention=True)
                positive_feat, positive_att, positive_logits = self.model(positive_img, return_attention=True)
                negative_feat, negative_att, negative_logits = self.model(negative_img, return_attention=True)

                # Prepare inputs for IELL loss
                embeddings = {
                    'anchor': anchor_feat,
                    'positive': positive_feat,
                    'negative': negative_feat
                }

                attention_maps = {
                    'anchor': anchor_att,
                    'positive': positive_att,
                    'negative': negative_att
                }

                masks = {
                    'anchor': anchor_mask,
                    'positive': positive_mask,
                    'negative': negative_mask
                }

                # IELL loss (triplet + attention)
                loss_dict = self.criterion_iell(embeddings, attention_maps, masks)
                loss_iell = loss_dict['total']

                # Cross-entropy loss for classification
                all_logits = torch.cat([anchor_logits, positive_logits, negative_logits], dim=0)
                all_labels = torch.cat([anchor_label, positive_label, negative_label], dim=0)
                loss_ce = self.criterion_ce(all_logits, all_labels)

                # Total loss: IELL + CE
                loss = loss_iell + loss_ce

                # Scale loss for gradient accumulation
                loss = loss / self.config.ACCUMULATION_STEPS

            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Update weights every ACCUMULATION_STEPS
            if (batch_idx + 1) % self.config.ACCUMULATION_STEPS == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRAD_CLIP)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRAD_CLIP)
                    self.optimizer.step()

                self.optimizer.zero_grad()

            # Calculate accuracy
            with torch.no_grad():
                preds = all_logits.argmax(dim=1)
                correct += (preds == all_labels).sum().item()
                total += all_labels.size(0)

            # Record loss
            epoch_losses.append(loss.item() * self.config.ACCUMULATION_STEPS)

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item() * self.config.ACCUMULATION_STEPS:.3f}',
                'ce': f'{loss_ce.item():.3f}',
                'iell': f'{loss_iell.item():.3f}',
                'acc': f'{correct/total:.3f}'
            })

        avg_loss = np.mean(epoch_losses)
        train_acc = correct / total
        return avg_loss, train_acc

    @torch.no_grad()
    def validate(self):
        """Validate using classification head (E2E)"""
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []

        for triplet in tqdm(self.val_loader, desc='Validating', leave=False):
            # Only use anchor for validation (avoid duplicates)
            anchor_img = triplet['anchor']['image'].to(self.device)
            anchor_label = triplet['anchor']['label'].numpy()

            with autocast(enabled=self.use_amp):
                _, logits = self.model(anchor_img, return_attention=False)

            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(anchor_label)
            all_probs.extend(probs[:, 1].cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # Calculate metrics
        acc = accuracy_score(all_labels, all_preds)

        # Additional metrics
        try:
            precision = precision_score(all_labels, all_preds, zero_division=0)
            recall = recall_score(all_labels, all_preds, zero_division=0)
            f1 = f1_score(all_labels, all_preds, zero_division=0)
            auc = roc_auc_score(all_labels, all_probs)
        except:
            precision = recall = f1 = auc = 0.0

        return {
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc
        }

    def train(self):
        """Main training loop"""
        print(f"Starting E2E training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Physical batch size: {self.config.BATCH_SIZE} (triplet = {self.config.BATCH_SIZE*3} images)")
        print(f"Gradient accumulation steps: {self.config.ACCUMULATION_STEPS}")
        print(f"Effective batch size: {self.config.EFFECTIVE_BATCH_SIZE}")
        print(f"Image size: {self.config.IMG_SIZE}×{self.config.IMG_SIZE}")
        print(f"Mixed precision: {self.use_amp}")
        print(f"Learning rate: {self.config.LEARNING_RATE}, Warmup: {self.config.WARMUP_EPOCHS} epochs")

        for epoch in range(self.config.NUM_EPOCHS):
            self.current_epoch = epoch

            # Learning rate warmup
            if epoch < self.config.WARMUP_EPOCHS:
                warmup_factor = (epoch + 1) / self.config.WARMUP_EPOCHS
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.config.LEARNING_RATE * warmup_factor
                print(f"Warmup LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            self.history['train_loss'].append(train_loss)

            # Validate
            metrics = self.validate()
            val_acc = metrics['accuracy']
            self.history['val_accuracy'].append(val_acc)

            # Learning rate scheduling (after warmup)
            if epoch >= self.config.WARMUP_EPOCHS:
                self.scheduler.step(val_acc)

            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}: "
                  f"Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
                  f"Val Acc={val_acc:.4f}, F1={metrics['f1']:.4f}, AUC={metrics['auc']:.4f}, "
                  f"LR={current_lr:.6f}")

            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'val_accuracy': val_acc,
                    'metrics': metrics,
                    'train_loss': train_loss
                }, self.config.BEST_MODEL_PATH)
                print(f"✓ Best model saved! Accuracy: {val_acc:.4f}")

            # Early stopping if LR too small
            if current_lr < self.config.MIN_LR * 1.5:
                print(f"Learning rate {current_lr:.2e} below threshold. Stopping.")
                break

        print("\n" + "="*60)
        print("Training completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        print("="*60)


def main():
    # Load configuration
    config = Config()

    # Create trainer
    trainer = MSEGATrainer(config)

    # Train model
    trainer.train()

    # Save training history
    with open(os.path.join(config.CHECKPOINT_DIR, 'training_history.pkl'), 'wb') as f:
        pickle.dump(trainer.history, f)


if __name__ == '__main__':
    main()
