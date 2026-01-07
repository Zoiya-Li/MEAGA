"""
Training script for MSEGA model (Original Paper Version)
Two-stage approach:
1. Train embedding model with IELL loss (triplet + attention)
2. Use Random Forest classifier for evaluation

Based on Algorithm 1 in the paper:
Multi-scale Embedding with Guided Attention for Medical Image Analysis
Engineering Applications of Artificial Intelligence 162 (2025) 112319
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pickle

from config import Config
from models.msega import MSEGA
from losses.iell import InterpretableEmbeddingLearningLoss
from dataset import TripletBrainTumorDataset, get_train_transform, get_val_transform


class MSEGATrainerPrimal:
    """Trainer for MSEGA model - Original Paper Version (Two-Stage)"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')

        # Create checkpoint directory
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

        # Initialize MSEGA model (no classifier - paper version)
        self.model = MSEGA(
            img_channels=config.IMG_CHANNELS,
            feature_dim=config.FEATURE_DIM,
            channel_dim=config.CHANNEL_DIM
        ).to(self.device)

        # Initialize IELL loss (Equation 13: L_IELL = L_emb + L_int + L_reg)
        self.criterion = InterpretableEmbeddingLearningLoss(
            margin=config.MARGIN,
            lambda_emb=config.LAMBDA_EMB,
            lambda_reg=config.LAMBDA_REG,
            smoothing_factor=config.SMOOTHING_FACTOR
        ).to(self.device)

        # Initialize optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.LEARNING_RATE
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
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
            'val_accuracy': [],
            'l_emb': [],
            'l_int': [],
            'l_reg': []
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
        """Train for one epoch using IELL loss"""
        self.model.train()
        epoch_losses = []
        epoch_l_emb = []
        epoch_l_int = []
        epoch_l_reg = []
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

            # Forward pass with mixed precision
            with autocast(enabled=self.use_amp):
                # Get features and attention maps
                anchor_feat, anchor_att = self.model(anchor_img, return_attention=True)
                positive_feat, positive_att = self.model(positive_img, return_attention=True)
                negative_feat, negative_att = self.model(negative_img, return_attention=True)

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

                # IELL loss (Equation 13)
                loss_dict = self.criterion(embeddings, attention_maps, masks)
                loss = loss_dict['total']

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

            # Record losses
            epoch_losses.append(loss.item() * self.config.ACCUMULATION_STEPS)
            epoch_l_emb.append(loss_dict['l_emb'].item())
            epoch_l_int.append(loss_dict['l_int'].item())
            epoch_l_reg.append(loss_dict['l_reg'].item())

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item() * self.config.ACCUMULATION_STEPS:.4f}',
                'emb': f'{loss_dict["l_emb"].item():.4f}',
                'int': f'{loss_dict["l_int"].item():.4f}',
                'reg': f'{loss_dict["l_reg"].item():.4f}'
            })

        avg_loss = np.mean(epoch_losses)
        avg_l_emb = np.mean(epoch_l_emb)
        avg_l_int = np.mean(epoch_l_int)
        avg_l_reg = np.mean(epoch_l_reg)

        return avg_loss, avg_l_emb, avg_l_int, avg_l_reg

    @torch.no_grad()
    def extract_embeddings(self, dataloader):
        """Extract embeddings from all images"""
        self.model.eval()
        all_embeddings = []
        all_labels = []

        for triplet in tqdm(dataloader, desc='Extracting embeddings', leave=False):
            # Only use anchor to avoid duplicates
            anchor_img = triplet['anchor']['image'].to(self.device)
            anchor_label = triplet['anchor']['label'].numpy()

            with autocast(enabled=self.use_amp):
                features = self.model(anchor_img, return_attention=False)

            all_embeddings.append(features.cpu().numpy())
            all_labels.extend(anchor_label)

        embeddings = np.vstack(all_embeddings)
        labels = np.array(all_labels)

        return embeddings, labels

    def validate(self):
        """Validate using Random Forest classifier (Paper method)"""
        # Extract embeddings from train and validation sets
        train_embeddings, train_labels = self.extract_embeddings(self.train_loader)
        val_embeddings, val_labels = self.extract_embeddings(self.val_loader)

        # Train Random Forest classifier
        rf_classifier = RandomForestClassifier(
            n_estimators=self.config.RF_N_ESTIMATORS,
            max_depth=self.config.RF_MAX_DEPTH,
            min_samples_split=self.config.RF_MIN_SAMPLES_SPLIT,
            min_samples_leaf=self.config.RF_MIN_SAMPLES_LEAF,
            random_state=42,
            n_jobs=-1
        )

        rf_classifier.fit(train_embeddings, train_labels)

        # Predict on validation set
        val_preds = rf_classifier.predict(val_embeddings)
        val_probs = rf_classifier.predict_proba(val_embeddings)[:, 1]

        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(val_labels, val_preds),
            'precision': precision_score(val_labels, val_preds, zero_division=0),
            'recall': recall_score(val_labels, val_preds, zero_division=0),
            'f1': f1_score(val_labels, val_preds, zero_division=0),
            'auc': roc_auc_score(val_labels, val_probs)
        }

        return metrics, rf_classifier

    def train(self):
        """Main training loop"""
        print(f"Starting PRIMAL (Two-Stage) training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Physical batch size: {self.config.BATCH_SIZE} (triplet = {self.config.BATCH_SIZE*3} images)")
        print(f"Gradient accumulation steps: {self.config.ACCUMULATION_STEPS}")
        print(f"Effective batch size: {self.config.EFFECTIVE_BATCH_SIZE}")
        print(f"Image size: {self.config.IMG_SIZE}x{self.config.IMG_SIZE}")
        print(f"Mixed precision: {self.use_amp}")
        print(f"Learning rate: {self.config.LEARNING_RATE}, Warmup: {self.config.WARMUP_EPOCHS} epochs")
        print(f"IELL Loss: margin={self.config.MARGIN}, lambda_reg={self.config.LAMBDA_REG}")
        print("="*60)

        for epoch in range(self.config.NUM_EPOCHS):
            self.current_epoch = epoch

            # Learning rate warmup
            if epoch < self.config.WARMUP_EPOCHS:
                warmup_factor = (epoch + 1) / self.config.WARMUP_EPOCHS
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.config.LEARNING_RATE * warmup_factor
                print(f"Warmup LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            # Train
            train_loss, l_emb, l_int, l_reg = self.train_epoch(epoch)
            self.history['train_loss'].append(train_loss)
            self.history['l_emb'].append(l_emb)
            self.history['l_int'].append(l_int)
            self.history['l_reg'].append(l_reg)

            # Validate using Random Forest
            metrics, rf_classifier = self.validate()
            val_acc = metrics['accuracy']
            self.history['val_accuracy'].append(val_acc)

            # Learning rate scheduling (after warmup)
            if epoch >= self.config.WARMUP_EPOCHS:
                self.scheduler.step(train_loss)

            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}: "
                  f"Loss={train_loss:.4f} (emb={l_emb:.4f}, int={l_int:.4f}, reg={l_reg:.4f}), "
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
                }, os.path.join(self.config.CHECKPOINT_DIR, 'best_model_primal.pth'))

                # Also save the RF classifier
                with open(os.path.join(self.config.CHECKPOINT_DIR, 'rf_classifier.pkl'), 'wb') as f:
                    pickle.dump(rf_classifier, f)

                print(f"  Best model saved! Accuracy: {val_acc:.4f}")

            # Early stopping if LR too small
            if current_lr < self.config.MIN_LR * 1.5:
                print(f"Learning rate {current_lr:.2e} below threshold. Stopping.")
                break

        print("\n" + "="*60)
        print("Training completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        print(f"Target accuracy (paper): 0.9860")
        print("="*60)


def main():
    # Load configuration
    config = Config()

    # Create trainer
    trainer = MSEGATrainerPrimal(config)

    # Train model
    trainer.train()

    # Save training history
    with open(os.path.join(config.CHECKPOINT_DIR, 'training_history_primal.pkl'), 'wb') as f:
        pickle.dump(trainer.history, f)


if __name__ == '__main__':
    main()
