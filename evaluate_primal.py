"""
Evaluation script for MSEGA model (Original Paper Version - Two-Stage)
Uses saved Random Forest classifier for evaluation
"""

import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from config import Config
from models.msega import MSEGA
from dataset import TripletBrainTumorDataset, get_val_transform


class MSEGAEvaluatorPrimal:
    """Evaluator for MSEGA model (Two-Stage Paper Version)"""

    def __init__(self, config, checkpoint_path, classifier_path=None):
        self.config = config
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')

        # Initialize MSEGA model (no classifier - paper version)
        self.model = MSEGA(
            img_channels=config.IMG_CHANNELS,
            feature_dim=config.FEATURE_DIM,
            channel_dim=config.CHANNEL_DIM
        ).to(self.device)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Loaded model from {checkpoint_path}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        if 'metrics' in checkpoint:
            print(f"Checkpoint metrics: {checkpoint['metrics']}")

        # Load Random Forest classifier
        if classifier_path is None:
            classifier_path = os.path.join(config.CHECKPOINT_DIR, 'rf_classifier.pkl')

        if os.path.exists(classifier_path):
            with open(classifier_path, 'rb') as f:
                self.rf_classifier = pickle.load(f)
            print(f"Loaded RF classifier from {classifier_path}")
        else:
            print(f"Warning: RF classifier not found at {classifier_path}")
            print("Will train a new RF classifier using training data")
            self.rf_classifier = None

        # Mixed precision
        self.use_amp = config.USE_MIXED_PRECISION and self.device.type == 'cuda'

    @torch.no_grad()
    def extract_embeddings(self, dataloader):
        """Extract embeddings from all images"""
        self.model.eval()
        all_embeddings = []
        all_labels = []
        all_attention_maps = []

        for triplet in tqdm(dataloader, desc='Extracting embeddings'):
            # Only use anchor to avoid duplicates
            anchor_img = triplet['anchor']['image'].to(self.device)
            anchor_label = triplet['anchor']['label'].numpy()

            with autocast(enabled=self.use_amp):
                features, attention = self.model(anchor_img, return_attention=True)

            all_embeddings.append(features.cpu().numpy())
            all_labels.extend(anchor_label)
            all_attention_maps.append(attention.cpu().numpy())

        embeddings = np.vstack(all_embeddings)
        labels = np.array(all_labels)
        attention_maps = np.vstack(all_attention_maps)

        return embeddings, labels, attention_maps

    def compute_embedding_quality(self, embeddings, labels):
        """Compute embedding quality metrics"""
        class_0_emb = embeddings[labels == 0]
        class_1_emb = embeddings[labels == 1]

        # Intra-class variance
        var_0 = np.mean(np.var(class_0_emb, axis=0))
        var_1 = np.mean(np.var(class_1_emb, axis=0))
        intra_class_var = (var_0 + var_1) / 2

        # Inter-class distance (Euclidean distance between centroids)
        centroid_0 = np.mean(class_0_emb, axis=0)
        centroid_1 = np.mean(class_1_emb, axis=0)
        inter_class_dist = np.linalg.norm(centroid_0 - centroid_1)

        return {
            'intra_class_variance': intra_class_var,
            'inter_class_distance': inter_class_dist
        }

    def plot_confusion_matrix(self, cm, save_path='confusion_matrix.png'):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['No Tumor', 'Tumor'],
                   yticklabels=['No Tumor', 'Tumor'])
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix (Primal - RF Classifier)')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
        plt.close()

    def evaluate(self, split='test'):
        """Run full evaluation using Random Forest classifier"""
        # Create dataloaders
        train_dataset = TripletBrainTumorDataset(
            data_dir=self.config.TRAIN_DIR,
            transform=get_val_transform(self.config.IMG_SIZE),
            with_masks=True,
            img_size=self.config.IMG_SIZE
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        if split == 'test':
            data_dir = self.config.TEST_DIR
        elif split == 'valid':
            data_dir = self.config.VALID_DIR
        else:
            raise ValueError(f"Invalid split: {split}")

        eval_dataset = TripletBrainTumorDataset(
            data_dir=data_dir,
            transform=get_val_transform(self.config.IMG_SIZE),
            with_masks=True,
            img_size=self.config.IMG_SIZE
        )
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # Extract embeddings
        print("\nExtracting training embeddings...")
        train_embeddings, train_labels, _ = self.extract_embeddings(train_loader)

        print(f"\nExtracting {split} embeddings...")
        eval_embeddings, eval_labels, attention_maps = self.extract_embeddings(eval_loader)

        # Train or use existing RF classifier
        if self.rf_classifier is None:
            from sklearn.ensemble import RandomForestClassifier
            print("\nTraining Random Forest classifier...")
            self.rf_classifier = RandomForestClassifier(
                n_estimators=self.config.RF_N_ESTIMATORS,
                max_depth=self.config.RF_MAX_DEPTH,
                min_samples_split=self.config.RF_MIN_SAMPLES_SPLIT,
                min_samples_leaf=self.config.RF_MIN_SAMPLES_LEAF,
                random_state=42,
                n_jobs=-1
            )
            self.rf_classifier.fit(train_embeddings, train_labels)

        # Predict
        preds = self.rf_classifier.predict(eval_embeddings)
        probs = self.rf_classifier.predict_proba(eval_embeddings)[:, 1]

        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(eval_labels, preds),
            'precision': precision_score(eval_labels, preds, zero_division=0),
            'recall': recall_score(eval_labels, preds, zero_division=0),
            'f1': f1_score(eval_labels, preds, zero_division=0),
            'auc': roc_auc_score(eval_labels, probs)
        }

        # Confusion matrix
        cm = confusion_matrix(eval_labels, preds)

        # Compute embedding quality
        emb_quality = self.compute_embedding_quality(eval_embeddings, eval_labels)

        # Print results
        print("\n" + "="*60)
        print(f"EVALUATION RESULTS - PRIMAL ({split.upper()} SET)")
        print("="*60)
        print("\nClassification Metrics (Random Forest):")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  AUC:       {metrics['auc']:.4f}")

        print("\nEmbedding Quality:")
        print(f"  Intra-class Variance:  {emb_quality['intra_class_variance']:.2f}")
        print(f"  Inter-class Distance:  {emb_quality['inter_class_distance']:.2f}")

        print("\nConfusion Matrix:")
        print(f"  TN: {cm[0,0]:4d}  |  FP: {cm[0,1]:4d}")
        print(f"  FN: {cm[1,0]:4d}  |  TP: {cm[1,1]:4d}")
        print("="*60)

        # Save visualizations
        os.makedirs('results', exist_ok=True)
        self.plot_confusion_matrix(cm, 'results/confusion_matrix_primal.png')

        # Save results
        results = {
            'metrics': {k: float(v) for k, v in metrics.items()},
            'embedding_quality': {k: float(v) for k, v in emb_quality.items()},
            'confusion_matrix': cm.tolist()
        }

        import json
        with open('results/evaluation_results_primal.json', 'w') as f:
            json.dump(results, f, indent=2)

        print("\nResults saved to 'results/' directory")

        return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate MSEGA model (Primal - Two-Stage)')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model_primal.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--classifier', type=str, default=None,
                       help='Path to RF classifier (default: checkpoints/rf_classifier.pkl)')
    parser.add_argument('--split', type=str, default='test', choices=['test', 'valid'],
                       help='Dataset split to evaluate on')

    args = parser.parse_args()

    # Load configuration
    config = Config()

    # Create evaluator
    evaluator = MSEGAEvaluatorPrimal(config, args.checkpoint, args.classifier)

    # Run evaluation
    results = evaluator.evaluate(split=args.split)


if __name__ == '__main__':
    main()
