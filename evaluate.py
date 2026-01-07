"""
Evaluation script for MSEGA model (End-to-End version)
Computes metrics: Accuracy, Precision, Recall, F1, AUC
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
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

from config import Config
from models.msega import MSEGA
from dataset import TripletBrainTumorDataset, get_val_transform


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


class MSEGAEvaluator:
    """Evaluator for MSEGA model (E2E version)"""

    def __init__(self, config, checkpoint_path):
        self.config = config
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')

        # Initialize base model
        base_model = MSEGA(
            img_channels=config.IMG_CHANNELS,
            feature_dim=config.FEATURE_DIM,
            channel_dim=config.CHANNEL_DIM
        )

        # Wrap with classifier (same as training)
        self.model = MSEGAWithClassifier(
            base_model=base_model,
            feature_dim=config.FEATURE_DIM,
            num_classes=2
        ).to(self.device)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # Print checkpoint info
        print(f"Loaded model from {checkpoint_path}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        if 'metrics' in checkpoint:
            print(f"Checkpoint metrics: {checkpoint['metrics']}")
        
    @torch.no_grad()
    def evaluate_e2e(self, dataloader):
        """Evaluate using the built-in E2E classifier"""
        all_preds = []
        all_labels = []
        all_probs = []
        all_embeddings = []
        all_attention_maps = []

        for triplet in tqdm(dataloader, desc='Evaluating'):
            # Only use anchor to avoid duplicates
            anchor_img = triplet['anchor']['image'].to(self.device)
            anchor_label = triplet['anchor']['label'].numpy()

            # Get features, attention, and logits
            features, attention, logits = self.model(anchor_img, return_attention=True)

            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(anchor_label)
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_embeddings.append(features.cpu().numpy())
            all_attention_maps.append(attention.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        embeddings = np.vstack(all_embeddings)
        attention_maps = np.vstack(all_attention_maps)

        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'f1': f1_score(all_labels, all_preds, zero_division=0),
            'auc': roc_auc_score(all_labels, all_probs)
        }

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)

        return metrics, cm, embeddings, all_labels, attention_maps
    
    def compute_embedding_quality(self, embeddings, labels):
        """
        Compute embedding quality metrics:
        - Intra-class variance
        - Inter-class distance
        """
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
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
        plt.close()
    
    def visualize_tsne(self, embeddings, labels, save_path='tsne_visualization.png'):
        """Visualize embeddings using t-SNE"""
        from sklearn.manifold import TSNE
        
        print("\nComputing t-SNE...")
        tsne = TSNE(
            n_components=2,
            perplexity=self.config.TSNE_PERPLEXITY,
            n_iter=self.config.TSNE_N_ITER,
            random_state=42
        )
        
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Plot
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=labels,
            cmap='coolwarm',
            alpha=0.6,
            s=50
        )
        plt.colorbar(scatter, label='Class')
        plt.title('t-SNE Visualization of MSEGA Embeddings')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE visualization saved to {save_path}")
        plt.close()
    
    def evaluate(self, split='test'):
        """Run full evaluation"""
        # Create dataloader
        if split == 'test':
            data_dir = self.config.TEST_DIR
        elif split == 'valid':
            data_dir = self.config.VALID_DIR
        else:
            raise ValueError(f"Invalid split: {split}")

        dataset = TripletBrainTumorDataset(
            data_dir=data_dir,
            transform=get_val_transform(self.config.IMG_SIZE),
            with_masks=True,
            img_size=self.config.IMG_SIZE
        )

        dataloader = DataLoader(
            dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # Evaluate using E2E classifier
        metrics, cm, embeddings, labels, attention_maps = self.evaluate_e2e(dataloader)

        # Compute embedding quality
        emb_quality = self.compute_embedding_quality(embeddings, labels)
        
        # Print results
        print("\n" + "="*60)
        print(f"EVALUATION RESULTS ({split.upper()} SET)")
        print("="*60)
        print("\nClassification Metrics:")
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
        self.plot_confusion_matrix(cm, 'results/confusion_matrix.png')
        
        # Save results
        results = {
            'metrics': {k: float(v) for k, v in metrics.items()},
            'embedding_quality': {k: float(v) for k, v in emb_quality.items()},
            'confusion_matrix': cm.tolist()
        }
        
        import json
        with open('results/evaluation_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\nResults saved to 'results/' directory")
        
        return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate MSEGA model')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--split', type=str, default='test', choices=['test', 'valid'],
                       help='Dataset split to evaluate on')
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config()
    
    # Create evaluator
    evaluator = MSEGAEvaluator(config, args.checkpoint)
    
    # Run evaluation
    results = evaluator.evaluate(split=args.split)


if __name__ == '__main__':
    main()
