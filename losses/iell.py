"""
Interpretable Embedding Learning Loss (IELL)
Based on: Multi-scale Embedding with Guided Attention for Medical Image Analysis
Engineering Applications of Artificial Intelligence 162 (2025) 112319

IELL = L_emb + L_int + L_reg

Components (from paper):
1. L_emb: Embedding Learning Loss - Equation (10)
2. L_int: Interpretable Focus Loss - Equation (11)
3. L_reg: Attention Regulation Loss - Equation (12)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InterpretableEmbeddingLearningLoss(nn.Module):
    """
    Interpretable Embedding Learning Loss (IELL)

    Implements the loss function from paper Equation (13):
    L_IELL = L_emb + L_int + L_reg
    """

    def __init__(self, margin=20.0, lambda_emb=1.0, lambda_reg=1.0, smoothing_factor=1e-6):
        """
        Initialize IELL Loss

        Args:
            margin: Margin for triplet loss (paper: 20)
            lambda_emb: Weight for embedding loss (paper: 1.0, equal weighting)
            lambda_reg: Normalization factor λ for attention regulation (paper Eq. 12)
            smoothing_factor: Small constant s for numerical stability (paper Eq. 11)
        """
        super(InterpretableEmbeddingLearningLoss, self).__init__()
        self.margin = margin
        self.lambda_emb = lambda_emb
        self.lambda_reg = lambda_reg
        self.smoothing_factor = smoothing_factor

    def embedding_loss(self, anchor, positive, negative):
        """
        Embedding Learning Loss - Paper Equation (10)

        L_emb = d²(X_anc, X_pos) - d²(X_anc, X_neg) + margin

        where d(a, b) is Euclidean distance.

        Note: We use standard triplet margin loss formulation:
        L = max(0, d²(anc, pos) - d²(anc, neg) + margin)

        Args:
            anchor: Anchor embeddings [B, D]
            positive: Positive embeddings [B, D]
            negative: Negative embeddings [B, D]

        Returns:
            loss: Triplet loss value (scalar)
        """
        # Compute squared Euclidean distances
        # d²(a, b) = ||a - b||² = Σ(a_i - b_i)²
        d_pos_sq = torch.sum((anchor - positive) ** 2, dim=1)  # [B]
        d_neg_sq = torch.sum((anchor - negative) ** 2, dim=1)  # [B]

        # Triplet loss with margin (Equation 10)
        # L_emb = max(0, d²(anc, pos) - d²(anc, neg) + margin)
        losses = F.relu(d_pos_sq - d_neg_sq + self.margin)

        return torch.mean(losses)

    def interpretable_focus_loss(self, attention_maps, masks):
        """
        Interpretable Focus Loss - Paper Equation (11)

        L_int = Σ_{i∈{anc, pos, neg}} (1 - (2 × vec(X^feature_i)^T · vec(m_i)) / (||vec(X^feature_i + m_i)||_1 + s))

        This measures the overlap between attention maps and ground truth masks.
        Higher overlap = lower loss.

        Args:
            attention_maps: List of 3 attention maps [B, 1, H, W] for anchor, positive, negative
            masks: List of 3 ground truth masks [B, 1, H, W] for anchor, positive, negative

        Returns:
            loss: Focus loss value (scalar)
        """
        total_loss = 0.0

        for attention_map, mask in zip(attention_maps, masks):
            # Flatten tensors: [B, 1, H, W] -> [B, H*W]
            B = attention_map.size(0)
            att_flat = attention_map.view(B, -1)  # vec(X^feature)
            mask_flat = mask.view(B, -1)          # vec(m)

            # Equation (11):
            # L_int = 1 - (2 × vec(X^feature)^T · vec(m)) / (||vec(X^feature + m)||_1 + s)

            # Numerator: 2 × vec(X^feature)^T · vec(m) = 2 × dot product
            numerator = 2.0 * torch.sum(att_flat * mask_flat, dim=1)  # [B]

            # Denominator: ||vec(X^feature + m)||_1 + s = L1 norm of sum + smoothing
            denominator = torch.sum(torch.abs(att_flat + mask_flat), dim=1) + self.smoothing_factor  # [B]

            # Loss for this sample in triplet
            sample_loss = 1.0 - numerator / denominator  # [B]

            total_loss += torch.mean(sample_loss)

        # Average over triplet (3 samples: anchor, positive, negative)
        return total_loss / 3.0

    def attention_regulation_loss(self, attention_maps):
        """
        Attention Regulation Loss - Paper Equation (12)

        L_reg = (1/λ) × Σ_{i∈{anc, pos, neg}} ||vec(X^feature_i)||_1

        This prevents excessive attention by penalizing total attention magnitude.

        Args:
            attention_maps: List of 3 attention maps [B, 1, H, W] for anchor, positive, negative

        Returns:
            loss: Regulation loss value (scalar)
        """
        total_norm = 0.0

        for attention_map in attention_maps:
            # Flatten: [B, 1, H, W] -> [B, H*W]
            B = attention_map.size(0)
            att_flat = attention_map.view(B, -1)

            # L1 norm: ||vec(X^feature)||_1
            l1_norm = torch.sum(torch.abs(att_flat), dim=1)  # [B]
            total_norm += torch.mean(l1_norm)

        # Equation (12): L_reg = (1/λ) × Σ ||vec(X^feature_i)||_1
        # Note: divide by lambda (normalization factor), not multiply
        return total_norm / self.lambda_reg

    def forward(self, embeddings, attention_maps, masks=None):
        """
        Compute total IELL loss - Paper Equation (13)

        L_IELL = L_emb + L_int + L_reg

        Args:
            embeddings: Dictionary with keys 'anchor', 'positive', 'negative'
                       Each is [B, D] tensor
            attention_maps: Dictionary with keys 'anchor', 'positive', 'negative'
                          Each is [B, 1, H, W] tensor
            masks: Dictionary with keys 'anchor', 'positive', 'negative' (optional)
                  Each is [B, 1, H, W] tensor. If None, only L_emb + L_reg computed

        Returns:
            loss_dict: Dictionary containing individual and total losses
        """
        # 1. Embedding Learning Loss (Equation 10)
        l_emb = self.embedding_loss(
            embeddings['anchor'],
            embeddings['positive'],
            embeddings['negative']
        )
        # Apply weight
        l_emb_weighted = l_emb * self.lambda_emb

        # 2. Attention Regulation Loss (Equation 12)
        l_reg = self.attention_regulation_loss([
            attention_maps['anchor'],
            attention_maps['positive'],
            attention_maps['negative']
        ])

        # 3. Interpretable Focus Loss (Equation 11) - only if masks provided
        if masks is not None:
            l_int = self.interpretable_focus_loss(
                [attention_maps['anchor'], attention_maps['positive'], attention_maps['negative']],
                [masks['anchor'], masks['positive'], masks['negative']]
            )
        else:
            l_int = torch.tensor(0.0, device=l_emb.device)

        # Total loss (Equation 13): L_IELL = L_emb + L_int + L_reg
        total_loss = l_emb_weighted + l_int + l_reg

        return {
            'total': total_loss,
            'l_emb': l_emb_weighted,
            'l_emb_raw': l_emb,  # Unweighted for logging
            'l_int': l_int,
            'l_reg': l_reg
        }


if __name__ == '__main__':
    # Test the loss function
    print("Testing IELL Loss Function...")
    print("=" * 60)

    batch_size = 4
    feature_dim = 1024
    img_size = 448

    # Create dummy data
    embeddings = {
        'anchor': F.normalize(torch.randn(batch_size, feature_dim), p=2, dim=1),
        'positive': F.normalize(torch.randn(batch_size, feature_dim), p=2, dim=1),
        'negative': F.normalize(torch.randn(batch_size, feature_dim), p=2, dim=1)
    }

    attention_maps = {
        'anchor': torch.sigmoid(torch.randn(batch_size, 1, img_size, img_size)),
        'positive': torch.sigmoid(torch.randn(batch_size, 1, img_size, img_size)),
        'negative': torch.sigmoid(torch.randn(batch_size, 1, img_size, img_size))
    }

    masks = {
        'anchor': torch.randint(0, 2, (batch_size, 1, img_size, img_size)).float(),
        'positive': torch.randint(0, 2, (batch_size, 1, img_size, img_size)).float(),
        'negative': torch.randint(0, 2, (batch_size, 1, img_size, img_size)).float()
    }

    # Compute loss with paper parameters
    criterion = InterpretableEmbeddingLearningLoss(
        margin=20.0,      # Paper: margin = 20
        lambda_emb=1.0,   # Paper: equal weighting
        lambda_reg=1.0    # Paper: normalization factor
    )
    loss_dict = criterion(embeddings, attention_maps, masks)

    print("Loss components (Paper Equations 10, 11, 12, 13):")
    print(f"  L_emb (Eq. 10, weighted): {loss_dict['l_emb'].item():.4f}")
    print(f"  L_emb (Eq. 10, raw):      {loss_dict['l_emb_raw'].item():.4f}")
    print(f"  L_int (Eq. 11):           {loss_dict['l_int'].item():.4f}")
    print(f"  L_reg (Eq. 12):           {loss_dict['l_reg'].item():.4f}")
    print(f"  L_IELL (Eq. 13, total):   {loss_dict['total'].item():.4f}")
    print("=" * 60)

    # Test gradient flow
    total_loss = loss_dict['total']
    total_loss.backward()
    print("Gradient flow: OK")
