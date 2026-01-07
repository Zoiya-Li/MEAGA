"""
MSEGA: Multi-Scale Embedding with Guided Attention
Based on: Engineering Applications of Artificial Intelligence 162 (2025) 112319
Authors: Zeyan Li, Yifei Peng, Yizun Lin

Architecture (from paper Figure 2):
Input -> MSFEB -> Channel Attention -> DSCB -> Spatial Attention -> Feature Embedding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MSFEB(nn.Module):
    """
    Multi-scale Feature Extraction Block (Paper Section 3.1, Equation 1-2)

    Uses parallel convolutions with 1x1, 3x3, 5x5 kernels to capture multi-scale features.

    Equation (1): X_concat = Concat(Conv1x1(X), Conv3x3(X), Conv5x5(X))
    Equation (2): X_MSFEB = max(0, γ * (X_concat - μ_B) / sqrt(σ²_B + ε) + β)
    """

    def __init__(self, in_channels=3, out_channels=64):
        super(MSFEB, self).__init__()

        # Parallel convolutions with different kernel sizes (1x1, 3x3, 5x5)
        # Paper: "1×1 convolutional kernel focuses on pixel-level features"
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
        # Paper: "3×3 convolutional kernel is used to capture local features such as edges and textures"
        self.conv3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        # Paper: "5×5 convolutional kernel...is employed to capture broader structural patterns"
        self.conv5x5 = nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2)

        # Batch normalization (Equation 2)
        self.bn = nn.BatchNorm2d(out_channels * 3)

    def forward(self, x):
        # Apply parallel convolutions (Equation 1)
        feat1 = self.conv1x1(x)
        feat3 = self.conv3x3(x)
        feat5 = self.conv5x5(x)

        # Concatenate features
        x_concat = torch.cat([feat1, feat3, feat5], dim=1)

        # Batch normalization and ReLU (Equation 2)
        x_out = self.bn(x_concat)
        x_out = F.relu(x_out)

        return x_out


class ChannelAttention(nn.Module):
    """
    Channel Attention Module (Paper Section 3.1, Figure 3, Equations 3-5)

    Adaptively weights features at different scales using global pooling and MLP.

    Equation (3): X^shared_c = W2 · max(0, W1 · X^global_c + b1) + b2
    Equation (4): X^global_c = (1/(H×W)) * Σ_i Σ_j (X^MSFEB_c)_ij
    Equation (5): X^catt = σ(X^shared_c) ⊙ X^MSFEB
    """

    def __init__(self, in_channels, hidden_dim=512):
        super(ChannelAttention, self).__init__()

        # Global pooling (Figure 3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP layers (Equation 3)
        # Paper: "capture channel correlations through two parallel MLP networks"
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_channels)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.size()

        # Average pooling path (Equation 4)
        avg_pool = self.avg_pool(x).view(B, C)
        avg_out = self.mlp(avg_pool)

        # Max pooling path
        max_pool = self.max_pool(x).view(B, C)
        max_out = self.mlp(max_pool)

        # Combine and apply sigmoid (Equation 5)
        attention = self.sigmoid(avg_out + max_out)
        attention = attention.view(B, C, 1, 1)

        # Apply attention weights (Equation 5: element-wise multiplication)
        return x * attention.expand_as(x)


class DSCB(nn.Module):
    """
    Depthwise Separable Convolution Block (Paper Section 3.1, Equations 6-7)

    Reduces computational burden while maintaining performance.

    Equation (6): X^depth_c = X^catt_c * K_c  (depthwise convolution)
    Equation (7): X^depth = DepthwiseConv(X^depth_1, X^depth_2, ..., X^depth_C)
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DSCB, self).__init__()

        # Depthwise convolution (Equation 6)
        # "applies a single convolutional filter per input channel"
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )

        # Pointwise convolution (1x1)
        # "combines the outputs of the depthwise convolution"
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module (Paper Section 3.1, Figure 4, Equations 8-9)

    Emphasizes significant spatial regions using channel-wise pooling and convolution.

    Figure 4 structure:
    Input -> [Max-Pool, Avg-Pool] (along channel) -> Concat -> Conv -> Sigmoid -> MLP -> Output

    Equation (8): X^Satt = σ(Conv(X^depth))
    Equation (9): X^feature = X^Satt ⊙ X^depth
    """

    def __init__(self, in_channels, hidden_dim=64):
        super(SpatialAttention, self).__init__()

        # Channel-wise pooling will produce 2 channels (max + avg)
        # Then conv reduces to 1 channel for attention map

        # Convolution after concat (Figure 4)
        # Using 7x7 kernel as common in spatial attention (CBAM style)
        self.conv = nn.Sequential(
            nn.Conv2d(2, hidden_dim, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Channel-wise pooling (Figure 4: Max-Pool and Avg-Pool along channel dimension)
        # x: [B, C, H, W] -> max/avg along C -> [B, 1, H, W]
        max_pool = torch.max(x, dim=1, keepdim=True)[0]  # [B, 1, H, W]
        avg_pool = torch.mean(x, dim=1, keepdim=True)     # [B, 1, H, W]

        # Concatenate (Figure 4)
        concat = torch.cat([max_pool, avg_pool], dim=1)  # [B, 2, H, W]

        # Convolution + Sigmoid (Equation 8)
        attention_map = self.conv(concat)  # [B, 1, H, W]
        attention_map = self.sigmoid(attention_map)

        # Apply spatial attention (Equation 9: element-wise multiplication)
        x_feature = x * attention_map

        return x_feature, attention_map


class MSEGA(nn.Module):
    """
    Multi-Scale Embedding with Guided Attention (Paper Section 3.3, Figure 2)

    Overall Architecture (Equations 14-17):
    Equation (14): X^MSFEB = MSFEB(X)
    Equation (15): X^catt = ChannelAttention(X^MSFEB)
    Equation (16): X^depth = DepthwiseSeparableConv(X^catt)
    Equation (17): X^feature = SpatialAttention(X^depth)
    """

    def __init__(self, img_channels=3, feature_dim=1024, channel_dim=512):
        super(MSEGA, self).__init__()

        # Multi-scale Feature Extraction Block (Equation 14)
        self.msfeb = MSFEB(in_channels=img_channels, out_channels=64)
        msfeb_out_channels = 64 * 3  # Concatenated output from 3 kernels = 192

        # Channel Attention (Equation 15)
        self.channel_attention = ChannelAttention(
            in_channels=msfeb_out_channels,
            hidden_dim=channel_dim
        )

        # Depthwise Separable Convolution Block (Equation 16)
        self.dscb = DSCB(
            in_channels=msfeb_out_channels,
            out_channels=msfeb_out_channels
        )

        # Spatial Attention (Equation 17)
        self.spatial_attention = SpatialAttention(
            in_channels=msfeb_out_channels,
            hidden_dim=64
        )

        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Encoder: Feature embedding layer
        self.encoder = nn.Sequential(
            nn.Linear(msfeb_out_channels, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)
        )

    def forward(self, x, return_attention=False):
        """
        Forward pass through MSEGA

        Args:
            x: Input image tensor [B, C, H, W]
            return_attention: If True, also return attention maps

        Returns:
            features: Embedding features [B, feature_dim]
            attention_map: Spatial attention map [B, 1, H, W] (if return_attention=True)
        """
        # Equation (14): Multi-scale feature extraction
        x_msfeb = self.msfeb(x)  # [B, 192, H, W]

        # Equation (15): Channel attention
        x_catt = self.channel_attention(x_msfeb)  # [B, 192, H, W]

        # Equation (16): Depthwise separable convolution
        x_depth = self.dscb(x_catt)  # [B, 192, H, W]

        # Equation (17): Spatial attention
        x_feature, attention_map = self.spatial_attention(x_depth)  # [B, 192, H, W], [B, 1, H, W]

        # Global pooling
        x_pooled = self.global_pool(x_feature)  # [B, 192, 1, 1]
        x_pooled = x_pooled.view(x_pooled.size(0), -1)  # [B, 192]

        # Encode to feature embedding
        features = self.encoder(x_pooled)  # [B, feature_dim]

        # Note: No L2 normalization here because paper uses Euclidean distance
        # with margin=20, which requires unnormalized features

        if return_attention:
            return features, attention_map
        else:
            return features


if __name__ == '__main__':
    # Test the model
    print("Testing MSEGA Model...")
    print("=" * 60)

    model = MSEGA(img_channels=3, feature_dim=1024, channel_dim=512)
    x = torch.randn(4, 3, 448, 448)

    features, attention = model(x, return_attention=True)

    print(f"Input shape: {x.shape}")
    print(f"Output features shape: {features.shape}")
    print(f"Attention map shape: {attention.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Verify feature statistics (unnormalized)
    print(f"\nFeature statistics:")
    print(f"  Mean: {features.mean().item():.4f}")
    print(f"  Std:  {features.std().item():.4f}")
    print(f"  Min:  {features.min().item():.4f}")
    print(f"  Max:  {features.max().item():.4f}")
    print(f"  L2 norm (should NOT be 1.0): {torch.norm(features, dim=1).mean().item():.4f}")

    print("=" * 60)
    print("Model test passed!")
