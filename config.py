"""
Configuration file for MSEGA model training
Based on: Multi-scale Embedding with Guided Attention for Medical Image Analysis
"""

class Config:
    # Data paths
    DATA_ROOT = './data/Binary'
    TRAIN_DIR = f'{DATA_ROOT}/train'
    VALID_DIR = f'{DATA_ROOT}/valid'
    TEST_DIR = f'{DATA_ROOT}/test'
    
    # Model hyperparameters (from paper Section 4.1)
    FEATURE_DIM = 1024  # Embedding dimension
    # Note: Paper says margin=20, but this assumes larger feature magnitudes.
    # With our architecture, d² ≈ 0.4, so margin should be ~1.0 for effective learning
    MARGIN = 1.0  # Triplet loss margin (adjusted for actual distance scale)
    CHANNEL_DIM = 512  # MLP hidden dimension in attention modules
    
    # Multi-scale convolution kernel sizes
    KERNEL_SIZES = [1, 3, 5]
    
    # Training parameters (from paper Section 4.1)
    BATCH_SIZE = 4  # Triplet batch size (paper: batch_size=4)
    ACCUMULATION_STEPS = 4  # Gradient accumulation to simulate batch_size=16
    EFFECTIVE_BATCH_SIZE = BATCH_SIZE * ACCUMULATION_STEPS  # = 16
    NUM_EPOCHS = 50  # Paper: 50 epochs
    LEARNING_RATE = 0.001  # Adjusted for Adam optimizer (paper's 0.01 may assume SGD)
    MIN_LR = 1e-7  # Minimum learning rate for scheduler
    LR_PATIENCE = 5  # Epochs to wait before reducing LR
    LR_FACTOR = 0.5  # Factor to reduce LR
    WARMUP_EPOCHS = 5  # Warmup epochs
    GRAD_CLIP = 1.0  # Gradient clipping threshold
    
    # Image parameters
    IMG_SIZE = 448  # Reduced from 640 to save memory (640^2 / 448^2 = 2x memory)
    IMG_CHANNELS = 3
    
    # Loss weights (from paper Eq. 13: L_IELL = L_emb + L_int + L_reg)
    LAMBDA_EMB = 1.0  # Embedding loss weight (paper uses equal weighting)
    # LAMBDA_REG is normalization factor λ in Eq. 12: L_reg = (1/λ) × Σ||vec(X)||_1
    # For 448x448 image, attention L1 norm ≈ 448*448*0.5*3 = 300672
    # To make L_reg ≈ 1, set λ ≈ 300000
    LAMBDA_REG = 300000.0  # Normalization factor for L_reg
    SMOOTHING_FACTOR = 1e-6  # For numerical stability (paper: s)
    
    # Semi-hard negative mining (start when embeddings are reasonably stable)
    MINING_START_EPOCH = 10  # Start mining after warmup (training is now stable)
    MINING_UPDATE_FREQ = 3  # Update embeddings cache every N epochs
    
    # Memory optimization
    USE_MIXED_PRECISION = True  # Use AMP for memory saving
    
    # Device
    DEVICE = 'cuda'
    
    # Classifier parameters (Random Forest optimized for better performance)
    RF_N_ESTIMATORS = 200  # More trees for better ensemble
    RF_MAX_DEPTH = 30  # Deeper trees for complex patterns
    RF_MIN_SAMPLES_SPLIT = 2  # Allow more splits
    RF_MIN_SAMPLES_LEAF = 1  # Allow smaller leaves
    
    # Evaluation metrics
    METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    # Checkpoints
    CHECKPOINT_DIR = './checkpoints'
    BEST_MODEL_PATH = f'{CHECKPOINT_DIR}/best_model.pth'
    
    # Visualization
    TSNE_PERPLEXITY = 30
    TSNE_N_ITER = 1000
