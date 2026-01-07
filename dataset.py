"""
Dataset loader for MSEGA model
Handles COCO format brain tumor MRI data with triplet sampling
"""

import os
import json
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class TripletBrainTumorDataset(Dataset):
    """
    Brain Tumor Dataset with Triplet Sampling
    
    Returns triplets of (anchor, positive, negative) images with masks
    Supports semi-hard negative mining for better training
    """
    
    def __init__(self, data_dir, transform=None, with_masks=True, embeddings_cache=None, img_size=448):
        """
        Args:
            data_dir: Directory containing images and _annotations.coco.json
            transform: Image transformations
            with_masks: Whether to load tumor masks
            img_size: Target image size for resizing
        """
        self.data_dir = data_dir
        self.transform = transform
        self.with_masks = with_masks
        self.embeddings_cache = embeddings_cache  # For semi-hard negative mining
        self.img_size = img_size
        
        # Load COCO annotations
        annotation_file = os.path.join(data_dir, '_annotations.coco.json')
        with open(annotation_file, 'r') as f:
            self.coco_data = json.load(f)
        
        # Parse annotations
        self.images = self.coco_data['images']
        self.annotations = self.coco_data['annotations']
        self.categories = self.coco_data['categories']
        
        # Build image_id to category mapping
        self.image_to_category = {}
        self.image_to_annotations = {}
        
        for ann in self.annotations:
            image_id = ann['image_id']
            category_id = ann['category_id']
            
            if image_id not in self.image_to_annotations:
                self.image_to_annotations[image_id] = []
            self.image_to_annotations[image_id].append(ann)
            
            # Map to tumor/no-tumor (binary classification)
            # category_id: 0=Tumor, 1=class0(no tumor), 2=class1(tumor)
            if category_id == 1:  # No tumor
                self.image_to_category[image_id] = 0
            else:  # Tumor present
                self.image_to_category[image_id] = 1
        
        # Group images by category for efficient triplet sampling
        self.category_to_images = {0: [], 1: []}
        for img in self.images:
            img_id = img['id']
            if img_id in self.image_to_category:
                category = self.image_to_category[img_id]
                self.category_to_images[category].append(img)
        
        # Create image index
        self.image_list = [img for img in self.images if img['id'] in self.image_to_category]
        
        print(f"Loaded {len(self.image_list)} images from {data_dir}")
        print(f"  Class 0 (No Tumor): {len(self.category_to_images[0])} images")
        print(f"  Class 1 (Tumor): {len(self.category_to_images[1])} images")
    
    def __len__(self):
        return len(self.image_list)
    
    def load_image(self, img_info):
        """Load image from file"""
        img_path = os.path.join(self.data_dir, img_info['file_name'])
        image = Image.open(img_path).convert('RGB')
        return image
    
    def create_mask(self, img_info):
        """Create binary mask from COCO segmentation annotations"""
        img_id = img_info['id']
        height = img_info['height']
        width = img_info['width']
        
        # Create empty mask
        mask = np.zeros((height, width), dtype=np.float32)
        
        # Fill mask with tumor regions
        if img_id in self.image_to_annotations:
            for ann in self.image_to_annotations[img_id]:
                if ann['category_id'] == 2:  # Tumor class
                    # Use bbox as mask region (simplified)
                    bbox = ann['bbox']  # [x, y, width, height]
                    x, y, w, h = [int(v) for v in bbox]
                    mask[y:y+h, x:x+w] = 1.0
        
        return mask
    
    def __getitem__(self, idx):
        """
        Returns a triplet: (anchor, positive, negative)
        Each with image and mask
        Uses semi-hard negative mining if embeddings_cache available
        """
        # Get anchor image
        anchor_img_info = self.image_list[idx]
        anchor_category = self.image_to_category[anchor_img_info['id']]
        
        # Get positive (same category as anchor)
        positive_candidates = self.category_to_images[anchor_category]
        positive_img_info = random.choice([img for img in positive_candidates 
                                          if img['id'] != anchor_img_info['id']])
        
        # Get negative (different category from anchor)
        negative_category = 1 - anchor_category
        
        # Semi-hard negative mining: select harder negatives based on embeddings
        if self.embeddings_cache is not None and anchor_img_info['id'] in self.embeddings_cache:
            negative_img_info = self._select_semi_hard_negative(
                anchor_img_info, negative_category
            )
        else:
            # Fallback to random sampling
            negative_img_info = random.choice(self.category_to_images[negative_category])
        
        # Load images
        anchor_img = self.load_image(anchor_img_info)
        positive_img = self.load_image(positive_img_info)
        negative_img = self.load_image(negative_img_info)
        
        # Load masks
        if self.with_masks:
            anchor_mask = self.create_mask(anchor_img_info)
            positive_mask = self.create_mask(positive_img_info)
            negative_mask = self.create_mask(negative_img_info)
        
        # Apply transformations
        if self.transform:
            anchor_img = self.transform(anchor_img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)
            
            if self.with_masks:
                # Transform masks: resize to match image size, then convert to tensor
                mask_transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize((self.img_size, self.img_size), interpolation=transforms.InterpolationMode.NEAREST),
                    transforms.ToTensor()
                ])
                anchor_mask = mask_transform(anchor_mask)
                positive_mask = mask_transform(positive_mask)
                negative_mask = mask_transform(negative_mask)
        
        triplet = {
            'anchor': {
                'image': anchor_img,
                'mask': anchor_mask if self.with_masks else None,
                'label': anchor_category
            },
            'positive': {
                'image': positive_img,
                'mask': positive_mask if self.with_masks else None,
                'label': anchor_category
            },
            'negative': {
                'image': negative_img,
                'mask': negative_mask if self.with_masks else None,
                'label': negative_category
            }
        }
        
        return triplet
    
    def _select_semi_hard_negative(self, anchor_img_info, negative_category):
        """
        Select semi-hard negative: negative samples that are closer to anchor
        than positive but still have distance > margin
        """
        anchor_emb = self.embeddings_cache[anchor_img_info['id']]
        
        negative_candidates = self.category_to_images[negative_category]
        
        # Compute distances for all negative candidates
        distances = []
        for neg_img in negative_candidates:
            if neg_img['id'] in self.embeddings_cache:
                neg_emb = self.embeddings_cache[neg_img['id']]
                # Cosine similarity (higher = closer)
                sim = np.dot(anchor_emb, neg_emb)
                distances.append((sim, neg_img))
        
        if not distances:
            # Fallback to random
            return random.choice(negative_candidates)
        
        # Sort by similarity (descending) - most similar negatives first
        distances.sort(reverse=True, key=lambda x: x[0])
        
        # Select from top 30% most similar negatives (semi-hard)
        top_k = max(1, int(len(distances) * 0.3))
        selected = random.choice(distances[:top_k])[1]
        
        return selected
    
    def update_embeddings_cache(self, embeddings_dict):
        """Update embeddings cache for semi-hard negative mining"""
        self.embeddings_cache = embeddings_dict


def get_train_transform(img_size=640):
    """Enhanced training data augmentation for medical images"""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),  # Add rotation
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),  # Add affine
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),  # Stronger
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])


def get_val_transform(img_size=640):
    """Validation/test data transformation"""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])


if __name__ == '__main__':
    # Test dataset
    from config import Config
    
    dataset = TripletBrainTumorDataset(
        data_dir=Config.TRAIN_DIR,
        transform=get_train_transform(Config.IMG_SIZE),
        with_masks=True
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test loading one triplet
    triplet = dataset[0]
    print("\nTriplet structure:")
    print(f"  Anchor image shape: {triplet['anchor']['image'].shape}")
    print(f"  Anchor mask shape: {triplet['anchor']['mask'].shape}")
    print(f"  Anchor label: {triplet['anchor']['label']}")
    print(f"  Positive label: {triplet['positive']['label']}")
    print(f"  Negative label: {triplet['negative']['label']}")
