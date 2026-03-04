"""
DINOv2 Multi-Scale Feature Extractor

This module provides a wrapper around the DINOv2 vision transformer for extracting
multi-scale semantic features from images. It supports extracting features from
multiple layers (shallow, middle, deep) and provides both global (cls token) and
local (patch tokens) features.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Union
import sys
import os

# Add Depth-Anything-V2 to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../Depth-Anything-V2'))
from depth_anything_v2.dinov2 import DINOv2


class DINOv2MultiScaleExtractor(nn.Module):
    """
    DINOv2 Multi-Scale Semantic Feature Extractor
    
    Extracts multi-scale semantic features from images using a pretrained DINOv2 model.
    Supports extracting features from multiple layers and provides both global and local features.
    
    Args:
        model_name (str): DINOv2 model variant ('vits', 'vitb', 'vitl', 'vitg')
        pretrained_path (str, optional): Path to pretrained weights. If None, uses random initialization.
        freeze (bool): Whether to freeze model parameters
        extract_layers (List[int]): Which layers to extract features from (0-indexed from end)
                                    For example, [2, 5, 11] extracts from layers 10, 7, 1 for a 12-layer model
        device (str): Device to load model on
    """
    
    def __init__(
        self,
        model_name: str = 'vitb',
        pretrained_path: Optional[str] = None,
        freeze: bool = True,
        extract_layers: Optional[List[int]] = None,
        device: str = 'cuda'
    ):
        super().__init__()
        
        # Validate model name
        valid_models = ['vits', 'vitb', 'vitl', 'vitg']
        if model_name not in valid_models:
            raise ValueError(f"model_name must be one of {valid_models}, got {model_name}")
        
        self.model_name = model_name
        self.freeze = freeze
        self.device = device
        
        # Feature dimensions for each model variant
        self.feature_dims = {
            'vits': 384,
            'vitb': 768,
            'vitl': 1024,
            'vitg': 1536
        }
        
        # Number of layers for each model variant
        self.num_layers = {
            'vits': 12,
            'vitb': 12,
            'vitl': 24,
            'vitg': 40
        }
        
        # Default extract layers (shallow, middle, deep)
        if extract_layers is None:
            total_layers = self.num_layers[model_name]
            # Extract from ~25%, ~50%, ~100% depth
            extract_layers = [
                total_layers // 4,
                total_layers // 2,
                total_layers - 1
            ]
        
        self.extract_layers = extract_layers
        
        # Load DINOv2 model
        print(f"Loading DINOv2 model: {model_name}")
        self.dinov2 = DINOv2(model_name)
        
        # Load pretrained weights if provided
        if pretrained_path is not None and os.path.exists(pretrained_path):
            print(f"Loading pretrained weights from: {pretrained_path}")
            state_dict = torch.load(pretrained_path, map_location='cpu')
            self.dinov2.load_state_dict(state_dict, strict=False)
        
        self.dinov2 = self.dinov2.to(device)
        
        # Freeze parameters if requested
        if freeze:
            self._freeze_parameters()
        
        # Set to eval mode
        self.dinov2.eval()
        
        # Patch size (DINOv2 uses 14x14 patches)
        self.patch_size = 14
    
    def _freeze_parameters(self):
        """Freeze all model parameters"""
        for param in self.dinov2.parameters():
            param.requires_grad = False
        print(f"DINOv2 {self.model_name} parameters frozen")
    
    @property
    def feature_dim(self) -> int:
        """Return the feature dimension for the current model"""
        return self.feature_dims[self.model_name]
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale features from input images
        
        Args:
            x: Input images (B, 3, H, W), should be normalized to [0, 1] or [-1, 1]
        
        Returns:
            Dictionary containing:
                - 'global': Global features from cls token (B, D)
                - 'local': Local features from patch tokens (B, N, D) where N = (H/14) * (W/14)
                - 'multi_scale': List of features from different layers [(B, N, D), ...]
                - 'spatial_shape': Tuple (H_feat, W_feat) for reshaping
        """
        B, C, H, W = x.shape
        
        # Calculate spatial dimensions of features
        H_feat = H // self.patch_size
        W_feat = W // self.patch_size
        N = H_feat * W_feat
        
        # Extract features from multiple layers
        with torch.set_grad_enabled(not self.freeze):
            # Get intermediate layer features
            intermediate_features = self.dinov2.get_intermediate_layers(
                x,
                n=self.extract_layers,
                reshape=False,
                return_class_token=True,
                norm=True
            )
            
            # intermediate_features is a tuple of (patch_tokens, cls_token) pairs
            multi_scale_features = []
            cls_tokens = []
            
            for patch_tokens, cls_token in intermediate_features:
                # patch_tokens: (B, N, D)
                # cls_token: (B, D)
                multi_scale_features.append(patch_tokens)
                cls_tokens.append(cls_token)
            
            # Use the deepest layer for global and local features
            global_features = cls_tokens[-1]  # (B, D)
            local_features = multi_scale_features[-1]  # (B, N, D)
        
        return {
            'global': global_features,
            'local': local_features,
            'multi_scale': multi_scale_features,
            'spatial_shape': (H_feat, W_feat)
        }
    
    def extract_global_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract global semantic features (cls token) from the deepest layer
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            Global features (B, D)
        """
        features = self.forward(x)
        return features['global']
    
    def extract_local_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract local patch features from the deepest layer
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            Local features (B, N, D) where N = (H/14) * (W/14)
        """
        features = self.forward(x)
        return features['local']
    
    def reshape_to_2d(
        self,
        features: torch.Tensor,
        spatial_shape: Optional[tuple] = None
    ) -> torch.Tensor:
        """
        Reshape features from (B, N, D) to (B, D, H, W)
        
        Args:
            features: Features in shape (B, N, D)
            spatial_shape: Optional (H, W) tuple. If None, assumes square spatial dimensions
        
        Returns:
            Reshaped features (B, D, H, W)
        """
        B, N, D = features.shape
        
        if spatial_shape is None:
            # Assume square spatial dimensions
            H = W = int(math.sqrt(N))
            if H * W != N:
                raise ValueError(f"Cannot reshape {N} patches to square spatial dimensions")
        else:
            H, W = spatial_shape
            if H * W != N:
                raise ValueError(f"spatial_shape {spatial_shape} does not match number of patches {N}")
        
        # Reshape: (B, N, D) -> (B, D, N) -> (B, D, H, W)
        features_2d = features.transpose(1, 2).reshape(B, D, H, W)
        
        return features_2d
    
    def normalize_features(
        self,
        features: torch.Tensor,
        dim: int = -1,
        eps: float = 1e-8
    ) -> torch.Tensor:
        """
        L2 normalize features
        
        Args:
            features: Features to normalize
            dim: Dimension along which to normalize
            eps: Small value for numerical stability
        
        Returns:
            Normalized features
        """
        return F.normalize(features, p=2, dim=dim, eps=eps)


def test_dinov2_extractor():
    """Test function for DINOv2MultiScaleExtractor"""
    print("Testing DINOv2MultiScaleExtractor...")
    
    # Create extractor
    extractor = DINOv2MultiScaleExtractor(
        model_name='vitb',
        pretrained_path=None,  # Use random weights for testing
        freeze=True,
        extract_layers=[3, 6, 11],  # Shallow, middle, deep
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Create dummy input
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.randn(2, 3, 224, 224).to(device)
    
    # Test forward pass
    print("\n1. Testing forward pass...")
    features = extractor(x)
    print(f"   Global features shape: {features['global'].shape}")
    print(f"   Local features shape: {features['local'].shape}")
    print(f"   Number of multi-scale features: {len(features['multi_scale'])}")
    for i, feat in enumerate(features['multi_scale']):
        print(f"   Multi-scale feature {i} shape: {feat.shape}")
    print(f"   Spatial shape: {features['spatial_shape']}")
    
    # Test extract_global_features
    print("\n2. Testing extract_global_features...")
    global_feat = extractor.extract_global_features(x)
    print(f"   Global features shape: {global_feat.shape}")
    
    # Test extract_local_features
    print("\n3. Testing extract_local_features...")
    local_feat = extractor.extract_local_features(x)
    print(f"   Local features shape: {local_feat.shape}")
    
    # Test reshape_to_2d
    print("\n4. Testing reshape_to_2d...")
    features_2d = extractor.reshape_to_2d(local_feat, features['spatial_shape'])
    print(f"   Reshaped features shape: {features_2d.shape}")
    
    # Test normalize_features
    print("\n5. Testing normalize_features...")
    normalized = extractor.normalize_features(local_feat, dim=-1)
    print(f"   Normalized features shape: {normalized.shape}")
    print(f"   Feature norms (should be ~1.0): {normalized.norm(dim=-1).mean().item():.4f}")
    
    print("\n✓ All tests passed!")


if __name__ == '__main__':
    test_dinov2_extractor()
