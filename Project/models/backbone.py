"""
backbone.py
===========
비주얼 백본: ConvNeXt-Tiny.
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ConvNeXtTBackbone(nn.Module):
    """
    ConvNeXt-Tiny pretrained backbone.
    out_dim = 768

    Input  : (B, 3, H, W)
    Output : (B, 768)  — BN 정규화 포함

    attn_xy를 넘기면(keypoint 기반 spatial attention pooling, ablation:
    use_spatial_attn) global average pooling 대신 관절 위치 중심 Gaussian
    heatmap으로 spatial feature map을 weighted pooling한다. 전역 문맥 손실을
    막기 위해 global avg pooling과 attn_alpha 비율로 섞는다.
    """
    OUT_DIM = 768

    # self.features 하위 인덱스 구조 (torchvision convnext_tiny 고정 순서)
    # 0: stem, 1: stage1, 2: downsample, 3: stage2, 4: downsample,
    # 5: stage3, 6: downsample, 7: stage4
    NUM_FEATURE_BLOCKS = 8

    def __init__(self, pretrained=True, attn_sigma=0.15, attn_alpha=0.5, freeze=False):
        """
        freeze:
            False / None      → 전체 학습
            True               → features 전체 고정(기존 동작)
            int(N)             → features[0:N] (stem 쪽부터 N개 블록) 고정, 나머지는 학습
            list/tuple[int]    → 지정한 features 인덱스만 개별 고정 (예: [0, 1, 2] → stem+stage1+downsample)
        """
        super().__init__()
        if pretrained:
            print("✓ Loading pretrained ConvNeXt-T (ImageNet) backbone...")
            net = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        else:
            print("✓ Building ConvNeXt-T backbone (random init)...")
            net = tv_models.convnext_tiny(weights=None)
        self.features   = net.features
        self.gap        = nn.AdaptiveAvgPool2d((1, 1))
        self.norm       = nn.BatchNorm1d(self.OUT_DIM)
        self.attn_sigma = attn_sigma   # Gaussian heatmap 폭 (정규화 좌표계, [0,1] 기준)
        self.attn_alpha = attn_alpha   # attended pooling과 global avg pooling 혼합 비율

        if freeze is True:
            frozen_idx = set(range(self.NUM_FEATURE_BLOCKS))
        elif freeze is False or freeze is None:
            frozen_idx = set()
        elif isinstance(freeze, int):
            frozen_idx = set(range(freeze))
        else:
            frozen_idx = set(freeze)

        self.frozen_idx = frozen_idx   # eval 고정 + requires_grad=False 대상 features 인덱스
        for i, block in enumerate(self.features):
            if i in frozen_idx:
                for p in block.parameters():
                    p.requires_grad = False
                block.eval()
        if frozen_idx:
            print(f"✓ ConvNeXt-T backbone partially frozen (features[{sorted(frozen_idx)}] requires_grad=False)")

    def train(self, mode=True):
        super().train(mode)
        for i, block in enumerate(self.features):
            if i in self.frozen_idx:
                block.eval()   # model.train() 재귀 전파에도 고정 블록은 항상 eval 유지 (stochastic depth 고정)
        return self

    def _attn_pool(self, feat_map: torch.Tensor, attn_xy: torch.Tensor) -> torch.Tensor:
        """
        feat_map : (N, C, Hf, Wf)  — self.features(x) 출력 spatial map
        attn_xy  : (N, J, 2)       — 관절 (x, y), 정규화 좌표 ∈ [0, 1]
        Returns  : (N, C)
        """
        N, C, Hf, Wf = feat_map.shape
        device = feat_map.device

        ys = torch.linspace(0, 1, Hf, device=device).view(1, 1, Hf, 1)
        xs = torch.linspace(0, 1, Wf, device=device).view(1, 1, 1, Wf)
        kx = attn_xy[..., 0].view(N, -1, 1, 1)
        ky = attn_xy[..., 1].view(N, -1, 1, 1)

        heat = torch.exp(-((xs - kx) ** 2 + (ys - ky) ** 2) / (2 * self.attn_sigma ** 2))  # (N,J,Hf,Wf)
        heat = heat.sum(dim=1, keepdim=True)                                                # (N,1,Hf,Wf)
        heat = heat / (heat.sum(dim=(2, 3), keepdim=True) + 1e-6)                           # 공간축 정규화

        attended   = (feat_map * heat).sum(dim=(2, 3))   # (N, C)  keypoint-weighted pooling
        global_avg = feat_map.mean(dim=(2, 3))            # (N, C)  기존 global average pooling
        return self.attn_alpha * attended + (1.0 - self.attn_alpha) * global_avg

    def forward(self, x, attn_xy=None):
        """
        x       : (N, 3, H, W)
        attn_xy : (N, J, 2) 정규화 keypoint 좌표 ∈ [0,1], 또는 None(기존 global avg pooling)
        """
        feat_map = self.features(x)
        if attn_xy is None:
            pooled = self.gap(feat_map).view(feat_map.size(0), -1)
        else:
            pooled = self._attn_pool(feat_map, attn_xy)
        return self.norm(pooled)   # (B, 768)
