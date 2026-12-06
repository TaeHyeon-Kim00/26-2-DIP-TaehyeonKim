"""
model.py
========
GolfSwingModel — 단일 고정 아키텍처 (configs/double_lstm_kine_convnet.yaml 기준).

데이터 흐름:
  (B, T, 3, H, W)
      │
      ├─ [ConvNeXt-T]                     → (B, T, 768)
      │
      ├─ [YOLOPose] → 8관절(24d, "kine")
      │   ├─ 관절 좌표 → [Pose BiLSTM]     → (B, T, pose_lstm_hidden*2)
      │   └─ RW Y pos+vel(2d) → [MLP]      → (B, T, rw_proj_dim)
      │
      ├─ concat → Main BiLSTM 입력
      ├─ [Main BiLSTM]
      └─ [Head] → (B, T, num_classes)

Config 키:
  use_pretrained     : bool  (default: True)
  yolo_weights       : str   (default: "yolo11x-pose.pt")
  use_selector       : bool  (default: True)   GolferSelector: Priority Cascade(conf/vis>=0.4 + center
                                                proximity + bbox size) vs conf-only(False)
  use_tracking       : bool  (default: True)   GolferTracker: frame-to-frame proximity tracking on/off
                                                (독립적으로 use_selector와 조합 가능 — ablation용)

  use_keypoints      : bool  (default: True)   ablation 마스터 스위치: False면 keypoint 관련 모든 것을
                                                끄고 ConvNeXt만 사용 (use_pose_branch/use_rw_branch 무시)
  use_pose_branch    : bool  (default: True)   ablation: Pose BiLSTM(joint_feat) 사용 여부
  use_rw_branch      : bool  (default: True)   ablation: RW pos+vel MLP(rw_feat) 사용 여부
  (use_keypoints=False 이거나 위 둘 다 False면 YOLOPose 자체를 실행하지 않음)

  pose_lstm_hidden   : int   (default: 128)
  pose_lstm_layers   : int   (default: 2)
  pose_lstm_dropout  : bool  (default: False)
  pose_lstm_dropout_p: float (default: 0.2)

  rw_proj_dim        : int   (default: 16)     MLP 출력 차원
  kine_boxcar_k      : int   (default: 7)      Boxcar smoothing 윈도우
  kine_feature_mode  : str   (default: "rw_only")  "rw_only"(기존, RW pos+vel 2d) /
                                                "engineered"(확장, kine_features_v2 16d:
                                                양손목 pos/vel, 어깨/힙 회전각+각속도,
                                                X-factor, 팔꿈치각, 그립거리)

  use_spatial_attn   : bool  (default: False)  ablation: keypoint 기반 spatial attention pooling.
                                                True면 ConvNeXt의 global average pooling을
                                                관절 위치 중심 Gaussian heatmap weighted pooling으로
                                                교체(backbone.py _attn_pool). pose가 backbone보다
                                                먼저 실행되도록 forward 순서가 바뀐다.
  spatial_attn_sigma : float (default: 0.15)   heatmap Gaussian 폭 (정규화 좌표계 기준)
  spatial_attn_alpha : float (default: 0.5)    attended pooling : global avg pooling 혼합 비율

  use_temporal       : bool  (default: True)   ablation: Main BiLSTM 사용 여부.
                                                False면 concat feature를 Identity pass-through로
                                                final_layer에 직결 (lstm_* 값들은 무시됨)

  lstm_hidden        : int   (default: 512)
  lstm_layers        : int   (default: 2)
  lstm_dropout       : bool  (default: True)
  lstm_dropout_p     : float (default: 0.2)

  num_classes        : int   (default: 8)
  dropout            : bool  (default: True)
"""

import math
import torch
import torch.nn as nn

from .backbone import ConvNeXtTBackbone
from .yolo_pose import YOLOPose
from .bilstm import BiLSTM, IdentitySeqModel
from .gaussian_loss import GaussianFocalLoss
from .kinematics import (
    KINE_JOINT_INDICES, KINE_JOINT_DIM, rw_rel_pos, rw_boxcar_vel,
    kine_features_v2, KINE_FEATURES_V2_DIM,
)

# model.py가 models/ 패키지의 진입점 역할을 하도록 모든 부품을 재노출한다.
__all__ = [
    "GolfSwingModel", "build_model_from_config",
    "ConvNeXtTBackbone", "YOLOPose", "BiLSTM", "IdentitySeqModel", "GaussianFocalLoss",
]


# ============================================================================
# GolfSwingModel
# ============================================================================

class GolfSwingModel(nn.Module):
    """
    ConvNeXt-T + YOLO(kine 8관절) → Pose BiLSTM + RW pos+vel → MLP + Main BiLSTM.

    Args:
        backbone       : ConvNeXtTBackbone
        main_seq_model : Main BiLSTM
        pose           : YOLOPose 또는 None (use_pose_branch, use_rw_branch 모두 False면 None)
        pose_seq_model : Pose BiLSTM (관절 → 시퀀스 임베딩) 또는 None (ablation: use_pose_branch=False)
        rw_proj        : RW pos+vel(2d) → MLP 또는 None (ablation: use_rw_branch=False)
        kine_boxcar_k  : Boxcar smoothing 윈도우
    """

    def __init__(self, backbone, main_seq_model, pose, pose_seq_model, rw_proj,
                 num_classes=8, dropout=True, kine_boxcar_k=7, kine_feature_mode="rw_only",
                 use_spatial_attn=False):
        super().__init__()
        assert kine_feature_mode in ("rw_only", "engineered")
        assert not use_spatial_attn or pose is not None, \
            "use_spatial_attn=True이려면 pose(YOLOPose)가 필요합니다."
        self.backbone          = backbone
        self.main_seq_model    = main_seq_model
        self.pose              = pose
        self.pose_seq_model    = pose_seq_model
        self.rw_proj           = rw_proj
        self.kine_boxcar_k     = kine_boxcar_k
        self.kine_feature_mode = kine_feature_mode
        self.use_spatial_attn  = use_spatial_attn

        self.dropout     = nn.Dropout(p=0.5) if dropout else nn.Identity()
        self.final_layer = nn.Linear(main_seq_model.out_dim, num_classes)

        pos_ratio = 1.0 / 64.0
        bias_init = math.log(pos_ratio / (1.0 - pos_ratio))
        with torch.no_grad():
            nn.init.constant_(self.final_layer.bias, bias_init)

        self._print_summary(num_classes, bias_init)

    def _print_summary(self, num_classes, bias_init):
        cnn_dim = self.backbone.OUT_DIM
        pdim    = self.pose_seq_model.out_dim if self.pose_seq_model is not None else 0
        rdim    = self.rw_proj[0].out_features if self.rw_proj is not None else 0
        seq_in  = cnn_dim + pdim + rdim

        print(f"\n{'='*58}")
        attn_note = " + spatial_attn_pool" if self.use_spatial_attn else ""
        print(f"  Backbone   : {self.backbone.__class__.__name__:<22} out={cnn_dim}{attn_note}")
        if self.pose_seq_model is not None:
            print(f"  Joints     : {len(KINE_JOINT_INDICES)}관절({KINE_JOINT_DIM}d) → Pose BiLSTM → {pdim}d")
        else:
            print(f"  Joints     : disabled (ablation: use_pose_branch=False)")
        if self.rw_proj is not None:
            kine_in = KINE_FEATURES_V2_DIM if self.kine_feature_mode == "engineered" else 2
            print(f"  Kine proj  : {self.kine_feature_mode}({kine_in}d) → MLP → {rdim}d"
                  f"  (Boxcar k={self.kine_boxcar_k})")
        else:
            print(f"  RW proj    : disabled (ablation: use_rw_branch=False)")
        print(f"  LSTM input : {seq_in}")
        print(f"  Main LSTM  : {self.main_seq_model.__class__.__name__:<22}"
              f" out={self.main_seq_model.out_dim}")
        print(f"  Classes    : {num_classes}")
        print(f"{'='*58}")
        print(f"✓ final_layer bias = {bias_init:.3f}  (pos_ratio=1/64)\n")

    def forward(self, x):
        """x : (B, T, 3, H, W) → logits (B, T, num_classes)"""
        B, T, C, H, W = x.shape

        kine_kpts = None
        if self.pose is not None:
            kpts      = self.pose(x)                                  # (B, T, 51)
            kpts_3    = kpts.view(B, T, 17, 3)
            kine_kpts = kpts_3[:, :, KINE_JOINT_INDICES, :].reshape(B, T, KINE_JOINT_DIM)

        if self.use_spatial_attn:
            attn_xy  = kine_kpts.view(B, T, len(KINE_JOINT_INDICES), 3)[..., :2]   # (B,T,J,2)
            cnn_feat = self.backbone(
                x.view(B * T, C, H, W),
                attn_xy.reshape(B * T, len(KINE_JOINT_INDICES), 2),
            ).view(B, T, -1)
        else:
            cnn_feat = self.backbone(x.view(B * T, C, H, W)).view(B, T, -1)

        feats = [cnn_feat]

        if kine_kpts is not None:
            if self.pose_seq_model is not None:
                joint_feat = self.pose_seq_model(kine_kpts)            # (B, T, pose_lstm_hidden*2)
                feats.append(joint_feat)

            if self.rw_proj is not None:
                if self.kine_feature_mode == "engineered":
                    kine_feat = kine_features_v2(kine_kpts, self.kine_boxcar_k)  # (B, T, 16)
                else:
                    rw_pos    = rw_rel_pos(kine_kpts)                          # (B, T, 1)
                    rw_vel    = rw_boxcar_vel(kine_kpts, self.kine_boxcar_k)   # (B, T, 1)
                    kine_feat = torch.cat([rw_pos, rw_vel], dim=2)              # (B, T, 2)
                rw_feat = self.rw_proj(kine_feat)                               # (B, T, rw_proj_dim)
                feats.append(rw_feat)

        feat    = torch.cat(feats, dim=2)
        seq_out = self.main_seq_model(feat)

        return self.final_layer(self.dropout(seq_out))


# ============================================================================
# build_model_from_config
# ============================================================================

def build_model_from_config(cfg: dict):
    """config dict로 GolfSwingModel을 생성한다."""
    num_classes = cfg.get("num_classes", 8)

    # ── Ablation 스위치 ────────────────────────────────────────────
    use_keypoints    = cfg.get("use_keypoints",   True)   # 마스터 스위치: False면 ConvNeXt만 사용
    use_pose_branch  = cfg.get("use_pose_branch", True) and use_keypoints   # Pose BiLSTM(joint_feat)
    use_rw_branch    = cfg.get("use_rw_branch",   True) and use_keypoints   # RW pos+vel MLP(rw_feat)
    use_spatial_attn = cfg.get("use_spatial_attn", False) and use_keypoints  # keypoint 기반 spatial attention pooling
    use_pose         = use_pose_branch or use_rw_branch or use_spatial_attn  # 셋 다 False면 YOLOPose 자체 생략

    # ── Backbone (ConvNeXt-T 고정) ─────────────────────────────────
    pretrained = cfg.get("use_pretrained", True)
    backbone   = ConvNeXtTBackbone(
        pretrained = pretrained,
        attn_sigma = cfg.get("spatial_attn_sigma", 0.15),
        attn_alpha = cfg.get("spatial_attn_alpha", 0.5),
        freeze     = cfg.get("freeze_backbone", False),
    )

    kine_feature_mode = cfg.get("kine_feature_mode", "rw_only")   # "rw_only" / "engineered"
    assert kine_feature_mode in ("rw_only", "engineered"), \
        "kine_feature_mode는 'rw_only' 또는 'engineered'여야 합니다."

    pose           = None
    pose_seq_model = None
    rw_proj        = None
    pdim, rdim     = 0, 0

    if use_pose:
        # ── YOLO 관절 (kine 8관절 고정) ─────────────────────────────
        from ultralytics import YOLO
        weights      = cfg.get("yolo_weights", "yolo11x-pose.pt")
        use_selector = cfg.get("use_selector", True)   # GolferSelector: cascade(conf/vis+center+bbox) vs conf-only
        use_tracking = cfg.get("use_tracking", True)   # GolferTracker: proximity tracking on/off
        print(f"✓ Loading YOLO Pose: {weights}")
        if str(weights).endswith(".yaml"):
            # 배포판: 가중치 없이 구조만 생성 (사람 1클래스, 관절 17개). 가중치는 GSPNet 체크포인트의 pose.* 로 채움
            from ultralytics.nn.tasks import PoseModel
            yolo_module = PoseModel(weights, nc=1, verbose=False)
        else:
            yolo_module = YOLO(weights).model
        pose = YOLOPose(yolo_module, use_selector=use_selector, use_tracking=use_tracking)

        if use_pose_branch:
            pose_seq_model = BiLSTM(
                input_dim  = KINE_JOINT_DIM,
                hidden_dim = cfg.get("pose_lstm_hidden",    128),
                num_layers = cfg.get("pose_lstm_layers",      2),
                dropout    = cfg.get("pose_lstm_dropout",   False),
                dropout_p  = cfg.get("pose_lstm_dropout_p",  0.2),
            )
            pdim = pose_seq_model.out_dim

        if use_rw_branch:
            # ── RW pos+vel(2d, 기존) 또는 확장 engineered feature(16d) → MLP ──
            kine_in_dim = KINE_FEATURES_V2_DIM if kine_feature_mode == "engineered" else 2

            rw_proj_dim = cfg.get("rw_proj_dim", 16)
            assert rw_proj_dim > 0, "rw_proj_dim은 1 이상이어야 합니다."
            rw_proj = nn.Sequential(
                nn.Linear(kine_in_dim, rw_proj_dim),
                nn.ReLU(),
            )
            rdim = rw_proj_dim
    else:
        print("✓ YOLO Pose: disabled (ablation: use_pose_branch=use_rw_branch=use_spatial_attn=False)")

    # ── Main BiLSTM ──────────────────────────────────────────────────
    seq_in_dim   = backbone.OUT_DIM + pdim + rdim
    use_temporal = cfg.get("use_temporal", True)   # ablation: Main BiLSTM on/off
    if use_temporal:
        main_seq_model = BiLSTM(
            input_dim  = seq_in_dim,
            hidden_dim = cfg.get("lstm_hidden",    512),
            num_layers = cfg.get("lstm_layers",      2),
            dropout    = cfg.get("lstm_dropout",   True),
            dropout_p  = cfg.get("lstm_dropout_p",  0.2),
        )
    else:
        main_seq_model = IdentitySeqModel(seq_in_dim)

    return GolfSwingModel(
        backbone       = backbone,
        main_seq_model = main_seq_model,
        pose           = pose,
        pose_seq_model = pose_seq_model,
        rw_proj        = rw_proj,
        num_classes       = num_classes,
        dropout           = cfg.get("dropout", True),
        kine_boxcar_k     = cfg.get("kine_boxcar_k", 7),
        kine_feature_mode = kine_feature_mode,
        use_spatial_attn  = use_spatial_attn,
    )
