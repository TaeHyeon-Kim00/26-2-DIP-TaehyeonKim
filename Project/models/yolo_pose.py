"""
yolo_pose.py
============
YOLO11-Pose 기반 골퍼 키포인트 추출 파이프라인.

  FramePreprocessor(전처리) → YOLOPoseDetector(순전파+필터링)
  → GolferTracker(GolferSelector 기반 골퍼 선택/추적) → YOLOPose(오케스트레이터)

GolferSelector(단일 프레임 선택)와 GolferTracker(프레임 간 추적)는 서로 독립적인 축이다.
  use_selector : True → Priority Cascade(conf/vis>=0.4 + 중심 근접 + bbox 크기)
                 False → confidence 최댓값만 사용
  use_tracking : True → 직전 프레임 center와 가장 가까운 detection을 우선 선택(연속성 유지)
                 False → 매 프레임 상태 없이 selector만 독립 적용
"""

import torch
import torch.nn as nn
from torchvision.ops import nms as torchvision_nms


# ============================================================================
# Pose
# ============================================================================

class FramePreprocessor:
    """
    프레임 전처리: ImageNet 정규화 복원 + YOLO 배치 추론용 청크 분할.

    Input  : (T, 3, H, W)  ImageNet 정규화된 비디오
    Output : denormalize() → (T, 3, H, W) [0,1] 텐서
             chunks()      → (chunk_t, 3, H, W) 텐서 제너레이터
    """
    _MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    _STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __init__(self, chunk_size=16):
        self.chunk_size = chunk_size

    def denormalize(self, video: torch.Tensor) -> torch.Tensor:
        mean = self._MEAN.to(video.device, video.dtype)
        std  = self._STD.to(video.device, video.dtype)
        return (video * std + mean).clamp(0.0, 1.0)

    def chunks(self, video_01: torch.Tensor):
        for i in range(0, video_01.shape[0], self.chunk_size):
            yield video_01[i:i + self.chunk_size]


class YOLOPoseDetector:
    """
    YOLO11-Pose 순전파 + confidence/NMS/aspect-ratio 필터링.

    Input  : chunk (chunk_t, 3, H, W)  [0,1] 프레임
    Output : list[Tensor(N_det, 56)]  프레임별 필터링된 detection 후보
             (cx, cy, w, h, conf, kpts×51)
    """
    CONF_THRESHOLD   = 0.25  # objectness confidence — 미만 버림
    IOU_THRESHOLD    = 0.45  # NMS IoU threshold
    MIN_ASPECT_RATIO = 0.20  # w/h 미만 → 배경/부분 detection 제거

    def __init__(self, yolo_model_module):
        self.yolo = yolo_model_module
        self.yolo.eval()
        for param in self.yolo.parameters():
            param.requires_grad = False

    def _apply_nms(self, dets):
        """
        dets : (N, 56)  confidence 필터 통과한 예측값 (cx,cy,w,h,conf,kpts...)
        Returns: (M, 56)  NMS 후 남은 예측값
        """
        if dets.shape[0] == 0:
            return dets
        cx, cy, w, h = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
        scores = dets[:, 4]
        keep = torchvision_nms(boxes, scores, self.IOU_THRESHOLD)
        return dets[keep]

    def detect_chunk(self, chunk):
        raw    = self.yolo(chunk)[0]     # (chunk_t, 56, N_det)
        kpts_t = raw.permute(0, 2, 1)    # (chunk_t, N_det, 56)

        frame_dets = []
        for t_idx in range(chunk.shape[0]):
            all_kpts_t  = kpts_t[t_idx]                             # (N_raw, 56)
            conf_mask   = all_kpts_t[:, 4] >= self.CONF_THRESHOLD
            after_conf  = self._apply_nms(all_kpts_t[conf_mask])    # (N_nms, 56)
            aspect_mask = (after_conf[:, 2] / (after_conf[:, 3] + 1e-6)) >= self.MIN_ASPECT_RATIO
            frame_dets.append(after_conf[aspect_mask] if aspect_mask.any() else after_conf)
        return frame_dets


class GolferSelector:
    """
    단일 프레임 detection 후보 중 골퍼를 선택하는 상태 없는(stateless) 전략들.

      select_by_cascade : Priority Cascade
          1단계) visibility < 0.4 인 detection 제거
          2단계) 이미지 중심에 압도적으로 가까운 것 선택 (2위/1위 거리 비 >= 1.5)
          3단계) 비슷한 중심 거리면 bbox가 더 큰 것 선택
      select_by_conf    : objectness confidence 최댓값 선택 (tracking 미사용 시)
    """
    MIN_CENTER_AREA_RATIO  = 0.33  # 중심 후보 면적 / 최대 면적 미만 → area fallback
    CENTER_RATIO_THRESHOLD = 1.5   # dist_2nd / dist_1st >= 이 값이면 중심 기준 선택
    VIS_THRESHOLD          = 0.4   # keypoint visibility 최소 기준

    def select_by_cascade(self, frame_kpts, W, H):
        """
        frame_kpts: (N_det, 56)  raw YOLO output (cx, cy, w, h, conf, kpts×51)
        Returns   : int  best detection index
        """
        vis  = frame_kpts[:, 5:][:, 2::3].mean(dim=1)  # (N_det,) 평균 keypoint confidence
        area = frame_kpts[:, 2] * frame_kpts[:, 3]      # (N_det,) bbox 면적 (pixel²)
        cx   = frame_kpts[:, 0]

        # 1단계: visibility 필터 — 너무 흐린 detection 제거
        valid = (vis >= self.VIS_THRESHOLD).nonzero(as_tuple=True)[0]
        if len(valid) == 0:
            valid = torch.arange(len(vis), device=frame_kpts.device)  # 전부 허용

        if len(valid) == 1:
            return valid[0].item()

        # 2단계: 이미지 중심 거리 — 골프 영상은 카메라가 골퍼를 중앙에 둠
        img_cx        = W / 2.0
        dist_to_center = ((cx[valid] - img_cx) ** 2).sqrt()
        sorted_dist, _ = dist_to_center.sort()
        center_ratio   = sorted_dist[1] / (sorted_dist[0] + 1e-6)

        if center_ratio >= self.CENTER_RATIO_THRESHOLD:
            center_best   = valid[dist_to_center.argmin()]
            max_area      = area[valid].max()
            # 중심 선택 후보가 너무 작으면 배경 인물 → 면적 최대로 fallback
            if area[center_best] >= max_area * self.MIN_CENTER_AREA_RATIO:
                return center_best.item()

        # 3단계: 비슷한 중심 거리 또는 중심 후보가 너무 작음 → 더 큰 bbox가 골퍼
        valid_area = area[valid]
        return valid[valid_area.argmax()].item()

    def select_by_conf(self, frame_kpts):
        """objectness confidence 최대인 detection 인덱스 반환."""
        if frame_kpts.shape[0] == 0:
            return None
        return frame_kpts[:, 4].argmax().item()


class GolferTracker:
    """
    비디오 내 프레임 간 골퍼 bbox center를 추적하는 상태 저장 컴포넌트.
    골퍼 "선택"(어느 프레임을 볼지)과 "추적"(프레임 간 동일 인물 유지)은
    서로 독립적인 축이며, use_selector / use_tracking 두 플래그로 각각 켜고 끌 수 있다.

      - use_selector=True  : 선택이 필요한 프레임(첫 프레임/추적 실패)에서
                              GolferSelector.select_by_cascade(conf/vis>=0.4 필터 +
                              이미지 중심 근접 + bbox 크기)로 골퍼 확정
      - use_selector=False : 위 대신 GolferSelector.select_by_conf(confidence 최댓값)로 확정
      - use_tracking=True  : 이후 프레임은 직전 bbox center와 가장 가까운 detection 선택.
                              모든 detection이 PROXIMITY_THRESHOLD보다 멀면(jump) 위 selector로 재획득
      - use_tracking=False : 매 프레임 상태 없이(state-free) 위 selector만 독립 적용

      (해당 프레임에 detection이 아예 없을 때만 None을 반환해 caller가 hold 처리)
    """
    PROXIMITY_THRESHOLD = 0.3   # 이전 프레임 center와의 거리 — 초과 시 selector fallback

    def __init__(self, selector: GolferSelector, use_selector=True, use_tracking=True):
        self.selector     = selector
        self.use_selector = use_selector
        self.use_tracking = use_tracking
        self.prev_center  = None   # (cx_norm, cy_norm) 또는 None

    def _select_golfer(self, frame_kpts, W, H):
        """상태 없이 단일 프레임에서 골퍼 하나를 고르는 selector 적용."""
        if self.use_selector:
            return self.selector.select_by_cascade(frame_kpts, W, H)
        return self.selector.select_by_conf(frame_kpts)

    def select(self, frame_kpts, W, H):
        """
        frame_kpts : (N_det, 56)
        Returns    : best_idx (int) 또는 None (detection이 아예 없을 때만 → caller가 hold 처리)
        """
        if frame_kpts.shape[0] == 0:
            return None

        if not self.use_tracking:
            return self._select_golfer(frame_kpts, W, H)

        if self.prev_center is None:
            best = self._select_golfer(frame_kpts, W, H)
        else:
            cx_norm = frame_kpts[:, 0] / W
            cy_norm = frame_kpts[:, 1] / H
            dist = ((cx_norm - self.prev_center[0]) ** 2 +
                    (cy_norm - self.prev_center[1]) ** 2).sqrt()
            if dist.min().item() > self.PROXIMITY_THRESHOLD:
                best = self._select_golfer(frame_kpts, W, H)   # jump → selector로 재획득
            else:
                best = dist.argmin().item()

        self.prev_center = (
            frame_kpts[best, 0].item() / W,
            frame_kpts[best, 1].item() / H,
        ) # golfer candidate의 center 설정
        return best


class YOLOPose(nn.Module):
    """
    YOLO11-Pose 키포인트 추출기. 항상 frozen.

    Input  : (B, T, 3, H, W)
    Output : (B, T, 51)  — 17 joints × (x, y, conf)

    FramePreprocessor(전처리) → YOLOPoseDetector(순전파+필터링)
    → GolferTracker(GolferSelector 기반 골퍼 선택/추적) 순으로 비디오별 순차 처리.
    """
    OUT_DIM    = 51
    CHUNK_SIZE = 16    # YOLO 배치 추론 크기

    def __init__(self, yolo_model_module, use_selector=True, use_tracking=True):
        super().__init__()
        self.yolo         = yolo_model_module   # nn.Module로 등록 (freeze/checkpoint 호환)
        self.use_selector = use_selector
        self.use_tracking = use_tracking

        self.preprocessor = FramePreprocessor(chunk_size=self.CHUNK_SIZE)
        self.detector      = YOLOPoseDetector(self.yolo)
        self.selector       = GolferSelector()

        sel_mode = "Priority Cascade" if use_selector else "Conf-Only"
        trk_mode = "+ Proximity Tracking" if use_tracking else "(no tracking)"
        print(f"✓ YOLO Pose: {sel_mode} {trk_mode}")

    def train(self, mode=True):
        super().train(mode)
        self.yolo.eval()   # model.train() 재귀 전파에도 항상 eval 유지
        return self

    @torch.no_grad()
    def forward(self, x):
        """
        x : (B, T, 3, H, W)  정규화된 전체 프레임 (이미 crop된 160x160 영상)
        """
        B, T, C, H, W = x.shape

        all_kpts = []  # (B, T, 51)

        for b in range(B):
            video    = x[b]                                    # (T, 3, H, W)
            video_01 = self.preprocessor.denormalize(video)   # [0,1] 복원

            tracker    = GolferTracker(self.selector, self.use_selector, self.use_tracking)
            last_kpts  = x.new_zeros(self.OUT_DIM)   # 직전 유효 keypoint (hold용)
            video_kpts = []     # (T, 51)

            for chunk in self.preprocessor.chunks(video_01):
                for frame_kpts in self.detector.detect_chunk(chunk):
                    best = tracker.select(frame_kpts, W, H)
                    if best is None:
                        video_kpts.append(last_kpts)
                        continue

                    kp        = frame_kpts[best, 5:].clone()   # (51,) chunk 메모리 해제를 위해 clone
                    last_kpts = kp
                    video_kpts.append(kp)

            all_kpts.append(torch.stack(video_kpts))         # (T, 51)

        out = torch.stack(all_kpts).detach()   # (B, T, 51)

        # x, y를 [0, W/H] → [0, 1]로 정규화  (conf는 이미 [0,1])
        out[..., 0::3] /= W   # x
        out[..., 1::3] /= H   # y

        return out   # (B, T, 51)  — x,y ∈ [0,1], conf ∈ [0,1]
