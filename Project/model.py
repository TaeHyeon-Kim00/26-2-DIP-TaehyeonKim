"""
모델 불러와서 Top / Impact 프레임 및 keypoints 정보 추출.

  1. GSPNet (이벤트 모델) → 8개 이벤트 프레임 (Top, Impact 사용)
  2. 관절 좌표 = GSPNet 안의 YOLO11x-pose 가 이벤트를 찾으면서 뽑은 관절을 그대로 사용 (YOLO 를 따로 안 돌림)
       - 입력은 160x160 letterbox 영상 → 좌표만 원본 해상도 픽셀로 되돌림
       - 골퍼 선택은 GSPNet 규칙 (models/yolo_pose.py: 중심·크기 cascade + 프레임 간 추적, 64프레임마다 초기화)
       - GSPNet 은 사람을 못 찾은 프레임에 직전 관절을 복사함 → 그런 프레임이면 kp["held"] = True
       - 가중치는 yolo11x-pose.pt 와 동일 (체크포인트에서 확인). 원본 해상도로 따로 뽑으려면 PoseEstimator

GSPNet 모델 이름 (CHECKPOINTS / ENSEMBLES)
  (배포판에는 finetune_fold3 하나만 들어 있음)
  finetune_fold3    : 기본값 (DEFAULT_MODEL). 모델 하나만 써서 메모리 1/4 · CPU 속도 약 4배 (배포용).
                      4개 fold 중 검증 PCE-8 이 가장 높음 (0.835)
  finetune_ensemble : 우리 데이터 326개로 4-fold finetune 한 모델 4개의 확률 평균 (예전 기본값)
  finetune_fold{1-4}: fold k 모델 하나. 우리 데이터 중 split == k 인 영상은 학습에 안 쓴 모델
                      (우리 데이터로 평가할 때는 이걸로 out-of-fold 예측해야 공정함)
                      우리 263개 OOF: Top ±2프레임 96%, Impact ±1프레임 99%
  golfdb_only       : GolfDB 로만 학습. 우리 영상에서 PCE-8 0.21 로 성능 나쁨 (비교용)

추론 방식은 golf_swing_event_detection/eval.py 와 동일 (64프레임 청크, sigmoid, 이벤트별 argmax).
"""

import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
# 배포용: GSPNet 모델 코드는 models/ 에 복사, 가중치는 fold3 하나를 fp16 으로 줄여 100MB 미만 조각으로 나눠 저장
# (GitHub 파일 크기 제한 100MB). 처음 불러올 때 조각을 이어 붙여 weights/finetune_fold3_fp16.pth 를 만듦.
# YOLO 가중치도 GSPNet 체크포인트(pose.*)에 들어 있으므로 yolo11x-pose.pt 는 필요 없음 (구조만 yaml 로 생성).
WEIGHTS_DIR = os.path.join(ROOT, "weights")
CHECKPOINTS = {"finetune_fold3": ("finetune_fold3_fp16.pth", os.path.join(ROOT, "configs", "finetune_fold3.yaml"))}
ENSEMBLES = {}
DEFAULT_MODEL = "finetune_fold3"

EVENTS = ["Address", "Toe-up", "Mid-backswing", "Top", "Mid-downswing", "Impact",
          "Mid-follow-through", "Finish"]
COCO_JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
               "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
               "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _device(device):
    import torch

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


# ── 1. GSPNet: 이벤트 프레임 ─────────────────────────────────────────────────────

def _checkpoint_path(fname):
    """weights/<fname>.part* 조각을 이어 붙여 weights/<fname> 을 만든다 (이미 있으면 그대로)."""
    import glob

    path = os.path.join(WEIGHTS_DIR, fname)
    if not os.path.exists(path):
        parts = sorted(glob.glob(path + ".part*"))
        if not parts:
            raise FileNotFoundError(f"가중치 조각이 없습니다: {path}.part*")
        tmp = path + ".tmp"
        with open(tmp, "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    out.write(f.read())
        os.replace(tmp, path)
    return path


def _load_one(name, device):
    import torch

    from models.model import build_model_from_config

    fname, cfg_path = CHECKPOINTS[name]
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    state = torch.load(_checkpoint_path(fname), map_location="cpu", weights_only=True)
    state = {k.replace("shortcut", "downsample").replace("pos_vel_proj", "rw_proj"): v.float()
             for k, v in state.items()}  # fp16 로 저장한 것을 fp32 로 되돌림
    cfg = dict(cfg, dropout=False, lstm_dropout=False, pose_lstm_dropout=False)
    model = build_model_from_config(cfg)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, cfg.get("seq_length", 64)


class GSPNet:
    def __init__(self, name=DEFAULT_MODEL, device=None):
        self.device = _device(device)
        self.name = name
        names = ENSEMBLES.get(name, [name])
        unknown = [n for n in names if n not in CHECKPOINTS]
        if unknown:
            raise ValueError(f"알 수 없는 모델: {unknown}. 사용 가능: {list(CHECKPOINTS) + list(ENSEMBLES)}")
        self.models = [_load_one(n, self.device) for n in names]
        if self.models[0][0].pose is None:
            raise ValueError(f"{names[0]} 모델에는 YOLO 관절 브랜치가 없어 관절을 가져올 수 없습니다.")

    def predict_probs(self, frames, return_kpts=False):
        """frames: (T, 160, 160, 3) RGB uint8 → (T, 8) 이벤트 확률 (앙상블이면 평균).
        return_kpts=True 면 GSPNet 내부 YOLO 관절 (T, 17, 3) 도 반환 (x, y 는 160 입력 픽셀, conf 0~1).
        앙상블의 YOLO 는 모두 같은 가중치·같은 입력이라 첫 모델 것만 사용."""
        import torch

        x = (frames.astype(np.float32) / 255. - MEAN) / STD
        x = torch.from_numpy(x.transpose(0, 3, 1, 2)).unsqueeze(0).to(self.device)  # (1, T, 3, H, W)
        T, H, W = x.shape[1], x.shape[3], x.shape[4]
        out, kpts = [], []
        hook = self.models[0][0].pose.register_forward_hook(lambda m, i, o: kpts.append(o[0].float().cpu()))
        try:
            with torch.no_grad():
                for model, seq_length in self.models:
                    model.eval()
                    logits = [model(x[:, s:s + seq_length]) for s in range(0, T, seq_length)]
                    out.append(torch.sigmoid(torch.cat(logits, 1)).squeeze(0).float().cpu().numpy())
                    hook.remove()  # 첫 모델에서만 수집
        finally:
            hook.remove()
        probs = np.mean(out, 0)
        if not return_kpts:
            return probs
        k = torch.cat(kpts, 0).numpy().reshape(T, 17, 3)  # x, y ∈ [0, 1]
        k[..., 0] *= W
        k[..., 1] *= H
        return probs, k

    def predict_events(self, frames):
        """frames: preprocess.preprocess_video 출력
        → {"frames": {이벤트: 번호}, "conf": {...}, "probs": (T, 8), "kpts160": (T, 17, 3)}"""
        probs, kpts = self.predict_probs(frames, return_kpts=True)
        idx = probs.argmax(0)
        return {
            "frames": {e: int(idx[i]) for i, e in enumerate(EVENTS)},
            "conf": {e: float(probs[idx[i], i]) for i, e in enumerate(EVENTS)},
            "probs": probs,
            "kpts160": kpts,
        }


def kpts160_to_original(k160, W, H, dim=160):
    """preprocess.letterbox_resize 를 거꾸로: 160 letterbox 픽셀 좌표 → 원본 W x H 픽셀 좌표."""
    ratio = dim / max(W, H)
    nh, nw = max(1, round(H * ratio)), max(1, round(W * ratio))
    top, left = (dim - nh) // 2, (dim - nw) // 2
    k = k160.copy()
    k[..., 0] = (k[..., 0] - left) / ratio
    k[..., 1] = (k[..., 1] - top) / ratio
    return k


def inner_keypoints(kpts160, f, W, H, min_conf=0.3):
    """GSPNet 내부 관절 → PoseEstimator 와 같은 형식의 dict. 사람을 한 번도 못 찾았으면 None."""
    k = kpts160[f]
    if not (k[:, 2] > 0).any():
        return None
    held = f > 0 and np.array_equal(k, kpts160[f - 1])  # GSPNet 이 직전 프레임 관절을 복사한 경우
    xy = kpts160_to_original(k, W, H)
    joints = {j: (float(xy[i, 0]), float(xy[i, 1]), float(k[i, 2])) for i, j in enumerate(COCO_JOINTS)}
    vis = xy[k[:, 2] >= min_conf] if (k[:, 2] >= min_conf).any() else xy
    box = [float(vis[:, 0].min()), float(vis[:, 1].min()), float(vis[:, 0].max()), float(vis[:, 1].max())]
    return dict(joints=joints, box=box, det_conf=None, n_person=None, held=bool(held), source="gspnet_inner")


# ── 2. YOLO-Pose: 관절 좌표 ──────────────────────────────────────────────────────

def pick_golfer(result):
    """GolfDB 추출(scripts/extract_golfdb_keypoints.py)과 같은 규칙:
    충분히 큰 사람(최대 면적의 30% 이상) 중 박스 중심이 화면 중앙에 가장 가까운 사람."""
    if result.keypoints is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    H, W = result.orig_shape
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    cx = (boxes[:, 0] + boxes[:, 2]) / 2 / W - 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) / 2 / H - 0.5
    dist = np.hypot(cx, cy)
    dist[area < 0.3 * area.max()] = np.inf
    k = int(np.argmin(dist))
    return dict(
        xy=result.keypoints.xy.cpu().numpy()[k],
        conf=result.keypoints.conf.cpu().numpy()[k],
        box=boxes[k],
        det_conf=float(result.boxes.conf.cpu().numpy()[k]),
        n_person=len(boxes),
    )


class PoseEstimator:
    def __init__(self, device=None, weights="yolo11x-pose.pt"):
        from ultralytics import YOLO

        self.device = _device(device)
        self.yolo = YOLO(weights)

    def __call__(self, img_bgr):
        """원본 해상도 BGR 이미지 1장 → 골퍼 관절 dict {joint: (x, y, conf)} + 메타. 사람 없으면 None."""
        res = self.yolo.predict(img_bgr, device=str(self.device), verbose=False, conf=0.25)[0]
        p = pick_golfer(res)
        if p is None:
            return None
        joints = {j: (float(p["xy"][i, 0]), float(p["xy"][i, 1]), float(p["conf"][i]))
                  for i, j in enumerate(COCO_JOINTS)}
        return dict(joints=joints, box=p["box"].tolist(), det_conf=p["det_conf"], n_person=p["n_person"])


# ── 묶음 ──────────────────────────────────────────────────────────────────────

class SwingModel:
    """GSPNet 을 한 번만 불러와 재사용 (Streamlit 에서는 st.cache_resource 로 감싸기).
    관절은 GSPNet 내부 YOLO 결과를 쓰므로 YOLO 를 따로 불러오지 않음."""

    def __init__(self, name=DEFAULT_MODEL, device=None):
        self.gspnet = GSPNet(name, device)

    def extract(self, frames160, video_path, events=("Top", "Impact")):
        """
        frames160 : preprocess.preprocess_video 의 frames
        video_path: 원본 영상 (그림용 프레임과 원본 해상도 W, H)
        반환: {"events": GSPNet 결과, "keypoints": {이벤트: 관절 dict + frame}, "images": {이벤트: BGR}}
        """
        from preprocess import read_frames

        ev = self.gspnet.predict_events(frames160)
        idx = {e: ev["frames"][e] for e in events}
        imgs = read_frames(video_path, idx.values())
        kps, images = {}, {}
        for e, f in idx.items():
            images[e] = imgs[f]
            H, W = imgs[f].shape[:2]
            k = inner_keypoints(ev["kpts160"], f, W, H)
            if k is not None:
                k["frame"] = f
            kps[e] = k
        return {"events": ev, "keypoints": kps, "images": images}


def load_models(name=DEFAULT_MODEL, device=None):
    return SwingModel(name, device)
