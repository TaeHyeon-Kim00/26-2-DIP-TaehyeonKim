"""
입력 영상 전처리.

  - GSPNet 입력용: 전체 프레임을 160x160 letterbox (학습 데이터 gsp_videos 와 동일한 방식)
      긴 변 = 160 으로 비율 유지 resize → 짧은 변을 ImageNet 평균색으로 패딩
      프레임을 자르거나 건너뛰지 않으므로 프레임 번호 = 원본 영상 프레임 번호
  - 관절 추출용: 원본 해상도에서 원하는 프레임(Top, Impact)만 다시 읽음 (read_frames)

※ 이벤트 모델은 30fps 영상으로만 학습됨. 다른 fps 는 경고만 하고 그대로 진행.
"""

import cv2
import numpy as np

DIM = 160
TRAIN_FPS = 30
PAD_COLOR_BGR = (0.406 * 255, 0.456 * 255, 0.485 * 255)


def letterbox_resize(img, dim=DIM):
    """golf_imu_project/scripts/preprocess_videos.py 와 동일."""
    h, w = img.shape[:2]
    ratio = dim / max(h, w)
    new_h, new_w = max(1, round(h * ratio)), max(1, round(w * ratio))
    resized = cv2.resize(img, (new_w, new_h))
    dh, dw = dim - new_h, dim - new_w
    return cv2.copyMakeBorder(resized, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2,
                              cv2.BORDER_CONSTANT, value=PAD_COLOR_BGR)


def preprocess_video(path):
    """
    영상 → GSPNet 입력.
    반환: frames (T, 160, 160, 3) RGB uint8, info {fps, n_frames, width, height, warnings}
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"영상을 열 수 없습니다: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if img.shape[:2] != (DIM, DIM):
            img = letterbox_resize(img)
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"프레임을 읽지 못했습니다: {path}")

    warnings = []
    if fps and abs(fps - TRAIN_FPS) > 1:
        warnings.append(f"영상 fps={fps:.1f}. 이벤트 모델은 {TRAIN_FPS}fps 로 학습되어 정확도가 떨어질 수 있음")
    info = dict(fps=fps, n_frames=len(frames), width=W, height=H, warnings=warnings)
    return np.stack(frames), info


def read_frames(path, wanted):
    """원본 해상도 프레임 중 wanted 번호만 BGR 로 반환 {번호: 이미지}. (순차 읽기: mp4 seek 부정확 회피)"""
    wanted = set(int(i) for i in wanted)
    out, i = {}, 0
    cap = cv2.VideoCapture(str(path))
    while wanted - out.keys():
        ok, img = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = img
        i += 1
    cap.release()
    missing = wanted - out.keys()
    if missing:
        raise ValueError(f"프레임을 읽지 못했습니다: {sorted(missing)}")
    return out
