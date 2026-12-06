"""
kinematics.py
=============
kine 관절 인덱스 상수 및 RW(오른손목) kinematic 피처 추출 헬퍼
(Boxcar smoothing + centered diff, GPU-native).
"""

import torch
import torch.nn.functional as F

# ============================================================================
# 상수
# ============================================================================

KINE_JOINT_INDICES = [5, 6, 7, 8, 9, 10, 11, 12]   # L/R shoulder, L/R elbow, L/R wrist, L/R hip
KINE_JOINT_DIM     = len(KINE_JOINT_INDICES) * 3    # 24d

_LSH_Y_IN_KINE = KINE_JOINT_INDICES.index(5)  * 3 + 1  # left  shoulder y (=1)
_RSH_Y_IN_KINE = KINE_JOINT_INDICES.index(6)  * 3 + 1  # right shoulder y (=4)
_RW_Y_IN_KINE  = KINE_JOINT_INDICES.index(10) * 3 + 1  # right wrist   y (=16)

KINE_FEATURES_V2_DIM = 16   # kine_features_v2() 출력 차원


# ============================================================================
# 공용 헬퍼
# ============================================================================

def _xy(kine_kpts: torch.Tensor, joint_id: int):
    """joint_id(COCO idx) → (x, y), 각각 (B, T)."""
    i = KINE_JOINT_INDICES.index(joint_id)
    return kine_kpts[:, :, 3 * i], kine_kpts[:, :, 3 * i + 1]


def _shoulder_mid(kine_kpts: torch.Tensor):
    lsx, lsy = _xy(kine_kpts, 5)
    rsx, rsy = _xy(kine_kpts, 6)
    return (lsx + rsx) / 2.0, (lsy + rsy) / 2.0


def _shoulder_width(kine_kpts: torch.Tensor) -> torch.Tensor:
    lsx, lsy = _xy(kine_kpts, 5)
    rsx, rsy = _xy(kine_kpts, 6)
    return torch.sqrt((rsx - lsx) ** 2 + (rsy - lsy) ** 2).clamp_min(1e-6)


def _boxcar_vel(signal: torch.Tensor, k: int = 7) -> torch.Tensor:
    """(B, T) 신호 → Boxcar smooth → centered diff. Returns (B, T)."""
    kernel = signal.new_ones(1, 1, k) / k
    smooth = F.conv1d(signal.unsqueeze(1), kernel, padding=k // 2).squeeze(1)

    dy = torch.zeros_like(smooth)
    if smooth.shape[1] > 2:
        dy[:, 1:-1] = (smooth[:, 2:] - smooth[:, :-2]) / 2.0
    if smooth.shape[1] > 1:
        dy[:, 0]  = smooth[:, 1]  - smooth[:, 0]
        dy[:, -1] = smooth[:, -1] - smooth[:, -2]
    return dy


# ============================================================================
# RW kinematic helpers  (Boxcar + centered_diff, GPU-native)
# ============================================================================

def _sh_y(kine_kpts: torch.Tensor) -> torch.Tensor:
    return (kine_kpts[:, :, _LSH_Y_IN_KINE] +
            kine_kpts[:, :, _RSH_Y_IN_KINE]) / 2.0


def wrist_rel_pos(kine_kpts: torch.Tensor, joint_id: int) -> torch.Tensor:
    """shoulder 중점 기준 손목 Y 상대 위치 (+↑). joint_id: 9(L-wrist) / 10(R-wrist). Returns (B, T, 1)."""
    _, wy = _xy(kine_kpts, joint_id)
    _, sy = _shoulder_mid(kine_kpts)
    return -(wy - sy).unsqueeze(-1)


def wrist_boxcar_vel(kine_kpts: torch.Tensor, joint_id: int, k: int = 7) -> torch.Tensor:
    """shoulder 정규화 손목 Y → Boxcar smooth → centered diff. Returns (B, T, 1)."""
    _, wy = _xy(kine_kpts, joint_id)
    _, sy = _shoulder_mid(kine_kpts)
    norm = -(wy - sy)
    return _boxcar_vel(norm, k).unsqueeze(-1)


def rw_rel_pos(kine_kpts: torch.Tensor) -> torch.Tensor:
    """shoulder 중점 기준 RW Y 상대 위치 (+↑). Returns (B, T, 1)."""
    return wrist_rel_pos(kine_kpts, 10)


def rw_boxcar_vel(kine_kpts: torch.Tensor, k: int = 7) -> torch.Tensor:
    """shoulder 정규화 RW Y → Boxcar smooth → centered diff. Returns (B, T, 1)."""
    return wrist_boxcar_vel(kine_kpts, 10, k)


# ============================================================================
# 확장 engineered kinematic features (양손목/회전각/X-factor/팔꿈치각/그립거리)
# ============================================================================

def shoulder_angle(kine_kpts: torch.Tensor) -> torch.Tensor:
    """L→R 어깨 벡터의 각도(라디안). Returns (B, T, 1)."""
    lsx, lsy = _xy(kine_kpts, 5)
    rsx, rsy = _xy(kine_kpts, 6)
    return torch.atan2(rsy - lsy, rsx - lsx).unsqueeze(-1)


def hip_angle(kine_kpts: torch.Tensor) -> torch.Tensor:
    """L→R 힙 벡터의 각도(라디안). Returns (B, T, 1)."""
    lhx, lhy = _xy(kine_kpts, 11)
    rhx, rhy = _xy(kine_kpts, 12)
    return torch.atan2(rhy - lhy, rhx - lhx).unsqueeze(-1)


def x_factor(kine_kpts: torch.Tensor) -> torch.Tensor:
    """어깨 회전각 - 힙 회전각, [-pi, pi]로 wrap. Returns (B, T, 1)."""
    diff = shoulder_angle(kine_kpts) - hip_angle(kine_kpts)
    return torch.atan2(torch.sin(diff), torch.cos(diff))


def elbow_angle(kine_kpts: torch.Tensor, side: str = "R") -> torch.Tensor:
    """어깨-팔꿈치-손목 사이각(라디안, 0=완전히 접힘 ~ pi=완전히 폄). side: 'L' / 'R'. Returns (B, T, 1)."""
    sh_id, el_id, wr_id = (5, 7, 9) if side == "L" else (6, 8, 10)
    shx, shy = _xy(kine_kpts, sh_id)
    elx, ely = _xy(kine_kpts, el_id)
    wrx, wry = _xy(kine_kpts, wr_id)
    v1x, v1y = shx - elx, shy - ely
    v2x, v2y = wrx - elx, wry - ely
    dot  = v1x * v2x + v1y * v2y
    norm = (torch.sqrt(v1x ** 2 + v1y ** 2) * torch.sqrt(v2x ** 2 + v2y ** 2)).clamp_min(1e-6)
    cos_ang = (dot / norm).clamp(-1.0, 1.0)
    return torch.acos(cos_ang).unsqueeze(-1)


def wrist_distance(kine_kpts: torch.Tensor) -> torch.Tensor:
    """양 손목 사이 거리, 어깨너비로 정규화 (그립 압축도 proxy). Returns (B, T, 1)."""
    lwx, lwy = _xy(kine_kpts, 9)
    rwx, rwy = _xy(kine_kpts, 10)
    sw = _shoulder_width(kine_kpts)
    return (torch.sqrt((rwx - lwx) ** 2 + (rwy - lwy) ** 2) / sw).unsqueeze(-1)


def kine_features_v2(kine_kpts: torch.Tensor, k: int = 7) -> torch.Tensor:
    """확장 engineered kinematic feature 세트.

    어깨/힙 회전각은 촬영 세팅상 ±pi 경계를 넘는 회전은 없다고 가정한다
    (경계를 넘으면 boxcar smoothing 시 각속도가 왜곡될 수 있음).

    Returns: (B, T, KINE_FEATURES_V2_DIM=16)
        [LW_pos, LW_vel, RW_pos, RW_vel,
         sh_angle, sh_angvel, hip_angle, hip_angvel,
         x_factor, x_factor_vel,
         L_elbow, L_elbow_vel, R_elbow, R_elbow_vel,
         wrist_dist, wrist_dist_vel]
    """
    feats = []
    for joint_id in (9, 10):   # L-wrist, R-wrist
        feats.append(wrist_rel_pos(kine_kpts, joint_id))
        feats.append(wrist_boxcar_vel(kine_kpts, joint_id, k))

    for angle_fn in (shoulder_angle, hip_angle, x_factor):
        ang = angle_fn(kine_kpts)
        feats.append(ang)
        feats.append(_boxcar_vel(ang.squeeze(-1), k).unsqueeze(-1))

    for side in ("L", "R"):
        ang = elbow_angle(kine_kpts, side)
        feats.append(ang)
        feats.append(_boxcar_vel(ang.squeeze(-1), k).unsqueeze(-1))

    wd = wrist_distance(kine_kpts)
    feats.append(wd)
    feats.append(_boxcar_vel(wd.squeeze(-1), k).unsqueeze(-1))

    return torch.cat(feats, dim=2)
