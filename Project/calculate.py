"""
keypoints 정보로 관절 지표 계산 + 프로 선수 관절 통계 (GolfDB) 와 비교.

지표 정의·계산식은 scripts/compute_swing_metrics.py 의 것을 그대로 사용 (GolfDB 분포와 같은 계산).
  - 각도(deg) 와 몸통 길이 대비 거리(torso) 라서 영상 해상도·촬영 거리와 무관
  - 오른손잡이, 표준 촬영 방향 기준 (정면: 화면 오른쪽 = 타깃, 측면: 화면 오른쪽 = 공).
    좌우가 뒤집혀 찍힌 영상은 지원하지 않음

비교 기준: data/metrics_swing.csv (GolfDB 스윙별 지표, 같은 view x event)
  프로 내 백분위 : GolfDB 중 이 값보다 작은 스윙 비율 (%)
  편차 점수      : |값 - 중앙값| / (IQR / 1.349)  → 강건한 z 점수. 1 ≈ 1 표준편차 수준
  등급 / 판정   : p25~p75 = 좋음(프로 중심), p10~p25·p75~p90 = 주의(프로 가장자리), 그 밖 = 교정 필요.
                  GOOD_SIDE 에 유리한 방향이 있는 지표는 그쪽으로 벗어나면 한 단계 낮춤 (grade_value)
  CAUTION 지표(2D 로 신뢰하기 어려운 것)는 제외

핵심 지표 (KEY_METRICS, 뷰 x 구간별. LLM 에는 이 지표만 보냄)
  정면 Top    : spine_side_tilt, hip_shift
  정면 Impact : spine_side_tilt, hip_shift, lead_knee_valgus
  정면 delta  : spine_side_tilt, hip_shift
  측면 Top    : spine_forward_tilt, lead_knee_angle
  측면 Impact : spine_forward_tilt, hip_depth, lead_knee_angle
  측면 delta  : spine_forward_tilt, lead_knee_angle
  근거: Chu et al. 2010 (Top 리드 무릎 굴곡·트레일쪽 측굴, Impact 전방 기울기), 李淑媛 (전방 기울기 유지),
        Cole & Grimshaw 2016 (다운스윙 골반 타깃쪽 이동), Kim 2022 / Purevsuren 2020 (리드 무릎 외·내반 부하)

신뢰도 (비교표 '신뢰도' 열, LLM 이 '판단 보류' 로 다룸)
  - 지표에 쓰인 관절 conf < 0.5        → 값 없음, 판정 '측정 불가'
  - 사람 미검출로 직전 프레임 관절 사용 → 낮음
  - 측면 리드 무릎: 다리 겹침 검사 (LEG_OVERLAP). 정강이 좌우 길이 비율 또는 무릎 간 거리가
    GolfDB 프로 측면 분포의 2 백분위보다 작으면 낮음
  - delta 는 Top / Impact 중 하나라도 낮으면 낮음
"""

import os

import numpy as np
import pandas as pd

from scripts.compute_swing_metrics import CAUTION, DEFS, EVENTS, add_delta, compute, metrics_for

GOLFDB_METRICS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/metrics_swing.csv")
JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "nose"]
KEY_METRICS = {
    "face-on": {
        "Top": ["spine_side_tilt", "hip_shift"],
        "Impact": ["spine_side_tilt", "hip_shift", "lead_knee_valgus"],
        "delta": ["spine_side_tilt", "hip_shift"],
    },
    "down-the-line": {
        "Top": ["spine_forward_tilt", "lead_knee_angle"],
        "Impact": ["spine_forward_tilt", "hip_depth", "lead_knee_angle"],
        "delta": ["spine_forward_tilt", "lead_knee_angle"],
    },
}
# 지표별 섹션 출력용 고정 설명 (LLM 이 아니라 항상 같은 문장). 섹션 순서 = KEY_METRICS 에 처음 나오는 순서
METRIC_INFO = {
    "spine_side_tilt": ("상체 기울기",
                        "- 몸통이 옆으로 기울어져 있는 정도\n"
                        "- 계산 방법: 어깨 중심과 골반 중심을 이은 선이 수직선과 이루는 각도\n"
                        "- Top 자세: 상체가 오른쪽으로 약간 기울어야 함\n"
                        "- Impact 자세: 기울기가 Top에 비해 커질수록 우수함 (Chu et al., 2010)"),
    "hip_shift": ("골반 이동",
                  "- 체중 이동을 나타내는 간접 지표\n"
                  "- 계산 방법: (골반 중심 - 두 발 중심) / 몸통의 길이\n"
                  "- Impact 자세에서 골반이 타깃 쪽으로 이동할수록 우수함 (Cole & Grimshaw, 2016)"),
    "lead_knee_valgus": ("왼무릎 정렬",
                         "- 체중을 받쳐주는 왼무릎이 안쪽으로 무너지는지\n"
                         "- 계산 방법: 왼골반과 왼발목을 이은 직선에서 왼무릎이 꺾인 각도\n"
                         "- 안쪽으로 무너지면 회전하는 힘을 제대로 받치지 못해 무릎 인대(ACL 등) 부상 위험이 높아짐 (Kim, 2022)\n"),       
    "spine_forward_tilt": ("상체 앞 숙임",
                           "- 상체를 공 쪽으로 숙인 정도 (스윙의 회전 축)\n"
                           "- 계산 방법: 어깨 중심과 골반 중심을 이은 선이 수직선과 이루는 각도\n"
                           "- Top·Impact 자세: 어드레스 때 숙인 각도를 유지할수록 우수함 (Chu et al., 2010)\n"
                           "- 상체가 일어서면 클럽과 공의 거리가 달라져 뒤땅·탑볼이 나기 쉬움"),
    "hip_depth": ("골반 앞뒤 위치",
                  "- 다운스윙에서 골반이 공 쪽으로 밀려 나오는지 (얼리 익스텐션)\n"
                  "- 계산 방법: (골반 중심 - 두 발 중심) / 몸통의 길이\n"
                  "- Impact 자세: 골반이 공 쪽으로 밀려 나올수록 팔이 지나갈 공간이 좁아져 정타가 어려워짐"),
    "lead_knee_angle": ("왼무릎 굽힘",
                        "- 왼다리가 스윙의 힘을 받쳐 주는 방식\n"
                        "- 계산 방법: 왼골반 - 왼무릎 - 왼발목이 이루는 각도 (180° = 완전히 펴짐)\n"
                        "- Top 자세: 왼무릎이 적당히 굽혀져 있을수록 우수함 (Chu et al., 2010)\n"
                        "- Impact 자세: 무릎을 펴면서 지면을 밀어 회전에 힘을 보탬"),
}


def md_escape(text):
    """마크다운에서 '~a~b~' 가 취소선이 되지 않게 물결표 이스케이프 (p25~p75 같은 범위 표기용)."""
    return text.replace("~", "\\~") if isinstance(text, str) else text


# 결과 맨 위에 한 번만 보여 주는 그림 읽는 법 (앱 · feedback.md 공통)
RESULT_GUIDE = (
    "**그림 읽는 법**\n"
    "- 색 = 등급: 🟢 좋음 / 🟡 주의 / 🟠 교정 필요 / ⚪ 신뢰도 낮음 (사용자 선·숫자, 분포 곡선 아래 색 모두 같은 뜻)\n"
    "    - 기본: 프로 중심(p25~p75) = 좋음, 프로 가장자리(p10~p25, p75~p90) = 주의, 프로 범위(p10~p90) 밖 = 교정 필요\n"
    "    - 연구상 유리한 방향이 있는 지표는 그쪽으로 벗어나면 한 단계 너그럽게 봄 (가장자리 = 좋음, 범위 밖 = 주의)\n"
    "- 프레임 그림: 파란색 = 프로(GolfDB), 사용자 관절 위치를 기준으로 프로 값일 때의 모습을 겹쳐 그림. "
    "진한 파란 영역 = 프로 중심(p25~p75), 연한 파란 영역 = 프로 범위(p10~p90), 파란 점선 = 프로 중앙값, 흰 점선 = 기준선\n"
    "- 분포 곡선: 곡선 = GolfDB 프로 스윙 분포, 곡선 아래 색 = 그 값이 나오면 받을 등급, "
    "파란 점선 = 프로 중앙값, 굵은 세로선 = 사용자 값 (색 = 사용자 등급)"
)


def metric_sections(view):
    """[(지표, [이 지표가 핵심인 구간...])] — 지표별 섹션 순서."""
    order = []
    for ev in ("Top", "Impact", "delta"):
        for k in KEY_METRICS[view][ev]:
            if k not in order:
                order.append(k)
    return [(k, [ev for ev in ("Top", "Impact", "delta") if k in KEY_METRICS[view][ev]]) for k in order]


EVENT_KO = {"Top": "Top 자세", "Impact": "Impact 자세", "delta": "Top→Impact 변화량"}
EVENT_ORDER = {"Top": 0, "Impact": 1, "delta": 2}

# 핵심 지표가 쓰는 관절 (conf < 0.5 인 관절 이름을 사유로 알려주기 위함)
METRIC_JOINTS = {
    "spine_side_tilt": ["l_shoulder", "r_shoulder", "l_hip", "r_hip"],
    "spine_forward_tilt": ["l_shoulder", "r_shoulder", "l_hip", "r_hip"],
    "hip_shift": ["l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_ankle", "r_ankle"],
    "hip_depth": ["l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_ankle", "r_ankle"],
    "lead_knee_angle": ["l_hip", "l_knee", "l_ankle"],
    "lead_knee_valgus": ["l_hip", "l_knee", "l_ankle"],
}
JOINT_KO = {"l_shoulder": "왼어깨", "r_shoulder": "오른어깨", "l_hip": "왼골반", "r_hip": "오른골반",
            "l_knee": "왼무릎", "r_knee": "오른무릎", "l_ankle": "왼발목", "r_ankle": "오른발목"}
# 측면 다리 겹침 기준 = GolfDB 프로 측면 분포의 2 백분위 (event: (정강이 좌우 길이 비율, 무릎 간 거리 / 몸통))
# fold1 검증 23개(GSPNet 내부 YOLO)에서 Top 6개, Impact 2개가 걸림
LEG_OVERLAP = {"Top": (0.75, 0.16), "Impact": (0.80, 0.04)}
LEG_METRICS = {"lead_knee_angle"}


def to_wide(keypoints, view):
    """model.SwingModel.extract 의 keypoints → compute() 입력 형식 (이벤트별 1행)."""
    rows = []
    for ev in EVENTS:
        k = keypoints.get(ev)
        if not k:
            continue
        r = dict(id=0, player="user", view=view, slow=0, event=ev, review_flag=False, frame=k["frame"])
        for j in JOINTS:
            r[f"{j}_x"], r[f"{j}_y"], r[f"{j}_c"] = k["joints"][j]
        rows.append(r)
    return pd.DataFrame(rows)


def compute_metrics(keypoints, view):
    """반환: event 별 지표 DataFrame (Top/Impact 둘 다 있으면 Top→Impact 변화량 delta 행 포함)."""
    w = to_wide(keypoints, view)
    if w.empty:
        raise ValueError("관절을 추출한 프레임이 없습니다.")
    m = compute(w)
    if {"Top", "Impact"} <= set(m.event):
        m = add_delta(m)
    return m


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def reliability_notes(keypoints, view):
    """{(event, metric): [사유, ...]} — 핵심 지표 중 신뢰도가 낮은 것. delta 는 Top/Impact 사유를 합침."""
    notes = {}
    for ev in EVENTS:
        k = keypoints.get(ev)
        if not k:
            continue
        J = k["joints"]
        common = ["사람을 찾지 못해 직전 프레임 관절을 사용"] if k.get("held") else []
        leg = []
        if view == "down-the-line":
            shin_l, shin_r = _dist(J["l_knee"], J["l_ankle"]), _dist(J["r_knee"], J["r_ankle"])
            sh_c = [(J["l_shoulder"][i] + J["r_shoulder"][i]) / 2 for i in (0, 1)]
            hip_c = [(J["l_hip"][i] + J["r_hip"][i]) / 2 for i in (0, 1)]
            torso = _dist(sh_c, hip_c)
            shin_ratio = min(shin_l, shin_r) / max(shin_l, shin_r) if max(shin_l, shin_r) > 0 else 0
            knee_gap = _dist(J["l_knee"], J["r_knee"]) / torso if torso > 0 else 0
            th_ratio, th_gap = LEG_OVERLAP[ev]
            if shin_ratio < th_ratio or knee_gap < th_gap:
                leg = [f"측면에서 두 다리가 겹쳐 무릎·발목 위치가 부정확할 수 있음 "
                       f"(정강이 좌우 길이 비율 {shin_ratio:.2f}, 무릎 간 거리 {knee_gap:.2f})"]
        for m, joints in METRIC_JOINTS.items():
            low = [JOINT_KO[j] for j in joints if J[j][2] < 0.5]
            r = common + ([f"관절 검출 신뢰도 낮음({', '.join(low)})"] if low else []) \
                + (leg if m in LEG_METRICS else [])
            if r:
                notes[(ev, m)] = r
    for m in METRIC_JOINTS:
        r = [f"{ev}: {x}" for ev in EVENTS for x in notes.get((ev, m), [])]
        if r:
            notes[("delta", m)] = r
    return notes


# 연구 근거로 '어느 쪽이 유리한지' 알려진 (지표, 구간). '+' = 값이 클수록 유리, '-' = 작을수록 유리.
# 없는 (지표, 구간)은 방향 근거가 없으므로 프로 중앙값에 가까울수록 좋다고 봄 (양쪽 대칭).
GOOD_SIDE = {
    ("spine_side_tilt", "Impact"): "+",
    ("spine_side_tilt", "delta"): "+",
    ("hip_shift", "Impact"): "+",
    ("hip_shift", "delta"): "+",
    ("hip_depth", "Impact"): "-",
    ("lead_knee_angle", "Top"): "-",
}
GOOD_SIDE_TEXT = {
    ("spine_side_tilt", "Impact"): "+ 쪽 유리: 오른쪽으로 더 기울수록 공 속도↑ (Chu 2010)",
    ("spine_side_tilt", "delta"): "+ 쪽 유리: 다운스윙 중 오른쪽 기울기가 커질수록 좋음 (Chu 2010)",
    ("hip_shift", "Impact"): "+ 쪽 유리: 골반이 타깃 쪽으로 옮겨 옴 (Cole & Grimshaw 2016)",
    ("hip_shift", "delta"): "+ 쪽 유리: 다운스윙 중 타깃 쪽 이동 (Cole & Grimshaw 2016)",
    ("hip_depth", "Impact"): "- 쪽 유리: + 로 클수록 골반이 공 쪽으로 나옴 (얼리 익스텐션)",
    ("lead_knee_angle", "Top"): "- 쪽 유리: 왼무릎을 더 굽힐수록 공 속도↑ (Chu 2010)",
}
GRADES = ("좋음", "주의", "교정 필요")


def grade_value(v, p10, p25, p75, p90, good=None):
    """프로 분포에서의 위치 → (등급, 판정 문구).

    p25~p75 = 좋음 (프로 중심), p10~p25 / p75~p90 = 주의 (프로 가장자리), 그 밖 = 교정 필요.
    good('+'/'-') 이 있으면 유리한 쪽으로 벗어난 것은 한 단계 낮춰 봄
    (유리한 쪽 가장자리 = 좋음, 유리한 쪽 범위 밖 = 주의).
    """
    side = "+" if v > p75 else "-" if v < p25 else None
    if side is None:
        return "좋음", "프로 중심 구간(p25~p75)"
    favorable = good == side
    word = "큼" if side == "+" else "작음"
    if p10 <= v <= p90:
        return ("좋음" if favorable else "주의"), f"프로 가장자리(프로보다 {word}{', 유리한 쪽' if favorable else ''})"
    return ("주의" if favorable else "교정 필요"), f"프로 범위(p10~p90) 밖(프로보다 {word}{', 유리한 쪽' if favorable else ''})"


def compare_to_golfdb(metrics, keypoints=None, ref_path=GOLFDB_METRICS):
    """metrics: compute_metrics 결과 → 지표별 GolfDB 비교표.

    핵심 지표(뷰 x 구간)는 값이 없어도 '측정 불가' 행으로 남기고, '신뢰도' 열에 사유를 적음.
    정렬: 핵심 지표 먼저 (구간 순), 그다음 기타 지표 편차 큰 순.
    """
    ref = pd.read_csv(ref_path)
    view = metrics["view"].iloc[0]
    notes = reliability_notes(keypoints, view) if keypoints else {}
    recs = []
    for ev in EVENTS + ["delta"]:
        t = metrics[metrics.event == ev]
        if t.empty:
            continue
        key = KEY_METRICS[view][ev]
        g = ref[(ref["view"] == view) & (ref.event == ev)]
        for k in metrics_for(view):
            if any(CAUTION.get((view, e, k)) for e in ([ev] if ev != "delta" else EVENTS)):
                continue
            v = t[k].iloc[0]
            s = g[k].dropna()
            if len(s) < 20:
                continue
            note = notes.get((ev, k), [])
            if pd.isna(v):
                if k in key:
                    recs.append({"핵심 지표": True, "구간": EVENT_KO[ev], "지표": k, "단위": DEFS[k][1],
                                 "정의/부호": DEFS[k][2], "사용자 값": None,
                                 "프로 중앙값": round(float(s.median()), 2),
                                 "등급": "측정 불가", "판정": "측정 불가",
                                 "신뢰도": "낮음: " + "; ".join(note or ["관절 검출 신뢰도 낮음"])})
                continue
            p10, p25, med, p75, p90 = s.quantile([0.10, 0.25, 0.5, 0.75, 0.90])
            scale = (p75 - p25) / 1.349
            z = (v - med) / scale if scale > 0 else np.nan
            good = GOOD_SIDE.get((k, ev))
            grade, verdict = grade_value(v, p10, p25, p75, p90, good)
            recs.append({
                "핵심 지표": k in key,
                "구간": EVENT_KO[ev],
                "지표": k,
                "단위": DEFS[k][1],
                "정의/부호": DEFS[k][2],
                "사용자 값": round(float(v), 2),
                "프로 중앙값": round(float(med), 2),
                "프로 p10": round(float(p10), 2),
                "프로 p25": round(float(p25), 2),
                "프로 p75": round(float(p75), 2),
                "프로 p90": round(float(p90), 2),
                "중앙값과의 차이": round(float(v - med), 2),
                "프로 내 백분위(%)": round(float((s < v).mean() * 100), 1),
                "편차 점수": round(float(abs(z)), 2),
                "등급": grade,
                "판정": verdict,
                "유리한 방향": GOOD_SIDE_TEXT.get((k, ev), "근거 없음 (프로 중심에 가까울수록 좋음)"),
                "신뢰도": ("낮음: " + "; ".join(note)) if note else "보통",
            })
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    df["_ev"] = df["구간"].map({v: EVENT_ORDER[k] for k, v in EVENT_KO.items()})
    df["_ev"] = df["_ev"].where(df["핵심 지표"], 9)
    df = df.sort_values(["핵심 지표", "_ev", "편차 점수"], ascending=[False, True, False], ignore_index=True)
    return df.drop(columns="_ev")
