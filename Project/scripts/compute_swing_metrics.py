"""
GolfDB Top / Impact 자세의 각도·상대거리 지표 계산 + 뷰 x 이벤트별 분포.

입력 : output/golfdb_stats/swing_level.csv (analyze_golfdb_keypoints.py 출력, 뷰 라벨 수정·제외 플래그 포함)
대상 : exclude == False (왼손잡이 선수 제외), 성별 구분 없음
관절 : 12개 (어깨/팔꿈치/손목/골반/무릎/발목), conf < 0.5 인 관절이 들어간 지표는 NaN

좌표계 (오른손잡이 기준, lead = 왼쪽, trail = 오른쪽)
  - 160x160 크롭 영상의 픽셀 좌표 사용 (letterbox 라 가로세로 비율 보존 → 각도 왜곡 없음)
  - y 는 위쪽이 + 가 되도록 반전
  - 거리 지표는 몸통 길이(어깨 중심 ~ 골반 중심)로 나눔. 정면 Top 에서 어깨너비는 회전 때문에
    줄어들어 기준으로 부적합하므로 몸통 길이를 공통 스케일로 사용
  - 좌우 이동 기준점 = 양 발목 중심 (스윙 중 거의 고정)
  - face-on       : 화면 오른쪽(+x) = 타깃 방향
  - down-the-line : 화면 오른쪽(+x) = 공(골퍼가 바라보는) 방향

출력 (output/golfdb_metrics/)
  metrics_swing.csv        스윙 x 이벤트별 지표 (wide) + Top→Impact 변화량(event='delta')
  metrics_distribution.csv 뷰 x 이벤트 x 지표별 분포 요약 (분위수, 평균, 표준편차, 왜도, 선수 균형 중앙값 등)
  metric_definitions.csv   지표 정의 (계산식, 부호 의미, 단위)
  hist_{view}.png          지표별 히스토그램 (Top / Impact 겹침, 분위수 표시)
  hist_{view}_delta.png    Top→Impact 변화량 히스토그램
  corr_{view}_{event}.png  지표 간 상관 (Spearman)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SRC = "output/golfdb_stats/swing_level.csv"
OUT = "output/golfdb_metrics"
LOW_CONF = 0.5
VIEWS = ["face-on", "down-the-line"]
EVENTS = ["Top", "Impact"]

JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]

# ── 지표 정의 ────────────────────────────────────────────────────────────────
# name: (view, 단위, 설명/부호)
DEFS = {
    # 공통
    "lead_arm_angle":   ("both", "deg", "왼어깨-왼팔꿈치-왼손목 사이 각. 180 = 완전히 펴짐"),
    "trail_arm_angle":  ("both", "deg", "오른어깨-오른팔꿈치-오른손목 사이 각. 180 = 완전히 펴짐"),
    "lead_knee_angle":  ("both", "deg", "왼골반-왼무릎-왼발목 사이 각. 180 = 완전히 펴짐"),
    "trail_knee_angle": ("both", "deg", "오른골반-오른무릎-오른발목 사이 각. 180 = 완전히 펴짐"),
    "hand_height":      ("both", "torso", "양손목 중심 y - 어깨 중심 y. + = 손이 어깨보다 위"),
    "trail_elbow_height": ("both", "torso", "오른팔꿈치 y - 오른어깨 y. + = 팔꿈치가 어깨보다 위"),
    # 정면
    "shoulder_tilt":    ("face-on", "deg", "오른어깨→왼어깨 선의 수평 대비 각. + = 왼(리드)어깨가 더 높음"),
    "hip_tilt":         ("face-on", "deg", "오른골반→왼골반 선의 수평 대비 각. + = 왼(리드)골반이 더 높음"),
    "spine_side_tilt":  ("face-on", "deg", "골반중심→어깨중심 선의 수직 대비 각. + = 상체가 타깃 반대(트레일)쪽으로 기울어짐"),
    "stance_width":     ("face-on", "torso", "양 발목 사이 거리"),
    "hip_shift":        ("face-on", "torso", "골반중심 x - 발목중심 x. + = 타깃 쪽, - = 타깃 반대쪽(스웨이)"),
    "shoulder_shift":   ("face-on", "torso", "어깨중심 x - 발목중심 x. + = 타깃 쪽 (상체 좌우 이동)"),
    "lead_knee_valgus": ("face-on", "deg", "왼골반-왼무릎-왼발목의 180° 대비 꺾인 각(정면 무릎 정렬, FPPA 근사). "
                                           "+ = 무릎이 골반-발목 선보다 안쪽(트레일 쪽)으로 = 외반(valgus), - = 내반(varus)"),
    "hand_lead":        ("face-on", "torso", "양손목 중심 x - 골반중심 x. + = 손이 타깃 쪽 (Impact 핸드퍼스트)"),
    "shoulder_width":   ("face-on", "torso", "화면상 어깨너비. 어깨가 많이 돌수록 작아짐 (회전량 근사)"),
    "hip_width":        ("face-on", "torso", "화면상 골반너비. 골반이 많이 돌수록 작아짐 (회전량 근사)"),
    "shoulder_hip_width_ratio": ("face-on", "ratio", "어깨너비 / 골반너비. 어깨가 골반보다 더 돌수록 작아짐 (X-factor 근사)"),
    # 측면
    "spine_forward_tilt": ("down-the-line", "deg", "골반중심→어깨중심 선의 수직 대비 각. + = 공 쪽으로 숙임"),
    "hip_hinge_angle":  ("down-the-line", "deg", "어깨중심-골반중심-무릎중심 사이 각. 작을수록 많이 숙임"),
    "hip_depth":        ("down-the-line", "torso", "골반중심 x - 발목중심 x. + = 골반이 공 쪽으로 나옴 (얼리 익스텐션 방향)"),
    "shoulder_depth":   ("down-the-line", "torso", "어깨중심 x - 발목중심 x. + = 공 쪽"),
    "hand_depth":       ("down-the-line", "torso", "양손목 중심 x - 골반중심 x. + = 손이 몸에서 공 쪽으로 떨어진 거리"),
}
# 정면에서는 무릎 '굽힘'보다 좌우 휨이 보이므로 각도 해석에 주의 (정의는 동일)


# 육안 확인 결과 신뢰하기 어려운 (view, event, metric). delta 는 Top/Impact 어느 쪽이든 걸리면 해당.
CAUTION = {
    ("face-on", "Top", "lead_arm_angle"):
        "정면 Top: 팔이 머리 옆 수 픽셀에 모여 있고 리드 암이 카메라 쪽으로 단축(foreshortening) → 2D 각도 무의미",
    ("face-on", "Top", "trail_arm_angle"): "정면 Top: 위와 같은 이유",
    ("down-the-line", "Impact", "lead_arm_angle"):
        "측면 Impact: 왼팔이 몸에 가려 약 28%가 마스킹 → 보이는 스윙만 남아 편향 가능",
    ("face-on", "Top", "shoulder_hip_width_ratio"):
        "골반너비가 작을 때 비율이 폭주 (std 큼) → 평균 대신 중앙값/분위수만 사용",
    ("face-on", "Impact", "shoulder_hip_width_ratio"): "중앙값/분위수만 사용",
}


def caution_note(view, ev, metric):
    if ev == "delta":
        notes = [CAUTION.get((view, e, metric)) for e in EVENTS]
        notes = [n for n in notes if n]
        return " / ".join(notes)
    return CAUTION.get((view, ev, metric), "")


def P(w, j):
    """관절 좌표 (N,2), y 위쪽 +. conf 낮으면 NaN."""
    x = w[f"{j}_x"].to_numpy(float).copy()
    y = -w[f"{j}_y"].to_numpy(float).copy()
    bad = w[f"{j}_c"].to_numpy(float) < LOW_CONF
    x[bad] = np.nan
    y[bad] = np.nan
    return np.stack([x, y], 1)


def mid(a, b):
    return (a + b) / 2


def norm(v):
    return np.hypot(v[:, 0], v[:, 1])


def angle_at(a, b, c):
    """b 에서의 a-b-c 사이 각 (deg)."""
    u, v = a - b, c - b
    cos = (u * v).sum(1) / (norm(u) * norm(v))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def line_angle_from_horizontal(a, b):
    """a→b 벡터의 수평 대비 각 (deg). + = b 가 더 높음."""
    d = b - a
    return np.degrees(np.arctan2(d[:, 1], np.abs(d[:, 0])))


def compute(w):
    J = {j: P(w, j) for j in JOINTS}
    sh_c = mid(J["l_shoulder"], J["r_shoulder"])
    hip_c = mid(J["l_hip"], J["r_hip"])
    knee_c = mid(J["l_knee"], J["r_knee"])
    ank_c = mid(J["l_ankle"], J["r_ankle"])
    wr_c = mid(J["l_wrist"], J["r_wrist"])
    torso = norm(sh_c - hip_c)
    spine = sh_c - hip_c

    m = {}
    m["lead_arm_angle"] = angle_at(J["l_shoulder"], J["l_elbow"], J["l_wrist"])
    m["trail_arm_angle"] = angle_at(J["r_shoulder"], J["r_elbow"], J["r_wrist"])
    m["lead_knee_angle"] = angle_at(J["l_hip"], J["l_knee"], J["l_ankle"])
    m["trail_knee_angle"] = angle_at(J["r_hip"], J["r_knee"], J["r_ankle"])
    m["hand_height"] = (wr_c[:, 1] - sh_c[:, 1]) / torso
    m["trail_elbow_height"] = (J["r_elbow"][:, 1] - J["r_shoulder"][:, 1]) / torso
    # 정면
    m["shoulder_tilt"] = line_angle_from_horizontal(J["r_shoulder"], J["l_shoulder"])
    m["hip_tilt"] = line_angle_from_horizontal(J["r_hip"], J["l_hip"])
    m["spine_side_tilt"] = np.degrees(np.arctan2(-spine[:, 0], spine[:, 1]))
    m["stance_width"] = norm(J["l_ankle"] - J["r_ankle"]) / torso
    m["hip_shift"] = (hip_c[:, 0] - ank_c[:, 0]) / torso
    m["shoulder_shift"] = (sh_c[:, 0] - ank_c[:, 0]) / torso
    m["hand_lead"] = (wr_c[:, 0] - hip_c[:, 0]) / torso
    # 리드 무릎 외반: 골반→발목 직선에서 무릎이 어느 쪽으로 벗어났는지로 부호 결정.
    # 리드(왼)다리는 타깃(+x) 쪽이므로 무릎이 -x(몸 안쪽)로 벗어나면 외반(+).
    h, k, a = J["l_hip"], J["l_knee"], J["l_ankle"]
    t = (k[:, 1] - h[:, 1]) / (a[:, 1] - h[:, 1])
    off = k[:, 0] - (h[:, 0] + t * (a[:, 0] - h[:, 0]))
    m["lead_knee_valgus"] = -np.sign(off) * (180 - angle_at(h, k, a))
    m["shoulder_width"] = norm(J["l_shoulder"] - J["r_shoulder"]) / torso
    m["hip_width"] = norm(J["l_hip"] - J["r_hip"]) / torso
    m["shoulder_hip_width_ratio"] = m["shoulder_width"] / m["hip_width"]
    # 측면
    m["spine_forward_tilt"] = np.degrees(np.arctan2(spine[:, 0], spine[:, 1]))
    m["hip_hinge_angle"] = angle_at(sh_c, hip_c, knee_c)
    m["hip_depth"] = (hip_c[:, 0] - ank_c[:, 0]) / torso
    m["shoulder_depth"] = (sh_c[:, 0] - ank_c[:, 0]) / torso
    m["hand_depth"] = (wr_c[:, 0] - hip_c[:, 0]) / torso

    out = w[["id", "player", "view", "slow", "event", "review_flag"]].copy()
    for k, v in m.items():
        out[k] = v
    out["torso_px"] = torso
    # 뷰에 맞지 않는 지표는 NaN
    for k, (v, _, _) in DEFS.items():
        if v != "both":
            out.loc[out["view"] != v, k] = np.nan
    return out


def add_delta(mw):
    """Top→Impact 변화량 (Impact - Top), event='delta'."""
    cols = list(DEFS)
    t = mw[mw.event == "Top"].set_index("id")
    i = mw[mw.event == "Impact"].set_index("id")
    d = i[cols] - t.loc[i.index, cols]
    d = pd.concat([i[["player", "view", "slow", "review_flag"]], d], axis=1).reset_index()
    d["event"] = "delta"
    return pd.concat([mw, d[mw.columns.drop("torso_px")]], ignore_index=True)


def metrics_for(view):
    return [k for k, (v, _, _) in DEFS.items() if v in (view, "both")]


def distribution(mw):
    recs = []
    for view in VIEWS:
        for ev in EVENTS + ["delta"]:
            g = mw[(mw["view"] == view) & (mw.event == ev)]
            for k in metrics_for(view):
                s = g[k].dropna()
                if len(s) < 5:
                    continue
                q = s.quantile([0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95])
                pm = g.groupby("player")[k].median().dropna()
                recs.append(dict(
                    view=view, event=ev, metric=k, unit=DEFS[k][1],
                    n=len(s), n_missing=int(g[k].isna().sum()), n_player=g.loc[s.index, "player"].nunique(),
                    mean=s.mean(), std=s.std(), min=s.min(),
                    p05=q[0.05], p10=q[0.10], p25=q[0.25], median=q[0.5],
                    p75=q[0.75], p90=q[0.90], p95=q[0.95], max=s.max(),
                    iqr=q[0.75] - q[0.25], skew=stats.skew(s), median_player_bal=pm.median(),
                    caution=caution_note(view, ev, k),
                ))
    return pd.DataFrame(recs)


def plot_hist(mw, dist, view, events, path, colors):
    ms = metrics_for(view)
    ncol = 4
    nrow = int(np.ceil(len(ms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow))
    axes = axes.ravel()
    for ax, k in zip(axes, ms):
        allv = mw[(mw["view"] == view) & mw.event.isin(events)][k].dropna()
        lo, hi = allv.quantile([0.005, 0.995])
        bins = np.linspace(lo, hi, 40)
        for ev in events:
            s = mw[(mw["view"] == view) & (mw.event == ev)][k].dropna()
            ax.hist(s.clip(lo, hi), bins=bins, alpha=0.45, color=colors[ev], label=f"{ev} (n={len(s)})")
            d = dist[(dist["view"] == view) & (dist.event == ev) & (dist.metric == k)]
            if len(d):
                d = d.iloc[0]
                ax.axvline(d["median"], color=colors[ev], lw=2)
                for qn in ("p10", "p90"):
                    ax.axvline(d[qn], color=colors[ev], lw=1, ls="--")
        if events == ["delta"]:
            ax.axvline(0, color="black", lw=0.8)
        warn = any(caution_note(view, ev, k) for ev in events)
        ax.set_title(f"{'(!) ' if warn else ''}{k} [{DEFS[k][1]}]", fontsize=10,
                     color="#c53030" if warn else "black")
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=8)
    for ax in axes[len(ms):]:
        ax.axis("off")
    title = "Top→Impact change (Impact − Top)" if events == ["delta"] else "Top vs Impact"
    fig.suptitle(f"GolfDB {view}: {title}  (solid = median, dashed = p10 / p90)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_corr(mw, view, ev, path):
    ms = metrics_for(view)
    g = mw[(mw["view"] == view) & (mw.event == ev)][ms]
    c = g.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(0.55 * len(ms) + 2, 0.55 * len(ms) + 1.5))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=8)
    for i in range(len(ms)):
        for j in range(len(ms)):
            if abs(c.iloc[i, j]) >= 0.4 and i != j:
                ax.text(j, i, f"{c.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(f"{view} / {ev}: Spearman correlation (|r|>=0.4 labeled)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    w = pd.read_csv(SRC)
    w = w[~w.exclude].reset_index(drop=True)
    print(f"대상: {w.id.nunique()}개 스윙 ({w.drop_duplicates('id')['view'].value_counts().to_dict()})")

    mw = add_delta(compute(w))
    mw.to_csv(f"{OUT}/metrics_swing.csv", index=False)
    pd.DataFrame([dict(metric=k, view=v, unit=u, definition=d) for k, (v, u, d) in DEFS.items()]) \
        .to_csv(f"{OUT}/metric_definitions.csv", index=False)

    dist = distribution(mw)
    dist.to_csv(f"{OUT}/metrics_distribution.csv", index=False)

    colors = {"Top": "#805ad5", "Impact": "#dd6b20", "delta": "#2c7a7b"}
    for view in VIEWS:
        plot_hist(mw, dist, view, EVENTS, f"{OUT}/hist_{view}.png", colors)
        plot_hist(mw, dist, view, ["delta"], f"{OUT}/hist_{view}_delta.png", colors)
        for ev in EVENTS:
            plot_corr(mw, view, ev, f"{OUT}/corr_{view}_{ev}.png")

    pd.set_option("display.width", 220)
    cols = ["n", "p10", "p25", "median", "p75", "p90", "std"]
    for view in VIEWS:
        for ev in EVENTS + ["delta"]:
            d = dist[(dist["view"] == view) & (dist.event == ev)].set_index("metric")[cols]
            print(f"\n== {view} / {ev}")
            print(d.round(2).to_string())


if __name__ == "__main__":
    main()
