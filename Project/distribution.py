"""
핵심 지표마다 GolfDB 프로 분포 히스토그램 + 사용자 값 위치를 그림 (지표별 섹션 출력용).

  draw_distribution(metric, cmp_df, view, path)
    구간(Top / Impact / 변화량)마다 한 줄씩.
    곡선 = GolfDB 프로 스윙 분포 (커널 밀도 추정), 곡선 아래 색 = 그 값이면 받을 등급 (calculate.grade_value 그대로,
           유리한 방향이 있으면 좌우 비대칭)
    파란 점선 = 프로 중앙값, 굵은 세로선 = 사용자 값 (색 = 사용자 등급, 신뢰도 낮음이면 회색)
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from calculate import DEFS, EVENT_KO, GOLFDB_METRICS, GOOD_SIDE, METRIC_INFO, grade_value, metric_sections  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
try:
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
except (OSError, RuntimeError):
    pass
plt.rcParams["axes.unicode_minus"] = False

# visualize.py 와 같은 색 (RGB)
GRADE_RGB = {"좋음": "#3cc850", "주의": "#ffd700", "교정 필요": "#ff8c28"}
GRAY, BLUE = "#a0a0a0", "#3caaff"
UNIT_KO = {"deg": "°", "torso": " (몸통 길이 비율)"}

_ref_cache = {}


def _ref(path):
    if path not in _ref_cache:
        _ref_cache[path] = pd.read_csv(path)
    return _ref_cache[path]


def draw_distribution(metric, cmp_df, view, path, ref_path=GOLFDB_METRICS):
    """metric 의 핵심 구간마다 프로 분포 + 사용자 값 → PNG 저장. 그릴 구간이 없으면 None."""
    evs = dict(metric_sections(view))[metric]
    ref = _ref(ref_path)
    unit = DEFS[metric][1]
    rows = []
    for ev in evs:
        s = ref[(ref["view"] == view) & (ref.event == ev)][metric].dropna()
        if len(s) < 20:
            continue
        r = cmp_df[(cmp_df["지표"] == metric) & (cmp_df["구간"] == EVENT_KO[ev])]
        rows.append((ev, s, None if r.empty else r.iloc[0]))
    if not rows:
        return None

    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 1.45 * len(rows) + 0.35), squeeze=False)
    for ax, (ev, s, r) in zip(axes[:, 0], rows):
        p = s.quantile([0.01, 0.10, 0.25, 0.5, 0.75, 0.90, 0.99]).to_numpy()
        lo, hi = p[0], p[6]
        v = None if r is None or pd.isna(r.get("사용자 값")) else float(r["사용자 값"])
        if v is not None:
            pad = 0.05 * (hi - lo)
            lo, hi = min(lo, v - pad), max(hi, v + pad)
        x = np.linspace(lo, hi, 600)
        y = gaussian_kde(s.to_numpy())(x)
        good = GOOD_SIDE.get((metric, ev))
        grades = np.array([grade_value(c, p[1], p[2], p[4], p[5], good)[0] for c in x])
        for g, col in GRADE_RGB.items():
            m = grades == g
            m = m | np.r_[m[1:], False] | np.r_[False, m[:-1]]  # 구간 경계에 틈이 안 생기게 한 칸씩 겹침
            ax.fill_between(x, y, where=m, color=col, alpha=0.55, linewidth=0)
        ax.plot(x, y, color="#555555", lw=1.2)
        cnt = y
        ax.axvline(p[3], color=BLUE, ls="--", lw=1.5)

        if v is None:
            label = "측정 불가"
        else:
            low = str(r.get("신뢰도", "")).startswith("낮음")
            grade = r.get("등급")
            col = GRAY if low else GRADE_RGB.get(grade, GRAY)
            ax.axvline(v, color=col, lw=3.5)
            ax.axvline(v, color="black", lw=0.8)
            ax.annotate("▼", (v, cnt.max() * 1.02), ha="center", va="bottom", color=col, fontsize=11,
                        annotation_clip=False)
            unit_s = "°" if unit == "deg" else ""
            label = (f"사용자 {v:.2f}{unit_s} · 프로 중 하위 {r['프로 내 백분위(%)']:.0f}% · "
                     + ("신뢰도 낮음" if low else grade))
        ax.set_title(f"{EVENT_KO[ev]}   {label}", loc="left", fontsize=10.5)
        ax.set_yticks([])
        ax.set_ylim(0, cnt.max() * 1.3)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.5)
    n = len(rows[0][1])
    axes[-1, 0].set_xlabel(f"{METRIC_INFO[metric][0]}({metric}){UNIT_KO.get(unit, '')}   ·   곡선 = GolfDB 프로 스윙 {n}개",
                           fontsize=9.5)
    fig.tight_layout()  # 범례는 결과 맨 위 안내(calculate.RESULT_GUIDE)에 한 번만
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
