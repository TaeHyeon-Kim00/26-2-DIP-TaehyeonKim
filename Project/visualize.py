"""
핵심 지표를 Top / Impact 프레임 위에 그림 (지표별 섹션 출력용).

  draw_metric(img, kp, metric, value, row) → 골퍼 주변을 잘라낸 BGR 이미지
    spine_side_tilt / spine_forward_tilt : 골반중심→어깨중심 선 + 수직 기준선 + 각도 호
    hip_shift / hip_depth                : 발목중심 수직선(기준) ↔ 골반중심 수직선, 그 사이 화살표
    lead_knee_angle                      : 왼골반-왼무릎-왼발목 + 무릎 각도 호
    lead_knee_valgus                     : 왼골반→왼발목 기준 점선 + 실제 골반-무릎-발목, 무릎 어긋남 화살표
  색: 사용자 = 등급(calculate.grade_value) 초록 좋음 / 노랑 주의 / 주황 교정 필요 / 회색(신뢰도 낮음, 측정 불가)
      프로 = 파랑. 진한 영역 = 프로 p25~p75, 연한 영역 = p10~p90, 파란 점선 = 프로 중앙값 (사용자 관절 위치를 기준으로 그 값일 때의 모습)
  글자는 영문·숫자만 (cv2 는 한글을 못 그림. 한글 설명은 앱/마크다운 쪽에서)
"""

import math

import cv2
import numpy as np

GREEN, ORANGE, GRAY, WHITE, BLUE = (80, 200, 60), (40, 140, 255), (160, 160, 160), (255, 255, 255), (255, 170, 60)
YELLOW = (0, 215, 255)
GRADE_COLOR = {"좋음": GREEN, "주의": YELLOW, "교정 필요": ORANGE}
UNIT = {"deg": "deg", "torso": "torso"}


def _mid(J, a, b):
    return np.array([(J[a][0] + J[b][0]) / 2, (J[a][1] + J[b][1]) / 2])


def _p(J, j):
    return np.array(J[j][:2])


def _pt(v):
    return int(round(v[0])), int(round(v[1]))


def _dashed(img, a, b, col, t, dash=10):
    a, b = np.array(a, float), np.array(b, float)
    n = max(int(np.linalg.norm(b - a) / dash), 1)
    for i in range(0, n, 2):
        cv2.line(img, _pt(a + (b - a) * i / n), _pt(a + (b - a) * min(i + 1, n) / n), col, t, cv2.LINE_AA)


def _arc(img, c, v1, v2, r, col, t):
    """c 에서 v1 방향 → v2 방향 사이 작은 쪽 호."""
    a1, a2 = math.degrees(math.atan2(v1[1], v1[0])), math.degrees(math.atan2(v2[1], v2[0]))
    d = (a2 - a1 + 540) % 360 - 180
    cv2.ellipse(img, _pt(c), (int(r), int(r)), 0, a1, a1 + d, col, t, cv2.LINE_AA)


def _color(row):
    if row is None or row.get("사용자 값") is None or str(row.get("신뢰도", "")).startswith("낮음"):
        return GRAY
    return GRADE_COLOR.get(row.get("등급"), GRAY)


def _label(img, lines, col, s):
    y = int(28 * s)
    for i, txt in enumerate(lines):
        fs = (0.75 if i == 0 else 0.55) * s
        (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.rectangle(img, (6, y - h - 6), (14 + w, y + 6), (30, 30, 30), -1)
        cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    col if i == 0 else BLUE if txt.startswith("pro") else WHITE,
                    max(1, int(2 * s)), cv2.LINE_AA)
        y += int(h + 16 * s)


def _num(row, key):
    v = None if row is None else row.get(key)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _rot(v, deg):
    r = math.radians(deg)
    return np.array([v[0] * math.cos(r) - v[1] * math.sin(r), v[0] * math.sin(r) + v[1] * math.cos(r)])


def _blend(img, overlay, alpha=0.35):
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)


def _sector(img, c, v1, v2, r, col, alpha=0.35):
    """c 에서 v1 → v2 사이 작은 쪽 부채꼴을 반투명으로 채움."""
    ov = img.copy()
    a1, a2 = math.degrees(math.atan2(v1[1], v1[0])), math.degrees(math.atan2(v2[1], v2[0]))
    d = (a2 - a1 + 540) % 360 - 180
    cv2.ellipse(ov, _pt(c), (int(r), int(r)), 0, a1, a1 + d, col, -1, cv2.LINE_AA)
    _blend(img, ov, alpha)


def _pro_overlay(img, metric, g, row):
    """프로 분포를 파란색으로: p10~p90 = 반투명 영역, 중앙값 = 점선. g = 사용자 관절 기하 (draw_metric 에서 계산)."""
    med, p10, p90 = _num(row, "프로 중앙값"), _num(row, "프로 p10"), _num(row, "프로 p90")
    p25, p75 = _num(row, "프로 p25"), _num(row, "프로 p75")
    if med is None:
        return
    bands = [(lo, hi, a) for lo, hi, a in ((p10, p90, 0.2), (p25, p75, 0.45)) if lo is not None and hi is not None]
    hip, torso = g["hip"], g["torso"]
    if metric in ("spine_side_tilt", "spine_forward_tilt"):
        sx = -1 if metric == "spine_side_tilt" else 1  # side: + = 화면 왼쪽(트레일)으로, forward: + = 화면 오른쪽(공)으로
        dvec = lambda th: np.array([sx * math.sin(math.radians(th)), -math.cos(math.radians(th))])  # noqa: E731
        R = torso * 1.1
        for lo, hi, al in bands:
            _sector(img, hip, dvec(lo), dvec(hi), R, BLUE, al)
        _dashed(img, hip, hip + dvec(med) * R, BLUE, 3, dash=8)
    elif metric in ("hip_shift", "hip_depth"):
        top, bot, ax = g["top"], g["bot"], g["ank"][0]
        for lo, hi, al in bands:
            ov = img.copy()
            cv2.rectangle(ov, (int(ax + lo * torso), int(top)), (int(ax + hi * torso), int(bot)), BLUE, -1)
            _blend(img, ov, al)
        _dashed(img, (ax + med * torso, top), (ax + med * torso, bot), BLUE, 3, dash=8)
    elif metric == "lead_knee_angle":
        h, k, a = g["h"], g["k"], g["a"]
        u, v = h - k, a - k
        sgn = 1 if (u[0] * v[1] - u[1] * v[0]) >= 0 else -1  # 사용자 정강이가 허벅지에서 도는 방향
        un, L = u / max(np.linalg.norm(u), 1e-6), np.linalg.norm(v)
        for lo, hi, al in bands:
            _sector(img, k, _rot(un, sgn * lo), _rot(un, sgn * hi), L * 0.9, BLUE, al)
        _dashed(img, k, k + _rot(un, sgn * med) * L, BLUE, 3, dash=8)
    elif metric == "lead_knee_valgus":
        h, k, a, foot = g["h"], g["k"], g["a"], g["foot"]
        la, lb = np.linalg.norm(foot - h), np.linalg.norm(a - foot)

        def knee_at(val):  # + = 무릎이 기준선보다 화면 왼쪽(-x, 몸 안쪽)
            d = math.tan(math.radians(abs(val))) * la * lb / max(la + lb, 1e-6)
            return foot + np.array([-np.sign(val) * d, 0])
        for lo, hi, al in bands:
            ov = img.copy()
            k10, k90 = knee_at(lo), knee_at(hi)
            cv2.rectangle(ov, (int(min(k10[0], k90[0])), int(foot[1] - 10)),
                          (int(max(k10[0], k90[0])), int(foot[1] + 10)), BLUE, -1)
            _blend(img, ov, al + 0.15)
        km = knee_at(med)
        _dashed(img, h, km, BLUE, 3, dash=8)
        _dashed(img, km, a, BLUE, 3, dash=8)


FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"  # 한글 범례용 (cv2 는 한글 불가 → PIL)

# 범례: (기호, 색, 글자). 기호 = dash / line / arc / arrow / bdash(프로 중앙값) / band(프로 범위). 색 None = 사용자 색
_PRO = [("bdash", BLUE, "프로 중앙값"), ("band2", BLUE, "프로 중심 (p25~p75)"), ("band", BLUE, "프로 범위 (p10~p90)")]
_LEGEND_ANGLE = [("dash", WHITE, "수직 기준선"), ("line", None, "사용자 상체 (골반 → 어깨)")] + _PRO
_LEGEND_SHIFT = [("dash", WHITE, "발 중심 (두 발목 가운데)"), ("line", None, "사용자 골반 중심")] + _PRO
LEGEND = {
    "spine_side_tilt": _LEGEND_ANGLE,
    "spine_forward_tilt": _LEGEND_ANGLE,
    "hip_shift": _LEGEND_SHIFT,
    "hip_depth": _LEGEND_SHIFT,
    "lead_knee_angle": [("line", None, "사용자 다리 (골반 - 무릎 - 발목)"), ("arc", None, "무릎 각도")] + _PRO,
    "lead_knee_valgus": [("dash", WHITE, "기준선 (왼골반 → 왼발목)"), ("line", None, "사용자 다리")] + _PRO,
}


def _legend(metric, col, width, ui):
    """그림 아래에 붙일 범례 패널 (BGR)."""
    from PIL import Image, ImageDraw, ImageFont
    items = LEGEND.get(metric, [])
    fs, rh, pad, sw = int(15 * ui), int(22 * ui), int(10 * ui), int(36 * ui)  # 글자 크기, 줄 높이, 여백, 기호 폭
    cols = 1
    rows = (len(items) + cols - 1) // cols
    H = pad * 2 + rows * rh
    panel = np.full((H, width, 3), 30, np.uint8)
    cw = (width - pad) // cols
    texts = []
    for i, (kind, c, txt) in enumerate(items):
        c = col if c is None else c
        x, y = pad + (i % cols) * cw, pad + (i // cols) * rh + rh // 2
        a, b = (x, y), (x + sw, y)
        if kind == "dash":
            _dashed(panel, a, b, c, 2, dash=6)
        elif kind == "bdash":
            _dashed(panel, a, b, c, 3, dash=6)
        elif kind == "line":
            cv2.line(panel, a, b, c, 4, cv2.LINE_AA)
        elif kind == "arrow":
            cv2.arrowedLine(panel, a, b, c, 3, cv2.LINE_AA, tipLength=0.35)
        elif kind == "arc":
            cv2.ellipse(panel, (x + 4, y + rh // 3), (sw - 8, sw - 8), 0, -50, -10, c, 3, cv2.LINE_AA)
        elif kind in ("band", "band2"):
            for al in ((0.2, 0.45) if kind == "band2" else (0.2,)):
                ov = panel.copy()
                cv2.rectangle(ov, (x, y - rh // 3), (x + sw, y + rh // 3), c, -1)
                _blend(panel, ov, al)
        texts.append((x + sw + 8, y, txt))
    pil = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    d, font = ImageDraw.Draw(pil), ImageFont.truetype(FONT_PATH, fs, index=1)
    for tx, ty, txt in texts:
        d.text((tx, ty), txt, font=font, fill=(235, 235, 235), anchor="lm")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_metric(img, kp, metric, row=None, event="", out_h=480):
    """img: 원본 BGR, kp: model 의 관절 dict, row: comparison.csv 의 해당 (구간, 지표) 행 dict."""
    J = kp["joints"]
    x0, y0, x1, y1 = kp["box"]
    bh = max(y1 - y0, 1)
    pad = 0.18 * bh
    H, W = img.shape[:2]
    cx0, cy0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
    cx1, cy1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
    need = int(0.85 * (cy1 - cy0)) - (cx1 - cx0)  # 글자가 들어가게 가로를 세로의 0.85 배 이상으로
    if need > 0:
        cx0 = max(0, cx0 - need // 2)
        cx1 = min(W, cx0 + int(0.85 * (cy1 - cy0)))
    s = out_h / max(cy1 - cy0, 1)
    crop = cv2.resize(img[cy0:cy1, cx0:cx1], None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    crop = (crop * 0.75).astype(np.uint8)  # 선이 잘 보이게 살짝 어둡게
    J = {j: ((v[0] - cx0) * s, (v[1] - cy0) * s, v[2]) for j, v in J.items()}
    t, ui = 3, out_h / 480
    col = _color(row)

    sh, hip = _mid(J, "l_shoulder", "r_shoulder"), _mid(J, "l_hip", "r_hip")
    ank = _mid(J, "l_ankle", "r_ankle")
    torso = np.linalg.norm(sh - hip)
    h, k, a = _p(J, "l_hip"), _p(J, "l_knee"), _p(J, "l_ankle")
    tk = (k[1] - h[1]) / (a[1] - h[1]) if a[1] != h[1] else 0.5  # calculate 와 같은 방식: 무릎 높이의 기준선 점
    g = dict(hip=hip, torso=torso, ank=ank, h=h, k=k, a=a, foot=h + tk * (a - h),
             top=min(sh[1], hip[1]) - 10, bot=ank[1] + 10)
    _pro_overlay(crop, metric, g, row)

    if metric in ("spine_side_tilt", "spine_forward_tilt"):
        up = hip + np.array([0, -torso * 1.1])
        _dashed(crop, hip, up, WHITE, 2)
        cv2.line(crop, _pt(hip), _pt(hip + (sh - hip) * 1.1), col, t + 1, cv2.LINE_AA)
        _arc(crop, hip, up - hip, sh - hip, torso * 0.45, col, t)
        for p in (sh, hip):
            cv2.circle(crop, _pt(p), 6, col, -1, cv2.LINE_AA)
    elif metric in ("hip_shift", "hip_depth"):
        top, bot = min(sh[1], hip[1]) - 10, ank[1] + 10
        _dashed(crop, (ank[0], top), (ank[0], bot), WHITE, 2)
        cv2.line(crop, (int(hip[0]), int(top)), (int(hip[0]), int(bot)), col, t, cv2.LINE_AA)
        a, b = (int(ank[0]), int(hip[1])), (int(hip[0]), int(hip[1]))
        if abs(hip[0] - ank[0]) > 8:
            cv2.arrowedLine(crop, a, b, col, t, cv2.LINE_AA, tipLength=0.25)
        else:  # 너무 짧으면 머리 없이 선만 (OpenCV 5 는 tipLength=0 을 허용하지 않음)
            cv2.line(crop, a, b, col, t, cv2.LINE_AA)
        cv2.circle(crop, _pt(hip), 6, col, -1, cv2.LINE_AA)
        cv2.circle(crop, _pt(ank), 6, WHITE, -1, cv2.LINE_AA)
    elif metric == "lead_knee_angle":
        h, k, a = _p(J, "l_hip"), _p(J, "l_knee"), _p(J, "l_ankle")
        cv2.line(crop, _pt(h), _pt(k), col, t + 1, cv2.LINE_AA)
        cv2.line(crop, _pt(k), _pt(a), col, t + 1, cv2.LINE_AA)
        _arc(crop, k, h - k, a - k, min(np.linalg.norm(h - k), np.linalg.norm(a - k)) * 0.35, col, t)
        for p in (h, k, a):
            cv2.circle(crop, _pt(p), 6, col, -1, cv2.LINE_AA)
    elif metric == "lead_knee_valgus":
        h, k, a = _p(J, "l_hip"), _p(J, "l_knee"), _p(J, "l_ankle")
        _dashed(crop, h, a, WHITE, 2)
        cv2.line(crop, _pt(h), _pt(k), col, t + 1, cv2.LINE_AA)
        cv2.line(crop, _pt(k), _pt(a), col, t + 1, cv2.LINE_AA)
        foot = g["foot"]
        if np.linalg.norm(k - foot) > 4:
            cv2.arrowedLine(crop, _pt(foot), _pt(k), col, t, cv2.LINE_AA, tipLength=0.3)
        for p in (h, k, a):
            cv2.circle(crop, _pt(p), 6, col, -1, cv2.LINE_AA)

    lines = [f"{event} {metric}"]
    if row is not None and row.get("사용자 값") is not None:
        unit = UNIT.get(row.get("단위"), "")
        lines[0] = f"{event}: {row['사용자 값']:.2f} {unit}" if unit == "torso" else f"{event}: {row['사용자 값']:.1f} {unit}"
        if row.get("프로 p10") is not None and not (isinstance(row.get("프로 p10"), float) and math.isnan(row["프로 p10"])):
            lines.append(f"pro {row['프로 중앙값']}  ({row['프로 p10']} ~ {row['프로 p90']})")
        if str(row.get("신뢰도", "")).startswith("낮음"):
            lines.append("low reliability")
    else:
        lines.append("not measurable")
    _label(crop, lines, col, ui)
    if metric in LEGEND:
        crop = np.vstack([crop, _legend(metric, col, crop.shape[1], ui)])
    return crop
