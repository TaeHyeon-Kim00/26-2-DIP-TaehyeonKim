"""
실행 파일: 스윙 영상 1개 → 자세 분석 → LLM 코칭 피드백.

  Video → preprocess.py (160x160 전처리)
        → model.py     (GSPNet 으로 Top / Impact 프레임, YOLO-Pose 로 관절 좌표)
        → calculate.py (관절 지표 계산 + GolfDB 프로 통계와 비교)
        → llm_generate.py (Gemini 로 피드백 생성)

Usage (프로젝트 루트에서, golfdb env):
  python main.py swing.mp4 --view face-on
  python main.py swing.mp4 --view down-the-line --device cuda:1
  python main.py swing.mp4 --view face-on --no-llm        # LLM 호출 없이 비교표·프롬프트까지만

출력 (--out, 기본 output/runs/<영상이름>/)
  events.json        8개 이벤트 예측 프레임·확률, 전처리 정보
  keypoints.csv      Top / Impact 관절 좌표 (원본 해상도 픽셀)
  {Top,Impact}.jpg   해당 프레임 + 골퍼 관절 (골퍼를 제대로 골랐는지 확인용)
  metrics.csv        관절 지표 (Top, Impact, Top→Impact 변화량)
  comparison.csv     GolfDB 프로 분포 비교표 (전체 지표. LLM 에는 핵심 지표 행만 보냄, 신뢰도 열 포함)
  {지표}_{Top,Impact}.jpg  핵심 지표를 그린 프레임 (visualize.draw_metric)
  prompt.txt         LLM 에 보낸 프롬프트
  feedback.json      LLM 응답 (종합 판단: 총평 · 잘 된 점 · 개선할 점, 지표별 설명 · 코치 조언, 신뢰도 안내)
  feedback.md        종합 판단 → 세부 분석(지표 설명 + Top/Impact 그림 + 분포 + AI 설명 · 코치 조언) (--no-llm 이면 AI 없이)
"""

import argparse
import json
import os
import sys

import cv2
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from calculate import EVENT_KO, compare_to_golfdb, compute_metrics, metric_sections  # noqa: E402
from llm_generate import build_prompt, generate, to_markdown  # noqa: E402
from model import DEFAULT_MODEL, load_models  # noqa: E402
from preprocess import preprocess_video  # noqa: E402
from distribution import draw_distribution  # noqa: E402
from visualize import draw_metric  # noqa: E402

BONES = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
         ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
         ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")]


def draw_skeleton(img, kp, title):
    img = img.copy()
    J = kp["joints"]
    for a, b in BONES:
        if min(J[a][2], J[b][2]) >= 0.5:
            cv2.line(img, (int(J[a][0]), int(J[a][1])), (int(J[b][0]), int(J[b][1])), (255, 255, 255), 2, cv2.LINE_AA)
    for j, (x, y, c) in J.items():
        col = (0, 0, 255) if j.startswith("l_") else (255, 128, 0) if j.startswith("r_") else (0, 255, 0)
        cv2.circle(img, (int(x), int(y)), 4, col if c >= 0.5 else (128, 128, 128), -1, cv2.LINE_AA)
    x0, y0, x1, y1 = map(int, kp["box"])
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 1)
    cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return img


# 분석 단계 (앱 진행 표시용). run(progress=콜백) 이면 각 단계 시작 때 progress(key) 호출
STEPS = [("frames", "영상 프레임 추출"), ("events", "Top · Impact 자세 검출 (GSPNet)"),
         ("metrics", "자세 지표 계산 · 프로와 비교"), ("draw", "결과 그림 그리기"), ("llm", "AI 코칭 작성 (Gemini)")]


def run(video, view, model, out_dir, use_llm=True, test_mode=False, progress=None, llm_model=None):
    step = progress or (lambda key: None)
    os.makedirs(out_dir, exist_ok=True)

    # 1. 전처리
    step("frames")
    frames, info = preprocess_video(video)
    for w in info["warnings"]:
        print("  [경고]", w)

    # 2. Top / Impact 프레임 + 관절
    step("events")
    ext = model.extract(frames, video)
    ev = ext["events"]
    print("  이벤트 프레임:", {e: ev["frames"][e] for e in ("Top", "Impact")},
          " 확률:", {e: round(ev["conf"][e], 2) for e in ("Top", "Impact")})
    rows = []
    for e, kp in ext["keypoints"].items():
        if kp is None:
            print(f"  [경고] {e} 프레임에서 사람을 찾지 못함")
            continue
        if kp.get("held"):
            print(f"  [경고] {e} 프레임에서 사람을 찾지 못해 직전 프레임 관절을 사용함 (자세 값이 부정확할 수 있음)")
        cv2.imwrite(f"{out_dir}/{e}.jpg", draw_skeleton(ext["images"][e], kp, f"{e} #{kp['frame']}"))
        rows += [dict(event=e, frame=kp["frame"], joint=j, x=x, y=y, conf=c) for j, (x, y, c) in kp["joints"].items()]
    pd.DataFrame(rows).to_csv(f"{out_dir}/keypoints.csv", index=False)

    # 3. 지표 계산 + GolfDB 비교
    step("metrics")
    metrics = compute_metrics(ext["keypoints"], view)
    metrics.to_csv(f"{out_dir}/metrics.csv", index=False)
    cmp_df = compare_to_golfdb(metrics, ext["keypoints"])
    cmp_df.to_csv(f"{out_dir}/comparison.csv", index=False)

    with open(f"{out_dir}/events.json", "w") as f:
        json.dump(dict(video=os.path.abspath(video), view=view, model=model.gspnet.name,
                       preprocess=info, frames=ev["frames"], conf=ev["conf"],
                       keypoint_source="GSPNet 내부 YOLO11x-pose (160x160 입력, 좌표는 원본 해상도로 변환)",
                       keypoint_held={e: (k or {}).get("held") for e, k in ext["keypoints"].items()}),
                  f, ensure_ascii=False, indent=2)

    pd.set_option("display.width", 200)
    cols = ["구간", "지표", "사용자 값", "프로 중앙값", "프로 p10", "프로 p90", "프로 내 백분위(%)", "등급", "판정", "신뢰도"]
    print(cmp_df[cmp_df["핵심 지표"]].reindex(columns=cols).to_string())

    # 4. 지표별 그림 (Top / Impact 프레임 위에)
    step("draw")
    metric_images = draw_metric_images(ext, cmp_df, view, out_dir)

    # 5. LLM
    prompt = build_prompt(cmp_df, view, test_mode=test_mode)
    with open(f"{out_dir}/prompt.txt", "w") as f:
        f.write(prompt)
    feedback, llm_error = None, None
    if use_llm:
        step("llm")
        try:  # Gemini 과부하(503)·할당량(429) 등으로 실패해도 분석 결과는 그대로 돌려줌
            feedback = generate(prompt, model=llm_model)  # None 이면 llm_generate.DEFAULT_MODEL
            with open(f"{out_dir}/feedback.json", "w") as f:
                json.dump(feedback, f, ensure_ascii=False, indent=2)
        except Exception as e:
            llm_error = str(e)
            print(f"  [LLM] AI 피드백 생성 실패: {llm_error}")
    report = to_markdown(feedback, view, metric_images)
    with open(f"{out_dir}/feedback.md", "w") as f:
        f.write(report)
    print("\n" + report)
    print(f"\n저장: {out_dir}/")
    return dict(events=ev, keypoints=ext["keypoints"], metrics=metrics, comparison=cmp_df,
                prompt=prompt, feedback=feedback, llm_error=llm_error, metric_images=metric_images, report=report)


def draw_metric_images(ext, cmp_df, view, out_dir):
    """핵심 지표마다 Top / Impact 프레임에 지표를 그려 저장 → {(지표, 구간): 파일명}.
    프로 분포 그림은 {(지표, "dist"): 파일명}."""
    out = {}
    for k, evs in metric_sections(view):
        if draw_distribution(k, cmp_df, view, f"{out_dir}/{k}_dist.png"):
            out[(k, "dist")] = f"{k}_dist.png"
        for e in ("Top", "Impact"):
            kp = ext["keypoints"].get(e)
            if e not in evs or kp is None:
                continue
            r = cmp_df[(cmp_df["지표"] == k) & (cmp_df["구간"] == EVENT_KO[e])]
            row = None if r.empty else {c: (None if pd.isna(v) else v) for c, v in r.iloc[0].items()}
            name = f"{k}_{e}.jpg"
            cv2.imwrite(f"{out_dir}/{name}", draw_metric(ext["images"][e], kp, k, row, e))
            out[(k, e)] = name
    return out


def main():
    ap = argparse.ArgumentParser(description="골프 스윙 영상 → 자세 분석 → LLM 피드백")
    ap.add_argument("video")
    ap.add_argument("--view", required=True, choices=["face-on", "down-the-line"], help="촬영 방향 (정면 / 측면). 자동 판별하지 않음 — 앱에서도 사용자가 선택")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="GSPNet 모델 (model.py 참고)")
    ap.add_argument("--device", default=None, help="예: cuda:0, cpu")
    ap.add_argument("--no-llm", action="store_true", help="LLM 호출 없이 비교표·프롬프트까지만")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    video = os.path.abspath(args.video)
    out = args.out or os.path.join(ROOT, "output", "runs", os.path.splitext(os.path.basename(video))[0])

    model = load_models(args.model, args.device)
    run(video, args.view, model, out, use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
