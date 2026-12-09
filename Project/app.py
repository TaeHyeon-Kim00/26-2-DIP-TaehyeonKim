"""
Streamlit 앱: 스윙 영상 업로드 → main.run() 그대로 호출 → 결과 표시.

실행 (이 폴더에서):
  pip install -r requirements.txt
  streamlit run app.py
Streamlit Community Cloud: Main file path = Project/app.py, Secrets 에 GEMINI_API_KEY = "..." 
"""

import os
import shutil
import time

import streamlit as st

from calculate import METRIC_INFO, RESULT_GUIDE, md_escape as esc, metric_sections
from llm_generate import LLM_MODELS
from main import ROOT, STEPS, run
from model import DEFAULT_MODEL, load_models

st.set_page_config(page_title="Golf Swing Analyzer", page_icon="⛳", layout="wide",
                   initial_sidebar_state="collapsed")
ASSETS = os.path.join(ROOT, "assets")  # 촬영 방향 카드 사진 (GolfDB 박인비 선수 Address 프레임)
st.markdown("""
<style>
.block-container {padding-top: 3.6rem; max-width: 1180px;}
.hero {background: radial-gradient(1200px 300px at 85% -10%, rgba(255,255,255,.16), transparent 60%),
                   linear-gradient(135deg, #0b3d2a 0%, #14603f 55%, #1f7a4d 100%);
       border-radius: 22px; padding: 40px 48px; margin-bottom: 26px;}
.hero h1 {color: #fff; font-size: 2.6rem; line-height: 1.2; font-weight: 800; margin: 0; padding: 0;}
.sec {font-size: 1.35rem; font-weight: 800; color: #1f2937; margin: 6px 0 4px;}
.tip {background: #fffbea; border: 1px solid #f3e3a0; border-radius: 14px; padding: 16px 18px; font-size: .92rem;
      color: #4b5563; line-height: 1.7;}
.tip b {color: #1f2937;}
</style>
""", unsafe_allow_html=True)

# Gemini 키: 로컬은 .env, Streamlit Cloud 는 Secrets (st.secrets → 환경 변수로 넘김)
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ.setdefault("GEMINI_API_KEY", st.secrets["GEMINI_API_KEY"])
except Exception:  # secrets 파일이 없으면 예외
    pass
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass
HAS_KEY = bool(os.getenv("GEMINI_API_KEY"))


@st.cache_resource(show_spinner="모델 불러오는 중 (최초 1회)...")
def get_model(name, device):
    return load_models(name, device or None)


# ---- 사이드바: 기타 설정 (기본 접힘) ----
with st.sidebar:
    st.header("설정")
    model_name, device = DEFAULT_MODEL, ""
    use_llm = st.checkbox("LLM 피드백 생성 (Gemini)", value=HAS_KEY, disabled=not HAS_KEY)
    if not HAS_KEY:
        st.caption("GEMINI_API_KEY 가 설정되지 않아 AI 피드백 없이 분석합니다.")
    llm_key = st.radio("AI 코칭 모델", list(LLM_MODELS), format_func=lambda k: LLM_MODELS[k][1],
                       disabled=not use_llm,
                       help="빠른 모델: 몇 초 안에 답함. 정밀 모델: 답하기 전에 생각하는 단계가 있어 더 정확하지만 "
                            "수십 초 걸릴 수 있음")
    test_mode = False  # 프롬프트의 '시연용 데이터' 표시는 쓰지 않음 (항상 실제 사용자 영상으로 취급)

# ---- 첫 화면: 제목 → ① 촬영 방향 카드 → ② 업로드 ----
st.markdown('<div class="hero"><h1>⛳ Golf Swing Analyzer</h1></div>', unsafe_allow_html=True)

st.markdown('<div class="sec">① 촬영 방향 선택</div>', unsafe_allow_html=True)
VIEWS = [("face-on", "정면 (Face-on)", "골퍼 정면에서 촬영", "view_face_on.jpg"),
         ("down-the-line", "측면 (Down-the-line)", "타깃 방향 뒤에서 촬영", "view_dtl.jpg")]
view = st.session_state.setdefault("view", "face-on")
for c, (key, title, desc, img) in zip(st.columns(2, gap="medium"), VIEWS):
    with c, st.container(border=True):
        a, b = st.columns([1, 1.4], vertical_alignment="center")
        with a:
            st.image(os.path.join(ASSETS, img), use_container_width=True)
        with b:
            st.markdown(f"#### {title}")
            st.caption(desc)
            if st.button("✓ 선택됨" if view == key else "이 방향으로 선택", key=f"view_{key}",
                         type="primary" if view == key else "secondary", use_container_width=True):
                st.session_state["view"] = key
                st.rerun()

st.write("")
st.markdown('<div class="sec">② 스윙 영상 업로드</div>', unsafe_allow_html=True)
col_up, col_tip = st.columns([1.6, 1], gap="medium")
with col_up:
    up = st.file_uploader("스윙 영상 (mp4 · mov · avi · mkv)", type=["mp4", "mov", "avi", "mkv"],
                          label_visibility="collapsed")
    if up is not None:
        st.video(up)
    start = st.button("분석 시작", type="primary", use_container_width=True, disabled=up is None)
with col_tip:
    st.markdown("""<div class="tip"><b>📸 촬영 팁</b><br>
    · 머리부터 발끝까지 전신이 나오게<br>
    · 카메라는 허리 높이에 고정</div>""", unsafe_allow_html=True)

# ---- 예시 영상: 누르면 촬영 방향을 맞추고 바로 분석 ----
EXAMPLES = [("face-on", "정면 예시", "pro_faceon"), ("down-the-line", "측면 예시", "pro_downtheline")]
st.write("")
st.markdown("**🎬 예시 스윙으로 바로 체험해 보세요.**")
for c, (key, title, stem) in zip(st.columns(4, gap="small"), EXAMPLES):
    with c, st.container(border=True):
        a, b = st.columns([1, 1.6], vertical_alignment="center")
        with a:
            st.image(os.path.join(ASSETS, "examples", f"{stem}.jpg"), use_container_width=True)
        with b:
            if st.button(f"▶ {title}", key=f"ex_{key}", use_container_width=True):
                st.session_state["view"] = key            # ① 카드도 이 방향으로 바뀌도록
                st.session_state["pending_example"] = stem
                st.rerun()

example = st.session_state.pop("pending_example", None)
if example or (up is not None and start):
    src_name = f"{example}.mp4" if example else up.name
    stem = os.path.splitext(src_name)[0]
    out_dir = os.path.join(ROOT, "output", "app_runs", f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}")
    os.makedirs(out_dir, exist_ok=True)
    video_path = os.path.join(out_dir, src_name)
    if example:
        shutil.copy(os.path.join(ASSETS, "examples", src_name), video_path)
    else:
        with open(video_path, "wb") as f:
            f.write(up.getbuffer())

    model = get_model(model_name, device)  # 페이지 끝에서 미리 불러와 두므로 보통 바로 반환
    llm_name, llm_label = LLM_MODELS[llm_key]
    steps = [(k, f"AI 코칭 작성 ({llm_label.split(' ', 1)[1]})" if k == "llm" else t)
             for k, t in STEPS if use_llm or k != "llm"]
    with st.status("스윙 분석 중...", expanded=True) as status:
        board = st.empty()

        def progress(key):
            """단계 목록을 다시 그림: 끝난 단계 ✅, 지금 단계 ⏳, 남은 단계 ▫️"""
            i = [k for k, _ in steps].index(key)
            board.markdown("  \n".join(f"{'✅' if j < i else '⏳' if j == i else '▫️'} {t}"
                                     for j, (_, t) in enumerate(steps)))
            status.update(label=f"{steps[i][1]} 중... ({i + 1}/{len(steps)})", expanded=True)

        t0 = time.time()
        try:
            res = run(video_path, view, model, out_dir, use_llm=use_llm, test_mode=test_mode, progress=progress,
                      llm_model=llm_name)
        except Exception as e:
            status.update(label="분석 실패", state="error")
            st.error(f"분석 실패: {e}")
            st.stop()
        board.markdown("  \n".join(f"✅ {t}" for _, t in steps))
        status.update(label=f"분석 완료 ({time.time() - t0:.0f}초)", state="complete", expanded=False)
    st.session_state["result"] = (res, out_dir, view)

# ---- 결과 (session_state 에 두어 위젯 조작 시에도 유지) ----
# 종합 판단(총평 · 잘 된 점 · 개선할 점) → 세부 분석(그림 읽는 법 → 지표별 설명 · 그림 · 분포 · AI 설명 · 코치 조언 → 측정 신뢰도)
if "result" in st.session_state:
    res, out_dir, run_view = st.session_state["result"]
    ev = res["events"]
    fb = res["feedback"] or {}
    expl = {m["metric"]: m["explanation"] for m in fb.get("metrics", [])}
    adv = {m["metric"]: m.get("advice", "") for m in fb.get("metrics", [])}
    if res.get("llm_error"):
        busy = any(c in res["llm_error"] for c in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
        st.warning(("Gemini 서버가 지금 붐벼서 AI 코칭을 받지 못했어요. 자세 분석 결과는 아래에 그대로 있어요. "
                    "잠시 뒤 다시 분석하거나, 사이드바에서 다른 AI 코칭 모델을 골라 보세요.") if busy
                   else f"AI 코칭을 받지 못했어요 (자세 분석 결과는 아래에 그대로 있어요): {res['llm_error'][:200]}",
                   icon="⚠️")
    if res["feedback"]:
        st.header("종합 판단")
        st.markdown(esc(fb.get("summary", "")))
        c1, c2 = st.columns(2)
        with c1:
            st.success("**✅ 잘 된 점**\n\n" + ("\n".join(f"- {esc(t)}" for t in fb.get("strengths", [])) or "-"))
        with c2:
            st.warning("**⚠️ 개선할 점** (우선순위 순)\n\n"
                       + ("\n".join(f"{n}. {esc(t)}" for n, t in enumerate(fb.get("improvements", []), 1))
                          or "크게 고칠 점이 없어요."))
        st.divider()
    st.header("세부 분석")
    st.markdown(esc(RESULT_GUIDE))

    for i, (k, evs) in enumerate(metric_sections(run_view), 1):
        title, desc = METRIC_INFO[k]
        st.subheader(f"{i}. {title}({k})")
        st.markdown(esc(desc))
        cols = st.columns(2)
        shown = [e for e in ("Top", "Impact") if (k, e) in res["metric_images"]]
        for c, e in zip(cols, shown):
            with c:
                st.image(os.path.join(out_dir, res["metric_images"][(k, e)]),
                         caption=f"{e}  (frame {ev['frames'][e]})", use_container_width=True)
        if (k, "dist") in res["metric_images"]:
            st.image(os.path.join(out_dir, res["metric_images"][(k, "dist")]), use_container_width=True)
        if k in expl:
            st.info(esc(expl[k]), icon="💬")
            if adv.get(k):
                st.success(esc(adv[k]), icon="🏌️")
        elif not res["feedback"] and not res.get("llm_error"):
            st.caption("LLM 피드백을 끄고 실행해 AI 설명이 없습니다.")
        st.divider()

    if res["feedback"]:
        if fb.get("reliability_note"):
            st.subheader("측정 신뢰도")
            st.markdown(esc(fb["reliability_note"]))

    with st.expander("프로(GolfDB) 분포 비교표 — 핵심 지표"):
        cmp_df = res["comparison"]
        show = ["구간", "지표", "사용자 값", "프로 중앙값", "프로 p10", "프로 p90", "프로 내 백분위(%)", "등급", "판정", "신뢰도"]
        st.dataframe(cmp_df[cmp_df["핵심 지표"]].reindex(columns=show), hide_index=True, use_container_width=True)
        st.dataframe(cmp_df, hide_index=True, use_container_width=True)
    with st.expander("관절 추출 프레임 (골퍼 확인용)"):
        cols = st.columns(2)
        for c, e in zip(cols, ("Top", "Impact")):
            img = os.path.join(out_dir, f"{e}.jpg")
            with c:
                if os.path.exists(img):
                    st.image(img, caption=f"{e}  frame {ev['frames'][e]}  (확률 {ev['conf'][e]:.2f})",
                             use_container_width=True)
                else:
                    st.warning(f"{e} 프레임에서 사람을 찾지 못했습니다.")
    with st.expander("LLM 프롬프트"):
        st.code(res["prompt"], language=None)

    st.caption(f"결과 저장 위치: {out_dir}")

# ---- 모델 미리 불러오기 ----
# 페이지를 다 그린 뒤 마지막에 호출 → 사용자가 촬영 방향을 고르고 영상을 올리는 동안 모델이 올라감.
# cache_resource 라서 서버당 한 번만 실제로 불러오고 이후 재실행에서는 바로 반환
get_model(model_name, device)
