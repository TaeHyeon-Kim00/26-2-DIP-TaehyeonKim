"""
최종 얻은 정보(GolfDB 비교표)를 가지고 Gemini API 로 코칭 피드백 생성.

출력 형식: 지표별 섹션 (JSON, FEEDBACK_SCHEMA)
  metrics[]        : 핵심 지표마다 explanation(결과) + advice(영향 · 고치는 동작 큐 · 확인 방법)
  summary          : 총평 (스윙 전체 인상, 지표 사이 연결, 다음 연습의 초점)  ┐ 결과 맨 위
  strengths[]      : 잘 된 점 1~3개                                          │ '종합 판단'
  improvements[]   : 개선할 점 1~3개 (우선순위 순)                            ┘
  reliability_note : 측정 신뢰도 안내 + 재촬영 팁
  → to_markdown() 이 지표 설명(calculate.METRIC_INFO, 고정 문장) + 지표 그림 + 위 설명을 합쳐 feedback.md 로

환경
  pip install google-genai python-dotenv
  프로젝트 루트 .env 에 GEMINI_API_KEY=...  (선택: GEMINI_MODEL=...)
"""

import json
import os
import re

from calculate import EVENT_KO, METRIC_INFO, RESULT_GUIDE, md_escape, metric_sections

# 앱에서 고르는 LLM (key → (모델 이름, 표시 이름)). 기본 = 빠른 모델
LLM_MODELS = {
    "fast": ("gemini-3.5-flash-lite", "⚡ 빠른 모델 (Flash-Lite)"),
    "thinking": ("gemini-3.5-flash", "🧠 정밀 모델 (Flash · thinking)"),
}
DEFAULT_MODEL = LLM_MODELS["fast"][0]
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-latest"]  # 고른 모델이 과부하(503)일 때 차례로
TEMPERATURE = 0.4  # 낮을수록 매번 비슷하고 보수적인 답 (조언이 너무 딱딱하지 않게 0.3 → 0.4)


def select_rows(comparison):
    """LLM 에는 핵심 지표(calculate.KEY_METRICS, 뷰 x 구간)만 보냄. 나머지 지표는 comparison.csv 에만 남김."""
    return comparison[comparison["핵심 지표"]]


def _schema():
    from pydantic import BaseModel, Field

    class MetricFeedback(BaseModel):
        metric: str = Field(description="지표 이름 (입력의 '지표' 값 그대로, 예: spine_side_tilt)")
        explanation: str = Field(description="이 지표의 구간별 결과 설명 (2~3문장)")
        advice: str = Field(description="이 결과가 스윙·공에 주는 영향과, 고치거나 유지하는 방법·느낌 (3~5문장)")

    class Feedback(BaseModel):
        metrics: list[MetricFeedback]
        summary: str = Field(description="총평: 스윙 전체 인상, 지표 사이 연결, 다음 연습의 초점 (3~4문장)")
        strengths: list[str] = Field(description="잘 된 점 1~3개 (각 1~2문장)")
        improvements: list[str] = Field(description="개선할 점 1~3개, 우선순위 순 (각 1~2문장)")
        reliability_note: str = Field(description="측정 신뢰도 안내 (1~3문장)")

    return Feedback


def build_prompt(comparison, view, test_mode=False):
    key = select_rows(comparison)
    view_ko = {"face-on": "정면(face-on)", "down-the-line": "측면(down-the-line)"}[view]
    rows = [{k: v for k, v in r.items() if not (isinstance(v, float) and v != v)}  # NaN 칸 제거
            for r in key.drop(columns=["핵심 지표"]).to_dict(orient="records")]
    low = [f"{r['구간']} {r['지표']}" for r in rows if str(r.get("신뢰도", "")).startswith("낮음")]
    order = ", ".join(f"{k}({METRIC_INFO[k][0]}: {' / '.join(EVENT_KO[e] for e in evs)})"
                      for k, evs in metric_sections(view))
    dump = lambda d: json.dumps(d, ensure_ascii=False, indent=2)  # noqa: E731
    return f"""분석 데이터 유형: {"시연용 데이터" if test_mode else "실제 사용자 영상 데이터"}
촬영 방향: {view_ko}

당신은 골프 스윙 자세 분석 결과를 설명하는 AI 골프 코칭 보조 시스템입니다.

아래는 사용자 스윙 1개의 자세 지표를 GolfDB 프로 스윙 분포와 비교한 결과입니다.
(2D 영상에서 YOLO-Pose 로 추출한 관절 좌표 기반. 오른손잡이 기준, lead = 왼쪽, trail = 오른쪽)
- 단위 deg = 각도, torso = 몸통 길이(어깨 중심~골반 중심) 대비 비율
- '정의/부호' 에 각 값의 + / - 방향 의미가 적혀 있습니다.
- 편차 점수 = |사용자 값 - 프로 중앙값| / 프로 분포 폭 (강건한 z 점수, 1 ≈ 1 표준편차)
- 프로 내 백분위(%) = GolfDB 프로 스윙 중 사용자 값보다 작은 비율
- 등급 = 좋음(프로 중심 p25~p75) / 주의(프로 가장자리 p10~p25·p75~p90) / 교정 필요(프로 범위 p10~p90 밖).
  '유리한 방향' 에 연구 근거가 있으면 그쪽으로 벗어난 값은 한 단계 낮춰 매김 (유리한 쪽 가장자리 = 좋음, 유리한 쪽 범위 밖 = 주의)
- 신뢰도 = '보통' 이면 정상 측정, '낮음: 사유' 면 관절 위치가 부정확할 수 있는 값
- 구간 = Top 자세(백스윙이 끝난 순간), Impact 자세(공을 치는 순간), Top→Impact 변화량(Impact 값 - Top 값)

[분석 지표] 골프 스윙 연구에서 이 구간의 성능·부상과 관련이 보고된 자세
{dump(rows)}

신뢰도 낮음 지표: {", ".join(low) if low else "없음"}

결과는 지표별로 화면에 나뉘어 표시됩니다. 각 지표 섹션에는 지표 정의와 Top / Impact 프레임 그림이 이미 들어가 있으므로
지표의 정의를 다시 설명하지 말고 '이 사용자의 결과' 만 설명하세요.

JSON 으로 답하세요.
당신의 역할은 숫자를 읽어 주는 것이 아니라, 옆에서 스윙을 봐 주는 코치처럼 '그래서 무엇을 느끼고 어떻게 바꾸면 되는지' 를 알려 주는 것입니다.

- metrics: 다음 지표마다 1개씩, 이 순서로 → {order}
  explanation: 해당 지표의 구간별 값이 프로 분포에서 어디쯤인지 Top → Impact → 변화량 순서로, 방향을 몸 동작으로 풀어서
  (예: "Impact 자세에서 상체가 프로보다 덜 오른쪽으로 기울어져 있어요"). 숫자는 꼭 필요한 것만. 2~3문장.
  advice: 코치의 조언. 3~5문장으로 다음을 담으세요.
    1) 이 자세가 스윙에서 왜 중요한지, 지금 상태가 이어지면 공·스윙에 흔히 어떤 결과가 나타날 수 있는지
       (예: 뒤땅·탑볼, 슬라이스·푸시, 비거리 손실, 허리·무릎 부담 — 일반적인 경향으로, 단정하지 말 것)
    2) 고치는 방법: 어느 신체 부위를 어떤 방향으로, 어떤 느낌으로 움직일지 구체적인 동작 큐(cue) 1~2개
       (예: "다운스윙을 시작할 때 왼쪽 골반을 타깃 쪽 벽에 붙인다는 느낌")
    3) 스스로 확인하는 방법 (거울, 휴대폰 영상의 어느 장면에서 무엇을 보면 되는지)
    등급이 모두 '좋음' 이면 고칠 점을 만들지 말고, 잘 되고 있는 이유와 유지 팁을 짧게 주세요.
    신뢰도 '낮음' · '측정 불가' 구간은 조언하지 말고 재촬영 후 다시 보자고만 하세요.
종합 판단 (결과 화면 맨 위에 표시됩니다. 지표별 설명을 읽기 전에 스윙 전체를 한눈에 파악하게 하는 부분):
- summary: 코치의 총평. 3~4문장.
  스윙 전체의 인상을 한 문장으로 시작하고, 지표들 사이에 연결이 있을 수 있으면 짚어 주세요
  (예: Top 에서 골반이 밀리면 Impact 에서 상체 기울기를 만들기 어려울 수 있음 — '가능성' 으로만).
  마지막에 '다음 연습에서는 이것 하나만 생각하세요' 같은 한 가지 초점으로 마무리.
- strengths: 잘 된 점 1~3개. 신뢰도 '보통' 이고 등급 '좋음' 인 구간에서 고르고, 그것이 스윙에서 왜 좋은지 1~2문장.
  '좋음' 이 하나도 없으면 상대적으로 프로 중심에 가장 가까운 것 1개를 '비교적 괜찮은 점' 으로.
- improvements: 개선할 점 1~3개, 우선순위 순. 신뢰도 '보통' 지표 중 '교정 필요' → '주의' 순.
  무엇이 어떻게 다른지와 어떤 방향으로 바꾸면 되는지 1~2문장. 문제가 없으면 빈 목록.
  각 항목은 '구간 지표 이름: 내용' 형태 (예: 'Top 자세 골반 이동: ...').
- reliability_note: 신뢰도 '낮음' 지표가 있으면 어떤 구간의 어떤 관절이 왜 부정확할 수 있는지 쉽게 풀고
  재촬영 팁(예: 측면은 두 다리가 겹치지 않게 약간 비스듬히, 몸 전체가 보이게)을 덧붙이기. 없으면 2D 측정 한계만 짧게.

주의사항:
- 신뢰도 '낮음' 지표는 값으로 자세를 평가하거나 교정 근거로 쓰지 말고 '측정 신뢰도가 낮아 판단을 보류한다' 고만 말하세요. '측정 불가' 도 마찬가지입니다.
- 제공되지 않은 측정값을 만들어내지 마세요.
- 숫자를 쓸 때 deg 는 '°' 로(예: 7.1°), torso 값은 '몸통 길이의 약 30%' 처럼 풀어 쓰세요. 'deg', 'torso' 라는 글자는 쓰지 마세요.
- 방향은 '정의/부호' 에 적힌 의미로만 해석하고, 표에 없는 구간(어드레스, 피니시 등)은 추측하지 마세요.
- 등급 '좋음' 은 문제로 표현하지 마세요. '주의' 는 프로 범위 안이지만 가장자리라 가볍게 신경 쓸 점으로, '교정 필요' 는 우선 개선할 점으로 표현하세요.
- '유리한 쪽' 으로 벗어난 값은 단점으로 단정하지 말고 '프로보다 더 ~하다' 정도로만 말하세요.
- 편차 점수는 자체 정의한 자세 차이 지표이며, 실력 평가·부상 확률·의학적 진단이 아닙니다.
- 프로 분포와 다르다고 반드시 틀린 자세는 아님을 감안하세요 (체형·스윙 스타일 차이).
- 데이터가 시연용이라면 실제 사용자 분석으로 표현하지 마세요.
- 인과관계는 일반적인 경향으로만 말하고('~하기 쉬워요', '~할 수 있어요'), 이 사용자의 공 궤적·비거리를 본 것처럼 단정하지 마세요.
- 의학적 진단이나 통증 치료 조언은 하지 마세요. 부상 위험은 '부담이 커질 수 있다' 수준으로만.
- 친절하고 이해하기 쉬운 한국어(존댓말)로 작성하세요. 영어 지표 이름 대신 한글 이름을 쓰세요.
- 구간은 반드시 'Top 자세', 'Impact 자세', 'Top→Impact 변화량' 이라고 부르세요. '백스윙 정점', '정점', '임팩트' 같은 다른 표현은 쓰지 마세요.
"""


def generate(prompt, model=None):
    """프롬프트 → dict (FEEDBACK_SCHEMA 형식)."""
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(".env 파일에 GEMINI_API_KEY가 없습니다.")
    from google.genai import errors

    # 재시도는 짧게(모델당 3번, 최대 ~20초), 계속 과부하(503)면 다음 모델로
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=120_000, retry_options=types.HttpRetryOptions(attempts=3, initial_delay=2, max_delay=10)))
    first = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    models = [first] + [m for m in FALLBACK_MODELS if m != first]
    for i, name in enumerate(models):
        try:
            response = client.models.generate_content(
                model=name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=TEMPERATURE,
                    response_mime_type="application/json",
                    response_schema=_schema(),
                ),
            )
            break
        except (errors.ServerError, errors.ClientError) as e:
            if i == len(models) - 1:
                raise
            print(f"  [LLM] {name} 응답 실패 ({e.code}), {models[i + 1]} 로 다시 시도")
    if response.parsed is not None:
        return _fix_terms(response.parsed.model_dump())
    try:
        return _fix_terms(json.loads(response.text))
    except (TypeError, json.JSONDecodeError):
        return _fix_terms(dict(metrics=[], summary=response.text or "AI 피드백을 생성하지 못했습니다.", strengths=[],
                               improvements=[], reliability_note=""))


# 구간 이름 통일: 프롬프트로 지시해도 가끔 '백스윙 정점', '임팩트' 가 섞여 나와서 후처리로 맞춤
TERMS = [(re.compile(r"백스윙\s*(정점|탑|최고점)(\s*자세)?"), "Top 자세"),
         (re.compile(r"(?<![A-Za-z])탑\s*자세"), "Top 자세"),
         (re.compile(r"임팩트(\s*자세)?"), "Impact 자세")]


def _fix_terms(x):
    if isinstance(x, str):
        for pat, rep in TERMS:
            x = pat.sub(rep, x)
        return x
    if isinstance(x, list):
        return [_fix_terms(v) for v in x]
    if isinstance(x, dict):
        return {k: _fix_terms(v) for k, v in x.items()}
    return x


def overview_markdown(feedback):
    """결과 맨 위 '종합 판단' (총평 + 잘 된 점 + 개선할 점) → 마크다운 줄 목록."""
    if not feedback:
        return []
    md = ["## 종합 판단", "", feedback.get("summary", ""), ""]
    if feedback.get("strengths"):
        md += ["**✅ 잘 된 점**", ""] + [f"- {t}" for t in feedback["strengths"]] + [""]
    if feedback.get("improvements"):
        md += ["**⚠️ 개선할 점** (우선순위 순)", ""] + [f"{n}. {t}" for n, t in enumerate(feedback["improvements"], 1)] + [""]
    return md + ["---", ""]


def to_markdown(feedback, view, images):
    """feedback: generate() 결과 (None 이면 LLM 설명 없이), images: {(지표, 구간): 파일명} → 마크다운."""
    expl = {m["metric"]: m["explanation"] for m in (feedback or {}).get("metrics", [])}
    adv = {m["metric"]: m.get("advice", "") for m in (feedback or {}).get("metrics", [])}
    md = overview_markdown(feedback) + ["## 세부 분석", "", RESULT_GUIDE, ""]
    for i, (k, evs) in enumerate(metric_sections(view), 1):
        title, desc = METRIC_INFO[k]
        md += [f"### {i}. {title}({k})", "", desc, ""]
        pics = [f"![{e}]({images[(k, e)]})" for e in ("Top", "Impact") if (k, e) in images]
        if pics:
            md += [" ".join(pics), ""]
        if (k, "dist") in images:
            md += [f"![프로 분포]({images[(k, 'dist')]})", ""]
        if k in expl:
            md += [f"**AI 설명** {expl[k]}", ""]
        if adv.get(k):
            md += [f"**코치 조언** {adv[k]}", ""]
    if feedback:
        if feedback.get("reliability_note"):
            md += ["### 측정 신뢰도", "", feedback["reliability_note"], ""]
    return md_escape("\n".join(md))
