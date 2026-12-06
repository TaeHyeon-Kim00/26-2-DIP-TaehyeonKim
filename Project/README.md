# Golf Swing Analyzer

골프 스윙 영상 1개를 올리면 Top / Impact 자세를 찾아 자세 지표를 계산하고,
GolfDB 프로 스윙 분포와 비교해 등급(좋음 / 주의 / 교정 필요)과 AI 코칭 피드백을 보여 주는 Streamlit 앱.

## 흐름
1. `preprocess.py` 영상 → 160x160 프레임
2. `model.py` GSPNet(이벤트 검출, `models/`)으로 Top / Impact 프레임과 관절 좌표
3. `calculate.py` 자세 지표 계산 + GolfDB 프로 분포(`data/metrics_swing.csv`)와 비교, 등급
4. `visualize.py`, `distribution.py` 프레임 위 지표 그림, 프로 분포 곡선
5. `llm_generate.py` Gemini 로 종합 판단 · 지표별 설명 · 코치 조언

## 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```
Gemini 피드백을 쓰려면 이 폴더의 `.env` 에 `GEMINI_API_KEY=...` (없으면 AI 피드백 없이 분석).

## Streamlit Community Cloud
- Main file path: `Project/app.py`
- Python 3.12 또는 3.14 (requirements.txt 가 둘 다 지원)
- Settings → Secrets: `GEMINI_API_KEY = "..."`
- 저장소 루트의 `packages.txt` 로 libGL · 한글 폰트(fonts-noto-cjk)를 설치

## 모델 가중치
GSPNet 4-fold 파인튜닝 모델 중 fold3 하나(검증 PCE-8 0.835)를 fp16 으로 줄여
GitHub 파일 제한(100MB) 아래로 `weights/finetune_fold3_fp16.pth.part0~2` 에 나눠 담았다.
처음 실행할 때 이어 붙여 `weights/finetune_fold3_fp16.pth` 를 만든다.
YOLO11x-pose 가중치는 GSPNet 체크포인트 안(`pose.*`)에 들어 있어 따로 필요 없다.
