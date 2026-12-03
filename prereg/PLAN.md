# Decision rule for E4 (Korean, verbatim excerpt)

This is the section "다시 보기 c" of the analysis plan, written and reviewed by two reviewers on 2026-12-02 and last saved at 20:23 KST. The 8-seed and level-matched job (`stage7/src/stage7_seeds_lm.py`) ran 20:25–21:58 KST and its FAD∞ analysis afterwards. The repository was created later, so its commit times do not reflect this order. The rule: both residuals within ±T (the 500-clip interval entirely inside; outside = discrepancy; overlapping = unresolved); the share (F(s0att) − F(s0rt))/Δrt is reported only when |Δrt| > 2T and the sign of Δrt is the same in every leave-one-speaker-out fold (line beginning "설명 비율"). `report/make_tables.py` implements it. In this public copy, server names were removed from two lines; the text is otherwise verbatim.

## 다시 보기 c (진행자 반영; b 판정: AGY PASS, codex1 REVISE)
**기록: 이 절은 1차 음량 맞춘 대조(`ri039-s7-levelmatch`) 결과를 열어 보기 전에 썼다(진행자는 그 출력 파일을 아직 읽지 않았다).**

- **H1 명칭:** "사전 가설"이라 쓰지 않는다. 강의 함정 (iv)에서 나오는 **초기 예상**(평균은 참조 왜곡을 줄이고 FAD∞는 나쁘게 한다)으로 소개하고, 기존 훑기의 CFG 5.0이 이 예상과 어긋났다고 쓴다(제안서에는 "may reverse"가 이미 있었음을 감안). VGGish는 E2의 대역 제한 사례로만 두고 "평균 효과를 보지 못한다"로 넓히지 않는다. H2는 CLAP 주 분석 + EnCodec 민감도 분석.
- **판정량(왕복본 기준으로 고정):** F = 같은 참조에 대한 FAD∞.
  - Δrt = F(mean8rt) − F(s0rt) (평균 효과)
  - r_att = F(s0att) − F(mean8rt) (같은 목표 에너지 = mean8의 고역 에너지, 평균 없음 대 평균)
  - r_lm = F(mean8lm) − F(s0rt) (같은 목표 에너지 = s0의 고역 에너지, 평균 대 평균 없음)
  - 원본 Δ = F(mean8) − F(s0)는 왕복이 결론을 바꾸지 않았는지 확인용. 크로스오버로 바꾸면 그 방식의 무개입 대조를 다시 만든다.
- **허용 폭(결과 보기 전 고정):** CFG마다 T = single sample FAD∞의 시드 8개(s0–s7) 표준편차(같은 클립·같은 참조). 근거: 같은 설정에서 시드만 바꿀 때 FAD∞가 흔들리는 폭보다 작은 차이는 이 실험에서 구별할 수 없다. 판정:
  - 잔차의 구간 전체가 [−T, +T] 안 → "에너지 변화로 근접 재현".
  - 구간이 [−T, +T] 밖에 완전히 있음 → "에너지 변화만으로는 재현되지 않음".
  - 그 밖(구간이 경계를 걸침) → 판단 유보, 잔차·구간만 보고.
  - 설명 비율 [F(s0att)−F(s0rt)]/Δrt는 |Δrt| > 2T이고 Δrt 부호가 화자 제외에서 안정적인 CFG에서만, 0–100%로 자르지 않고 보조값으로 보고.
  - 500클립(CFG 3.5)은 같은 규칙에 500클립 시드 8개 SD를 쓴다(s2–s7을 함께 계산).
- **품질 기준의 예외 처리:** 에너지 오차 0.1 dB는 클립별 목표. 클램프·저에너지(고역 에너지가 전체의 1e-6 미만)·클리핑에 걸린 클립 수와 에너지 오차 분포를 두 팔별로 기록. 제외가 필요하면 같은 클립 ID를 참조와 모든 팔에서 함께 빼고, 전체 자료 결과도 같이 남긴다. 왕복 오차는 Δrt에 비춰 해석한다(|왕복 변화| ≥ |Δrt|/5인 CFG는 판정하지 않음).
- **불확실성 표시 분리:** 그림에서 single sample 시드 SD는 별도 계열(오차 막대 아님)로. 150클립 개입 대비(Δrt, r_att, r_lm)에는 6화자 하나씩 빼기의 범위와 부호 유지 횟수를 탐색적 민감도로 표시. 500클립은 화자 하나씩 빼기 20회마다 참조·모든 팔에서 같은 화자를 빼고 외삽까지 다시 해서 Δrt·잔차 자체의 jackknife 구간. FAD∞ 외삽의 부분표본 인덱스는 fold 안에서 고정 시드로 모든 팔에 공통으로 쓰고(AGY), 외삽 반복을 늘려 몬테카를로 분산이 화자 변동보다 충분히 작은지 한 번 확인. 직접 구현한 외삽은 fadtk 출력과 점수·기울기 모두 대조.
- **재현 표기:** AudioSR m-곡선은 L19 재현의 추가 검증으로 표시하고 "소형 모델을 재현했다"고 쓰지 않는다.
- **순서·중단 기준:** ① 2차 대조(검증 포함) + s2–s7(500·150클립) → ② jackknife·시드 SD·m-곡선 → ③ 본문 재작성 → ④ **원고 잠그기 전 최소 재현 점검**(새 환경에서 README 명령으로 핵심 그림·표 재생성, PDF 숫자 대조) → ⑤ 원고 첨삭·통독(PASS까지) → ⑥ 저장소 나머지 → ⑦ 독립 재채점. 12/14까지 2차 대조나 8시드가 끝나지 않으면 검증된 결과만 싣고 나머지는 탐색·한계로 둔다. 새 GPU 사용은 실측으로 합산 공개.
- codex1 `codex1-p1c.md`(전체), AGY `agy-p1c.md`(PASS를 깨는지만). 형식 같음.
