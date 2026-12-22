# 멀티모달 액션 청킹은 언제 유리한가? — 장애물 회피 조작에서 재계획·청크 연결 방식 비교

작성자 · 채진영　|　조사일 · 2026-12-08

## 1. 어떤 문제를 다루고 싶은가요?

- **해보고 싶은 일** · 좌·우 회피가 모두 가능한 장애물 상황에서, 청크 전환 시 경로를 오가지 않고 충돌 없이 큐브를 옮기는 로봇
- **관심을 가진 이유**
  - 여러 경로를 생성하는 정책이라도 재계획 시 이전 청크와 다른 경로가 선택되면 궤적 단절·장애물 방향 꺾임 가능
  - "어떤 모델이 좋은가"보다 재계획 빈도와 청크 연결 방식에 따른 성능 변화 확인이 목적

## 2. 어떤 오픈소스가 이 문제를 다루나요?

| 프로젝트 · 공식 저장소 링크 | 이 주제에 쓸 수 있는 기능 | 유용한 점 | 한계 또는 확인할 점 | 확인 근거 |
|---|---|---|---|---|
| [bid_diffusion](https://github.com/YuejiangLIU/bid_diffusion) (ICLR 2025) | 관측 + 이전 청크 → 후보 N개 중 하나 선택 (Vanilla, Warmstart, EMA, Coherence, BID) | 청크 연결 비교군 일괄 구현, 실행 길이·후보 수 인자로 변경 가능 | 장애물 과제 미검증, Coherence 전용 스크립트 없음, 일부 러너 `--decay` 미반영 추정 | `sampler/single.py`, `env_runner/pusht_keypoints_runner.py`, README 결과 표 |
| [diffusion_policy](https://github.com/real-stanford/diffusion_policy) (RSS 2023) | 상태 관측 → 행동 청크 (예측 길이 H, 실행 길이 K) | 상태 기반 Diffusion Policy 원조 코드, bid_diffusion의 기반 | zarr 데이터 변환 필요, 장애물 환경 직접 제작 필요 | `model/diffusion/conditional_unet1d.py`, `policy/diffusion_unet_lowdim_policy.py` |
| [LeRobot](https://github.com/huggingface/lerobot) | ACT(CVAE), Diffusion 정책, 청크 실행 큐 | CVAE 정책·실행 큐 구조 참고, SO-100 지원 | 전체 사용 시 무거움, 시뮬레이터 연동 미확인 | `policies/act/modeling_act.py`, `policies/diffusion/configuration_diffusion.py` |
| [diffusers](https://github.com/huggingface/diffusers) | DDPM 학습, DDIM 빠른 추론, 후보 N개 동시 샘플링 | 경량 Diffusion 정책 구현 시 스케줄러만 사용 | 정책·평가 루프 직접 작성 필요 | `schedulers/scheduling_ddpm.py`, `scheduling_ddim.py` |

## 3. 어떤 기능을 직접 구현하고 원본과 비교할까요?

- **선택한 프로젝트와 범위** · bid_diffusion의 [`coherence_sampler`](https://github.com/YuejiangLIU/bid_diffusion/blob/main/diffusion_policy/sampler/single.py) (약 60줄)
  - 후보 중 이전 청크와 가장 가까운 청크를 선택하는 함수
  - 핵심 질문과 직결, 참조 모델 불필요로 재현 범위 작음
- **원본의 동작**
  - 입력: 관측, 이전 청크의 남은 구간, 학습된 정책 / 출력: 선택된 청크 하나
  - README에 Coherence 단독 결과 없음 → `eval_bid.py --sampler coherence`로 Push-T 기준값 직접 측정
- **재구현과 비교 방법**
  - 직접 작성: 선택 로직 / 원본 사용: 정책, 체크포인트, 러너, 평가 스크립트
  - 단위 비교: 동일 후보·이전 청크 입력 시 선택 인덱스와 출력 일치 여부
  - 평가 비교: 동일 체크포인트·시드·설정으로 100회 평가 시 점수 차가 시드 편차 이내인지
- **실행에 필요한 환경**
  - 원본 conda 환경, Push-T 체크포인트, CUDA GPU 1장
  - 큐브 과제 시뮬레이터(SO-100 시뮬레이션 여부), 팀 GPU 사양: 미확인

## 4. 어떤 기능을 보완하거나 어떤 질문을 실험할까요?

- **보완할 점 또는 연구 질문**
  - 근거: README Push-T 결과에서 실행 길이 효과가 노이즈 유무에 따라 역전 (노이즈 0: K=8 우세, 노이즈 1: K=1 우세)
  - 한계: Coherence는 이전 청크와의 거리만 고려 → 장애물 방향 진행을 그대로 이어갈 가능성
  - 1단계 원본 과제: Push-T에서 K(1·2·4·8), 무작위 vs Coherence, 후보 수 N 비교
  - 2단계 장애물 과제 이식: 좌·우 회피 시연 40개로 Diffusion(중심), CVAE-MLP, MLP 학습 후 동일 비교, 두 번째 배치에서 재학습 없이 평가
  - 3단계 원본 함수 보완: Coherence 점수에 장애물 거리 벌점 추가, 원본 함수와 동일 조건 비교
- **첫 작업과 판단 기준**
  - 첫 작업: 원본 실행 및 재구현 비교 통과
  - 1단계 지표: Push-T 점수, 추론 지연시간
  - 2·3단계 지표: 충돌 없는 성공률, 접촉률, 청크 경계 경로 전환 횟수, 추론 지연시간
  - 1주차: 원본 실행, 재구현 비교, 1단계, 큐브 환경·시연 수집
  - 2주차: 세 정책 학습, 2단계
  - 3주차: 3단계, 두 번째 배치 검증, 정리 (시간 부족 시 배치 검증 우선)
  - 범위 밖: 실제 로봇, DAgger, 동적 장애물
- **공유할 결과**
  - 재구현 코드·단위 테스트, 재현 기록(커밋 해시·명령·점수), 단계별 비교 실험 기록, 큐브 환경·데이터 생성 스크립트
  - `--decay` 미반영 문제: 실행 확인 후 bid_diffusion에 issue 등록
  - 라이선스: bid_diffusion·diffusion_policy MIT, LeRobot·diffusers Apache-2.0

**모임에서 함께 결정할 점**
- 원본·Push-T 체크포인트의 팀 GPU 환경 실행 가능 여부
- 큐브 과제 시작 환경: SO-100 시뮬레이션 vs 가벼운 상태 기반 환경
- 위 두 가지 결정 후 3주 범위 적정성 판단
