# Agentic Robotics — 자연어 지시로 길을 찾는 로봇

작성자 · 박진호　|　조사일 · 2026-12-21　|　수정일 · 2026-12-22

## 1. 프로젝트 목표

**AI Agent가 길 안내를 여러 단계로 나누고, 카메라로 주변을 살피며 이동 방향과 멈출 시점을 스스로 정하는 과정을 재현함.**

> 식탁을 지나 주방으로 들어가. 조리대와 레인지를 지나 싱크대 옆에서 멈춰 줘.

[R2R-CE 에피소드 13](https://github.com/jianzhou0420/MIP/blob/52a3c1d66d83134e94bbf32e9faad1951a347f5a/splits/vlnce/R2R_VLNCE_v1-3_preprocessed/rand100/rand100.json.gz)에서는 멀리 싱크대가 보여도 조리대와 레인지를 지나야 함. Agent가 이 순서를 지키는지, 예상한 곳에 싱크대가 없을 때 주변을 다시 살펴 방향을 바꾸는지 관찰함.

## 2. 오픈소스 후보와 재현 대상

| 프로젝트 | 주요 기능 | 스터디에서 살펴볼 부분 |
|---|---|---|
| [RoboARCade](https://github.com/Satvik1701/RoboARCade) | 카메라 영상과 로봇 상태를 보고 로봇팔 조작 | [세부 작업별 채점](https://github.com/Satvik1701/RoboARCade/blob/a3a2ed8915e1e14023b29ffe8c978d32850bdf5e/docs/design/grading.md)으로 실패한 단계 찾기 |
| [ManipISA](https://github.com/Harbara-Ai/ManipISA) | Agent가 정한 목표에 따라 로봇을 움직이고 결과를 확인 | [모의 실행](https://github.com/Harbara-Ai/ManipISA#try-the-offline-demo)으로 Agent가 받는 피드백 확인 |
| **[MIP](https://github.com/jianzhou0420/MIP)** | 카메라 영상과 길 안내를 바탕으로 이동 방향과 정지 시점 결정 | **정지 전 추가 관찰이 오판을 줄이는지 확인** |
| [NVIDIA RoboLab](https://github.com/NVlabs/RoboLab) | 로봇팔의 작업 수행 결과를 자동 채점 | [같은 로봇과 과제로 여러 제어 방식을 비교한 사례](https://research.nvidia.com/labs/srl/projects/astranomy/) 검토 |

이번에는 **MIP의 R2R-CE 내비게이션 과제**를 Habitat-Sim에서 재현할 계획임. Codex CLI에 연결한 Agent가 `observe()`로 전방 영상을 보고 `step(actions)`로 전진·회전·정지를 지시함. 별도 모델 학습은 필요 없음.

<details>
<summary>오픈소스 4개의 실행 조건과 예상 자원, 모델 호출 비용</summary>

| 프로젝트 | 실행 조건과 제약 | 예상 자원 |
|---|---|---|
| RoboARCade | [MuJoCo와 EGL 지원 GPU 드라이버](https://github.com/Satvik1701/RoboARCade#quickstart), [압축된 로봇·장면 파일 약 482MB](https://huggingface.co/datasets/roboarcade/roboarcade-assets) 필요. 공식 점수는 실행 후에 나오므로 판단 시점은 따로 기록해야 함 | VRAM 4–8GB, RAM 16–32GB, 디스크 10–20GB |
| ManipISA | 모의 실행에는 GPU와 모델 API가 필요 없지만 로봇이 물체를 잡거나 놓치는 상황을 평가하기 어려움. [RoboCasa365 연동](https://github.com/Harbara-Ai/ManipISA/blob/main/docs/RUN_ROBOCASA.md)에는 SAM3와 [주방 데이터 약 10GB](https://robocasa.ai/docs/build/html/introduction/installation.html)가 필요함 | RoboCasa365 기준 VRAM 8–16GB, RAM 32GB, 디스크 30–60GB |
| MIP | [Habitat-Sim 설치](https://github.com/jianzhou0420/MIP/blob/main/INSTALL.md)와 Matterport3D 장면 사용 승인 필요 | MP3D 기준 VRAM 4–8GB, RAM 16–32GB, 디스크 25–50GB |
| NVIDIA RoboLab | Isaac Sim과 Isaac Lab을 함께 사용하며 [VRAM 48GB 이상 권장](https://github.com/NVlabs/RoboLab#requirements). RoboLab 파일 약 8GB 외에 시뮬레이터 설치 공간 필요 | 서버 기준 RAM 64GB, 디스크 100–150GB |

예상 자원은 외부 모델을 호출해 한 번에 한 장면만 실행하는 조건으로 추정함. ManipISA를 [RoboDojo와 연동](https://robodojo-benchmark.com/doc/usage/install-and-download/)하려면 VRAM 16GB 이상, RAM 32GB 이상이 필요하며 Docker 빌드 시 여유 공간이 300GB 이상이어야 함.

**공개 실험의 모델 호출 비용**

과제와 비용을 집계한 기준이 달라 아래 금액은 각 프로젝트의 예산을 가늠할 때만 참고함.

| 프로젝트 | 집계 기준 | 공개 실험의 평균 비용 |
|---|---|---|
| RoboARCade | `tidy_counter`에서 실패를 포함한 시도당 비용 | GPT-6 Astra 기준 [Multi-view RGBD](https://roboarcade.org/run/gpt-6-astra-rgbd/) 10.95달러, [VIA](https://roboarcade.org/run/gpt-6-astra-via/) 13.64달러 |
| ManipISA | [RoboDojo 실험](https://arxiv.org/html/2612.05002v1)에서 실패한 시도의 비용까지 합산한 뒤 성공 횟수로 나눈 값 | DeepSeek Flash 0.46달러, GPT-6 Astra 17.90달러 |
| MIP | [R2R-CE 실험](https://arxiv.org/html/2607.26148v4)에서 실패를 포함한 시도당 비용 | GPT-6 Astra 0.90달러, GPT-6.1 Sol 0.14달러 |
| NVIDIA RoboLab | [Astranomy 연구](https://research.nvidia.com/labs/srl/projects/astranomy/)에서 Agentic Policy로 성공한 시도만 집계 | GPT-6 Astra 36.40달러. [공개 구현](https://github.com/NVlabs/RoboLab/blob/main/policies/ai_native/agentic/README.md)은 유료 API 사용 |

</details>

## 3. 재구현 범위

MIP에서 [이동 명령을 순서대로 실행하는 함수](https://github.com/jianzhou0420/MIP/blob/52a3c1d66d83134e94bbf32e9faad1951a347f5a/mip/tools/nav/view.py#L87-L132)를 직접 구현함. 두 함수에 같은 명령을 보내 실행 횟수와 종료 사유를 대조함. 예를 들어 ‘전진 → 정지 → 전진’을 보내면 정지 뒤의 전진은 실행하지 않아야 함.

## 4. 첫 실험

**목적지에 도착했다고 판단한 순간, 주변을 한 번 더 보면 엉뚱한 곳에서 멈추는 일이 줄어들까?**

| 조건 | 정지 전 행동 |
|---|---|
| MIP 원본 | Agent가 추가 관찰 여부를 자유롭게 결정 |
| 항상 재확인 | 처음 도착했다고 판단하면 좌우를 한 번 살핀 뒤 정지 또는 이동을 선택 |
| 선택적 재확인 | 마지막으로 지나야 할 장소나 목적지가 불분명할 때만 좌우를 확인 |

실내 5곳에서 세 조건을 한 번씩 시험할 계획임(총 15회). **로봇이 `STOP`을 실행했을 때 목적지까지 남은 거리가 3m 미만이면 성공**으로 판정함. 거리는 로봇이 이동할 수 있는 최단 경로를 따라 계산함. 성공 횟수와 잘못 멈춘 횟수, 모델 호출 수를 함께 비교함.

<details>
<summary>원본 코드와 재구현 결과를 비교하는 방법</summary>

[MIP의 Minimal 설정](https://github.com/jianzhou0420/MIP/blob/52a3c1d66d83134e94bbf32e9faad1951a347f5a/mip/configs/experiments/std_mip_r2r_minimal.yaml#L23-L50)에서 Agent는 전방 RGB 이미지(512×512)와 이동 명령의 실행 결과를 받음. `step()`만으로는 새 이미지가 돌아오지 않으므로 이동한 뒤 주변을 보려면 `observe()`를 다시 호출해야 함.

| 명령 | 동작 |
|---|---|
| `step([1])` | 0.25m 전진 시도 |
| `step([2])` / `step([3])` | 제자리에서 왼쪽 또는 오른쪽으로 15° 회전 |
| `step([0])` | 정지하고 해당 에피소드 종료 |

카메라와 시뮬레이터, [명령 유효성 검사](https://github.com/jianzhou0420/MIP/blob/52a3c1d66d83134e94bbf32e9faad1951a347f5a/mip/tools/nav/step.py#L36-L43)는 그대로 사용함. `execute_actions()`에서 명령을 하나씩 실행하고 종료 신호를 받아 남은 동작을 중단하는 부분을 재구현함.

1. 같은 초기 상태에서 명령 목록과 시뮬레이터의 응답을 두 함수에 똑같이 전달함. 일반 이동, 명령 도중 정지, 동작 한도 소진을 각각 검사함.
2. 실행한 명령의 순서, 실행 횟수, 남은 동작 수, 종료 사유를 대조함. 이 검사는 미리 정한 응답으로 모델 호출 없이 진행 가능함.
3. 결과가 일치하면 같은 장면과 출발 위치·방향에서 동일한 명령을 재생해 최종 위치와 방향까지 비교함. 세 가지 주행 실험에서는 모두 같은 실행 함수를 사용함.

</details>

<details>
<summary>주행할 경로 5개와 도착 판정 기준</summary>

[공개된 rand100 목록](https://github.com/jianzhou0420/MIP/blob/52a3c1d66d83134e94bbf32e9faad1951a347f5a/splits/manifests/r2r_val_unseen_rand100.json)에서 파일 순서대로 서로 다른 장면이 처음 나오는 에피소드 5개를 선정함. 실행 인덱스는 0부터 시작하며 원본 에피소드 ID와 다름.

| 실행 인덱스 | 에피소드 ID | 도착 지점 |
|---:|---:|---|
| 0 | 7 | 수영장을 지나 바 모서리 |
| 1 | 11 | 맞은편 아치형 출입구 |
| 2 | 13 | 식탁과 조리대를 지나 싱크대 옆 |
| 7 | 94 | 복도 끝, 침실로 들어가기 전의 문 |
| 13 | 171 | 계단을 올라 오른쪽으로 돌아 들어간 침실 안 |

각 경로의 출발 위치와 방향, 영어 지시문, 모델과 추론 설정을 고정함. 에피소드당 모델 호출 200회, 시뮬레이터 동작 500회, 시간 2,400초로 제한함.

[원본 지시문](https://github.com/jianzhou0420/MIP/blob/52a3c1d66d83134e94bbf32e9faad1951a347f5a/mip/prompts/nav_4.yaml#L1-L19)은 제자리 회전을 이미 허용함. 두 실험 조건에서는 첫 정지 판단에 관한 지시만 추가함. 재확인할 때는 제자리에서 왼쪽으로 45° 돌아 한 번, 이어서 오른쪽으로 90° 돌아 한 번 관찰함. 마지막으로 왼쪽으로 45° 돌아 원래 방향을 향함. 이때 필요한 회전 12회도 동작 한도에 포함함. Agent가 정지 결정을 번복하면 이동을 이어갈 수 있음.

[도착 거리 기준](https://github.com/jianzhou0420/EmbodiedScore-envs/blob/0905ede9de9d9cd8707c00cd3f32fb5c72689b8b/embodiedscore_envs/benchmarks/vlnce.py#L37)과 [채점 코드](https://github.com/jianzhou0420/EmbodiedScore-envs/blob/0905ede9de9d9cd8707c00cd3f32fb5c72689b8b/embodiedscore_envs/benchmarks/env/metrics.py#L127-L166)에 따라 판정함. 정답 좌표와 남은 최단거리는 Agent에게 알려 주지 않고 사후 평가에만 사용함.

- **잘못된 정지** · 목적지까지 최단거리가 3m 이상인데 `STOP`을 실행한 경우
- **한도 초과** · 동작·시간·호출 한도에 도달할 때까지 `STOP`을 보내지 않은 경우. 잘못된 정지와 구분하되 전체 성공률에는 실패로 반영
- **목적지 접근 여부** · 실패한 주행 중 한 번이라도 목적지까지 남은 거리가 3m 미만이었던 경우를 따로 표시함. 경로를 찾고도 멈출 시점을 놓쳤는지 영상으로 확인

[ATHENA 연구](https://arxiv.org/html/2612.27944v2)에서도 정지 전 확인의 효과가 과제마다 달랐음. 5개 경로의 결과만으로 우열을 단정하기 어려우므로 추가 관찰 후 이동을 재개한 장면과 확인에 든 동작 수, 모델 호출 수, 이동 거리, 시간을 함께 검토함.

</details>

<details>
<summary>필요한 데이터와 노트북 실행 환경</summary>

| 공개 자료 | 사용할 부분 | 준비할 사항 |
|---|---|---|
| [MIP 설치 안내](https://github.com/jianzhou0420/MIP/blob/52a3c1d66d83134e94bbf32e9faad1951a347f5a/INSTALL.md) | Codex CLI로 Agent 실행 | Linux, NVIDIA 드라이버와 EGL, Node.js 22, 실행용 Python 3.10 환경 |
| [EmbodiedScore-envs](https://github.com/jianzhou0420/EmbodiedScore-envs/blob/0905ede9de9d9cd8707c00cd3f32fb5c72689b8b/embodiedscore_envs/benchmarks/vlnce.py#L55-L91) | R2R-CE 지시문·출발 위치·도착 판정 | MIP에 연결된 버전과 `rand100` 사용 |
| [EmbodiedScore-habitat](https://github.com/jianzhou0420/EmbodiedScore-habitat) | 실내 장면 렌더링과 이동 | MIP가 지정한 Habitat-Sim 0.3.3 빌드, 시뮬레이터용 Python 3.11 환경 |
| [Matterport3D](https://niessner.github.io/Matterport/) | 실내 3D 장면(MP3D) | 별도 사용 승인 후 [Habitat용 장면 파일](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#matterport3d-mp3d-dataset)과 이동 가능 영역 파일(`.navmesh`) 준비 |

노트북은 RTX 5070 Ti Laptop GPU(VRAM 12GB), RAM 64GB이며 WSL2 Ubuntu 24.04에 할당된 RAM은 약 31GiB임. [MP3D 압축 파일](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md?plain=1)은 약 15GB. 외부 모델을 호출하고 한 번에 한 장면만 실행할 때 VRAM 4–8GB, RAM 16–32GB, 디스크 25–50GB로 예상함. 스터디에서 추정한 값으로, 첫 실행에서 실제 사용량을 측정할 계획임.

데이터를 준비하는 동안 명령 실행 함수부터 비교함. 이후 WSL2에서 EGL 렌더링을 확인하고, 에피소드 13에서 전진·회전 뒤 영상이 달라지는지 점검함. 장면 원본은 재배포하지 않음.

</details>

<details>
<summary>15회 예비 실험의 예상 시간과 비용, 공유할 결과</summary>

[MIP 논문 표 13](https://arxiv.org/html/2607.26148v4)의 R2R-CE Minimal 실험에서 실패를 포함한 회당 평균에 15를 곱한 추정치임. 한 모델만 골라 순차 실행할 계획임.

| 모델 | 공개 실험 1회 평균 | 15회 예상 시간 | 15회 API 환산액 |
|---|---:|---:|---:|
| GPT-6 Astra | 193초 · 0.90달러 | 약 48분 | 13.50달러 |
| GPT-6.1 Sol | 141초 · 0.14달러 | 약 35분 | 2.10달러 |

논문 당시 단가로 계산한 값이며 Codex 구독 한도와 실제 청구액은 별도로 확인해야 함. 에피소드 13에서 세 조건을 먼저 실행한 뒤, 실제 호출량과 시간으로 나머지 12회의 예산을 다시 계산함.

재구현한 함수와 테스트, 경로별 비교표, 정지 직전의 관찰과 이동을 담은 주행 기록을 공유함. 저장소 버전, 실행 명령, 모델과 설정을 기록하고, Agent가 지시대로 추가 관찰을 했는지도 표시함. 재현 가능한 오류가 발견되면 테스트를 첨부해 원본 저장소에 issue나 PR로 제안함.

**모임에서 결정할 사항** · MP3D 사용 승인 여부를 확인하고, 실험에 쓸 모델과 사용 한도를 정함.

</details>
