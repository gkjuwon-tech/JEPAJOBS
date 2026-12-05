# JEPA-JOBS

JEPA-JOBS는 현실에서 관찰된 상태와 개입, 결과의 관계를 학습해 잠재 공간에서 기획 후보를 탐색합니다. 동결 LLM은 요청의 문맥을 제공하고 수렴한 벡터를 언어로 옮깁니다. 월드모델의 학습 입력은 공개 궤적의 수치, 스크린샷, 프레임, 도구 실행 통계와 고정 도메인 문구입니다.

```mermaid
flowchart LR
    U[사용자 요청] --> L[동결 LLM의 hidden_states -3]
    D[관찰 상태와 개입 및 다음 상태] --> C[모달리티 투영과 Parquet 캐시]
    C --> W[동결 V-JEPA 2 인코더와 LoRA 예측기]
    L --> W
    W --> E[마찰과 권능과 압축 진전]
    E --> P[Adam으로 16개 잠재 슬롯 동시 탐색]
    P --> T[2층 Soft Prompt 투영과 동결 LLM]
    T --> O[기획안]
    O --> R[앞단 LLM으로 재인코딩]
    R --> S[왕복 코사인 손실]
    P --> S
```

## 시작하기

Linux, Python 3.12, PyTorch 2.10과 지원 NVIDIA 드라이버를 사용합니다. 기본 설치는 CUDA 12.8 휠을 사용합니다. GPU 없이 설치할 때는 `JEPA_TORCH_INDEX=https://download.pytorch.org/whl/cpu`를 지정합니다. 설치 스크립트는 현재 Python 환경에 의존성을 설치하므로 격리가 필요하면 먼저 가상 환경을 활성화합니다. Hugging Face 접근 승인이 필요한 환경에서는 사전에 해당 저장소의 접근 권한을 확인하고 `hf auth login` 또는 `HF_TOKEN`을 사용합니다.

```bash
bash scripts/setup_env.sh
python scripts/download_datasets.py --mode mvp
python data/preprocess_traces.py --mode mvp
accelerate launch --num_processes 1 train_phase_a_world.py --config configs/mvp_gemma4_vjepa2.yaml
accelerate launch --num_processes 1 train_phase_b_translator.py --config configs/mvp_gemma4_vjepa2.yaml
python ideate.py --prompt '15분 동안 플레이하는 협동 게임을 기획해줘' --compare-baseline
python eval/evaluate_ideation.py --output runs/mvp/evaluation.json
pytest -q tests/test_smoke_e2e.py
```

데이터, 샤드, 실행 경로는 각각 `corpora/raw`, `corpora/cache`, `runs` 아래에 저장됩니다. 두 훈련 커맨드에 각각 `--resume runs/mvp/world/state-1`, `--resume runs/mvp/translator/state-1` 형식으로 체크포인트를 지정할 수 있습니다. 저장 디렉터리의 숫자는 완료한 에폭입니다. Phase B 체크포인트는 학습에 사용한 Phase A 가중치 파일에 묶입니다.

## 트랙과 분산 실행

| 트랙 | 텍스트 모델 | 영상 백본 | 기본 정밀도 |
| --- | --- | --- | --- |
| MVP | `google/gemma-4-E4B-it` | `facebook/vjepa2-vitl-fpc64-256` | bf16 |
| Production | `Qwen/Qwen4-35B-A3B` | `facebook/vjepa2-vitg-fpc64-384` | bf16 |

한 프로세스에서 같은 LLM을 인코딩과 번역에 재사용합니다. Production은 BF16 혼합정밀도에서 Qwen4의 동결 선형층과 MoE 가중치를 fine-grained FP8로 적재합니다. 공식 가중치의 PLE 임베딩, 비전 타워와 출력 헤드는 원래 정밀도를 사용합니다. FP8은 compute capability 8.9 이상이 필요합니다. `llm.weight_format: native`는 충분한 VRAM을 확보한 경우 사용할 수 있습니다. 공식 Qwen4 체크포인트는 약 114 GB이며, 병렬 로딩과 PLE 샤드 결합을 위한 호스트 RAM도 필요합니다. Production 전체 데이터에는 대용량 게임 아카이브와 임시 풀기 공간이 필요합니다.

```bash
python scripts/download_datasets.py --mode full
python data/preprocess_traces.py --mode full --device cuda
torchrun --standalone --nproc_per_node=8 train_phase_a_world.py --config configs/prod_qwen4_vjepa2.yaml
torchrun --standalone --nproc_per_node=8 train_phase_b_translator.py --config configs/prod_qwen4_vjepa2.yaml
python ideate.py --config configs/prod_qwen4_vjepa2.yaml --prompt '세로 화면용 뮤직비디오를 기획해줘'
```

DDP는 각 순위에 예측기와 학습 헤드를 복제합니다. Production 설정의 FSDP2는 학습 모델의 파라미터, 옵티마이저 상태와 활성 체크포인트 저장을 관리합니다. 동결 LLM은 별도로 로드합니다. 체크포인트를 재현하려면 동일한 설정과 분산 구성을 사용합니다. 단일 GPU에서 Production 경로를 점검할 때는 설정의 `distributed.strategy`를 `ddp`로 변경합니다.

## 데이터와 신호

| 도메인 | 상태와 개입 | 마찰·잔류의 관측치 |
| --- | --- | --- |
| KuaiRand | 사용자 이전 상호작용과 새 영상 노출 | 시청 비율, 클릭, long view |
| Holo4 | 이전 스크린샷, 동작 종류와 수치, 다음 스크린샷 | 작업 성공과 작업 시간 |
| GameFactory | 영상 프레임과 키보드·카메라 개입 | 이동 의도와 관찰 변위의 차이 |
| Open-SWE-Traces | 누적 도구 관측 통계와 코드·테스트 조작 유형 | 도구 성공과 실패, 공개 해결 표시 |
| LCBench | 현재 손실 곡선과 학습 하이퍼파라미터, 다음 에폭 | 검증 손실 변화와 학습 시간 |

MVP는 Pure 로그당 60,000행, Holo4의 UI 벤치마크 표본, GF-Minecraft 공식 샘플 아카이브, Open-SWE 스트림의 유한 표본, LCBench 경량 여섯 데이터셋에서 각각 32개 설정을 사용합니다. Full은 KuaiRand-27K, Holo4 OSWorld 계열 및 AndroidWorld, GameFactory 양쪽 아카이브, Open-SWE 기본 릴리스 전 split, LCBench 전체를 사용합니다. 게임은 기본적으로 MVP에서 영상당 일정 간격의 인접 프레임 쌍을 사용합니다. Full은 인접 쌍 전체를 사용합니다. GiB 단위의 캐시 외에 원본·압축 해제 작업 공간이 필요합니다. 영상 전처리 비용이 높으므로 GPU에서는 `--device cuda`를 사용합니다.

스크린샷이나 영상 프레임은 동결 V-JEPA 2를 거쳐 풀링하고 수치 모달리티는 고정 변환을 거쳐 동일한 폭으로 저장합니다. 학습 중 `ModalityProjector`가 각 모달리티의 투영을 조정합니다. 예측 타깃은 고정 캐시 표현이므로 타깃과 컨텍스트가 동시에 상수로 수렴하는 퇴행을 막습니다. 분할은 궤적 식별자를 사용합니다. 출처가 제공하지 않는 인간 잔류값은 마스크로 제외합니다. GameFactory 프레임의 마찰은 조작 반응 대리 지표입니다. Open-SWE는 에이전트가 생성한 궤적의 기록이며 도구 명령을 실행하지 않습니다. 기획서, 리뷰, 화면 지시문, SWE 대화 본문은 훈련 텍스트로 사용하지 않습니다.

## 월드모델과 왕복 학습

기본 백본의 사전학습 마스크 예측기에서 입력 투영, 로터리 위치 인코딩 블록과 출력 투영을 재사용합니다. 관측과 잠재 행동은 개입용 토큰으로 입력하고 여러 블록에 LLM 문맥을 교차 주입합니다. 공식 로봇 AC 체크포인트와 공개 Hugging Face 기본 예측기는 서로 다른 구조입니다. 선택 옵션인 `world.wms_predictor: vjepa2_ac_droid.pth.tar`는 `facebook/jepa-wms`의 ViT-G AC 예측기를 초기화하고 로봇 입력을 프로젝트의 잠재 개입으로 대체합니다. 별도 체크포인트의 라이선스는 모델 카드에서 확인할 수 있습니다. [Meta V-JEPA 2](https://github.com/facebookresearch/vjepa2) [JEPA-WMs 체크포인트](https://huggingface.co/facebook/jepa-wms)

에너지는 `lambda_f × Friction − lambda_e × Empowerment − lambda_c × CompressionProgress`에 데이터 지지 영역의 신뢰 반경과 모델 민감도 정규화를 더합니다. 권능은 고정된 양방향 단위 섭동에서 상태 변화의 중심차분을 사용합니다. 압축 진전은 예측 상태의 병목 재구성, 병목 크기, 현재 상태 대비 응집도, 표현 붕괴 및 불안정성에 반응합니다. Adam 후보는 각 요청의 에너지가 유한하고 증가하지 않을 때 채택합니다. 요청에 실제 초기 상태가 없는 경우 동결 문맥을 받아 Phase A에서 학습한 상태 사전분포의 조건부 평균을 사용합니다.

Phase B는 매 단계 현재 월드모델에서 얻은 잠재 슬롯을 고정 번역 지시문 뒤의 입력 임베딩으로 주입합니다. 사용자 요청 원문은 앞단에서만 사용합니다. 디코딩된 실제 문자열을 앞단으로 다시 보내 동결된 Phase A 행동 투영에서 추출한 표현으로 코사인 거리를 계산합니다. 토큰 선택과 재토큰화를 포함하는 손실의 기울기는 샘플 문장과 greedy 기준선의 차이를 이용한 score-function 추정으로 구합니다. 이 과정에서 2층 프로젝터만 갱신합니다. 왕복 일관성은 잠재 방향의 보존을 측정합니다. 도메인 외 결과의 재미, 시장 수요, 연구 성공이나 모든 세부 사항의 사실성은 별도의 사람 평가가 필요합니다. 블라인드 비교는 순서를 무작위화하며 라벨은 `--reveal-baseline`과 함께 표시할 수 있습니다.

## 출처와 운영 제약

- 모델 카드에는 Gemma와 Qwen의 실제 배치 형식과 이용 조건이 있습니다. [Gemma 4](https://huggingface.co/google/gemma-4-E4B-it) [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- 원본의 배포 구조와 라이선스는 각 공개 카드에서 확인합니다. [KuaiRand](https://zenodo.org/records/10439422) [Holo4](https://huggingface.co/datasets/Hcompany/trajectories) [GameFactory](https://huggingface.co/datasets/KlingTeam/GameFactory-Dataset) [Open-SWE](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) [LCBench](https://github.com/automl/LCBench)
- 소스 다운로드, 스키마, 체크포인트, 비정상 수치 오류는 진단과 함께 정지합니다. CPU smoke는 작은 Transformers 모델과 로컬 원본 fixture를 사용하며 프로덕션 GPU 학습과는 실행 비용이 다릅니다.
