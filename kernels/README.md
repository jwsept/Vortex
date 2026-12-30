# Stories15M GEMV 구현 출처

- FP32 Float4는 [Vortex SGEMV](https://github.com/vortexgpgpu/vortex/tree/master/tests/regression/sgemv) 예제를 사용했습니다. float4.h는 필요한 타입만 발췌했습니다. 입력 길이는 4의 배수여야 합니다.
- FP32 Scalar는 같은 예제의 루프를 한 원소씩 누적하도록 변경했습니다.
- INT8은 [llama2.c runq.c](https://github.com/karpathy/llama2.c/blob/master/runq.c)의 그룹별 정수 내적과 스케일 적용을 Vortex 커널로 옮겼습니다.
- INT4는 32비트에 8개 값을 저장하고 각각 부호를 복원해 계산합니다. INT8과 INT4 모두 Stories15M에서 스케일 그룹은 32개이며 전용 dot 명령어는 사용하지 않았습니다.
- BF16은 가중치와 입력을 16비트로 읽고 FP32로 변환해 곱하고 누적합니다.
- 각 저정밀도 폴더에 Vortex API 호출부와 CPU 대조 테스트를 포함했습니다. export 스크립트는 로컬 llama2.c 모델 경로를 참조합니다. 전체 LLaMA 추론 프로그램과 모델은 포함하지 않습니다.
