# GPU queue

_Edited after delivery, see `REDACTIONS.md`._

Written by `scripts/run_queue.py` from `logs/queue_status.json`; do not edit by hand.
Times are UTC. One job at a time.

- Queue state: **finished**
- Queue started: 2026-12-29 09:13:28
- Queue ended: 2026-12-29 15:09:12
- Last update: 2026-12-29 15:09:12

| Run | Config | Estimated minutes | Start | End | Epochs done | Status |
|---|---|---|---|---|---|---|
| r1_baseline | `configs/runs/r1_baseline.yaml` | 76 | 2026-12-29 03:00:33 | 2026-12-29 04:02:14 | 26 of 26 | done |
| r2_960 | `configs/runs/r2_960.yaml` | 157 | 2026-12-29 04:02:14 | 2026-12-29 06:24:26 | 26 of 26 | done |
| r3_lr | `configs/runs/r3_lr.yaml` | 76 | 2026-12-29 06:24:26 | 2026-12-29 07:29:14 | 26 of 26 | done |
| r4_aug | `configs/runs/r4_aug.yaml` | 76 | 2026-12-29 07:29:14 | 2026-12-29 08:34:44 | 26 of 26 | done |
| r5_1280 | `configs/runs/r5_1280.yaml` | 260 | 2026-12-29 09:13:28 | 2026-12-29 14:04:28 | 26 of 26 | done |
| r1_seed1 | `configs/runs/r1_seed1.yaml` | 64 | 2026-12-29 14:04:28 | 2026-12-29 15:09:12 | 26 of 26 | done |

## Notes

- r1_baseline: already done, skipped at 2026-12-29 09:13:28
- r2_960: training process did not exit after writing its result; stopped by the queue at 2026-12-29 05:01:14
- r2_960: failed at 2026-12-29 05:01:15 (failed: AcceleratorError: CUDA error: out of memory Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES); resume 1 of 3 from last.pt
- r2_960: already done, skipped at 2026-12-29 09:13:28
- r3_lr: already done, skipped at 2026-12-29 09:13:28
- r4_aug: already done, skipped at 2026-12-29 09:13:28
- r5_1280: training process did not exit after writing its result; stopped by the queue at 2026-12-29 11:12:10
- r5_1280: failed at 2026-12-29 11:12:10 (failed: AcceleratorError: CUDA error: out of memory Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES); resume 1 of 3 from last.pt
- r5_1280: training process did not exit after writing its result; stopped by the queue at 2026-12-29 11:57:48
- r5_1280: failed at 2026-12-29 11:57:48 (failed: AcceleratorError: CUDA error: out of memory Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES); resume 2 of 3 from last.pt
