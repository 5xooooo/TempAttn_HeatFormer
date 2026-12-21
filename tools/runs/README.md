# Launch scripts (2026-12-19 to 2026-12-21)

The exact commands behind the window, frame-gap, extend and ablation runs. Each script starts with a
table of its runs. They were run from `outputs/runs/` (kept out of git) and are copied here as a record.

All runs use 3 cameras (`[[0,4,9],[1,5,8]]`) and start from the official weights. "Extend" runs load the
last weights of an earlier run (`--init_weights`) and train for 80k more frames, so the whole chain sees
160k frames; Adam and the learning-rate schedule restart, and stage 2 uses a new seed. Runs and test
inference were written to `/train-data1/chenglin/TempAttn_{runs,infer}` because `/train-data-5-hdd` was full.

| Script | Runs |
|---|---|
| `launch_window_1219.sh` | Window sweep: T4 and T16 at 0.1 s, T8 and T4 at 0.2 s (attention on and off), seed 1 of `smooth_v3` |
| `swap_test_1219.sh` | Swap test: 0.1 s and 0.2 s weights inferred with the other gap |
| `rerun_infer_1219.sh` | Re-run of four sweep inferences that failed on a full disk |
| `smalltest_1220.sh` | 300-step tests of the 2026-12-20 runs |
| `launch_next_1220.sh` | T4 for 10k steps, 0.2 s with smoothness 5, T2 at 0.2 s for 40k steps, T4 at 0.4 s |
| `launch_extend_1221.sh` | `baseline_v3_extend`, `smooth_T4_gap2_extend` |
| `launch_1221b.sh` | `smooth_T4_gap4_extend`, `smooth_T4_gap8_v3` (0.8 s) |
| `launch_round4_1221.sh` | Ablations at T4 / 0.4 s (attention off, smoothness off) and a seed repeat of the main pair |

Every script runs a 300-step test with a 1-rally inference first and starts the full run only if it passes.
Test-set results: `docs/results/`.
