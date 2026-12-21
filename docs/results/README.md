# Test-set summaries

Output of `eval_badminton.py --ref 1103` (summary tables and the arguments, which list every prediction
directory). The per-frame arrays (`per_frame.npz`, about 20 MB) stay in `outputs/eval/<name>/`.

| Folder | Files | Models |
|---|---|---|
| `sweep1221_all` | 198 rally/player files, 24,174 frames | 27 models (groups A and B, the window and gap sweep, the extend runs) and 3 Gaussian controls |
| `sweep1221_gap8` | 188 files, 23,786 frames | the same 27 models plus `smooth_T4_gap8_v3`, whose 2.4 s windows do not fit 10 short files, and 2 Gaussian controls |

Only compare models within one folder. Paired differences with bootstrap CIs:
`python tools/compare_models.py --eval outputs/eval/sweep1221_all --pair A:B`.
