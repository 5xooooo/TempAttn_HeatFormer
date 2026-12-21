#!/bin/bash
# Swap test (2026-12-19): is the gain of the 0.2 s gap in the trained weights or in the inference windows?
#   A: smooth_v3 weights (trained at 0.1 s)       inferred with 0.2 s windows (FRAME_GAP 10)
#   B: smooth_gap2_v3 weights (trained at 0.2 s)  inferred with 0.1 s windows (FRAME_GAP 0)
# Both T=8, window stride 4, 3 cameras, on 10 test rallies (5 per match); compared with the existing full-test outputs.
cd /train-data-5-hdd/chenglin/TempAttn_HeatFormer
source env.sh > /dev/null
R=$(cat /tmp/claude-1053/s/741232070142/scratchpad/swap_rallies.txt)
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")
O=outputs/infer/swap1219; L=outputs/runs/logs_1219; mkdir -p $O
run() {   # name weights gpu gap
    echo "$(date '+%F %T') start $1 on GPU $3"
    python -u infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --rallies $R \
        --weights $2 --out $O/$1 --gpu $3 "${V3[@]}" \
        MODEL.TEMPORAL.SEQ_LEN 8 MODEL.TEMPORAL.WINDOW_STRIDE 4 MODEL.TEMPORAL.FRAME_GAP $4 > $L/swap_$1.log 2>&1
    rc=$?; echo "$(date "+%F %T") end   $1 exit $rc npz=$(find $O/$1 -name "*.npz" | wc -l) err=$(grep -c "Error" $L/swap_$1.log)"
}
run A_smooth_v3_w_at_gap2 /train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/outputs/runs/smooth_v3/best.pth 0 10 &
run B_smooth_gap2_w_at_gap1 outputs/runs/smooth_gap2_v3/best.pth 1 0 &
wait
