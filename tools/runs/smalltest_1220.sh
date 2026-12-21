#!/bin/bash
# Small tests (2026-12-20) of the next three runs: 300 training steps + test inference on 1 rally each.
# Outputs on /train-data1 (/train-data-5-hdd is nearly full).
cd /train-data-5-hdd/chenglin/TempAttn_HeatFormer
source env.sh > /dev/null
R=/train-data1/chenglin/TempAttn_runs/tests; I=/train-data1/chenglin/TempAttn_infer/tests; L=outputs/runs/logs_1220
mkdir -p $R $I $L
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")
one() {   # name gpu T stride gap smooth
    local n=$1 g=$2 T=$3 ws=$4 gap=$5 sm=$6
    echo "$(date '+%F %T') start $n on GPU $g"
    python -u train_badminton.py --cfg configs/badminton_temporal.yaml --name $n --out_root $R --gpu $g --seed 0 \
        --max_steps 300 --val_every 150 --val_max 30 --workers 4 "${V3[@]}" \
        TRAIN.MAX_STEPS 300 TRAIN.VAL_EVERY 150 TRAIN.LR_STEPS "[225]" \
        MODEL.TEMPORAL.SEQ_LEN $T MODEL.TEMPORAL.WINDOW_STRIDE $ws MODEL.TEMPORAL.FRAME_GAP $gap \
        MODEL.TEMPORAL.ATTENTION True LOSS.SMOOTH $sm > $L/test_$n.log 2>&1
    local rc=$?
    python -u infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies 1 \
        --weights $R/$n/best.pth --out $I/$n --gpu $g "${V3[@]}" \
        MODEL.TEMPORAL.SEQ_LEN $T MODEL.TEMPORAL.WINDOW_STRIDE $ws MODEL.TEMPORAL.FRAME_GAP $gap > $L/test_infer_$n.log 2>&1
    local ri=$?
    echo "$(date '+%F %T') end   $n train $rc infer $ri npz=$(find $I/$n -name '*.npz' 2>/dev/null | wc -l) err=$(cat $L/test_$n.log $L/test_infer_$n.log | grep -c Error)"
}
one test_T4_10k        0 4 2 0  5.0 &
one test_gap2_sm5      1 8 4 10 5.0 &
one test_T2_gap2_nosm  2 2 1 10 0.0 &
wait
