#!/bin/bash
# Window-length / frame-gap sweep on the A setting (2026-12-19).
# A setting: official weights, 3 cameras [[0,4,9],[1,5,8]], smoothness loss, 80,000 training frames per run,
# learning rate x0.2 at 3/4 of the steps. Each GPU: round-1 run -> round-2 run -> test inference of both.
#   T   gap    steps  smooth   name
#   4   0.1 s  20000  5        smooth_T4_v3 / control_smooth_T4_v3
#   8   0.2 s  10000  3.5      smooth_gap2_v3 / control_smooth_gap2_v3
#   4   0.2 s  20000  3.5      smooth_T4_gap2_v3 / control_smooth_T4_gap2_v3
#   8   0.1 s  10000  5        smooth_v3_s1 (seed 1 of smooth_v3: noise ruler)
#   16  0.1 s  5000   5        smooth_T16_v3
# Smoothness weight 3.5 at gap 0.2 s: the per-step smoothness term of trained A models is 1.4x larger at
# 0.2 s than at 0.1 s (smooth_v3 1.42, control_smooth_v3 1.41), so 5 / 1.4 keeps its share of the loss.
# control_* = same config with attention off (as control_smooth_v3 vs smooth_v3).
cd /train-data-5-hdd/chenglin/TempAttn_HeatFormer
source env.sh > /dev/null
LOGS=outputs/runs/logs_1219
INF=outputs/infer
mkdir -p $LOGS $INF
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")

train() {   # name gpu seed steps val_every lr_step T stride gap smooth attention
    local n=$1 g=$2 seed=$3 steps=$4 ve=$5 lrs=$6 T=$7 ws=$8 gap=$9 sm=${10} att=${11}
    echo "$(date '+%F %T') start train $n on GPU $g"
    python -u train_badminton.py --cfg configs/badminton_temporal.yaml --name $n --gpu $g --seed $seed \
        --max_steps $steps --val_every $ve --val_max 0 --workers 4 "${V3[@]}" \
        TRAIN.MAX_STEPS $steps TRAIN.VAL_EVERY $ve TRAIN.LR_STEPS "[$lrs]" \
        MODEL.TEMPORAL.SEQ_LEN $T MODEL.TEMPORAL.WINDOW_STRIDE $ws MODEL.TEMPORAL.FRAME_GAP $gap \
        MODEL.TEMPORAL.ATTENTION $att LOSS.SMOOTH $sm > $LOGS/$n.log 2>&1
    echo "$(date '+%F %T') end   train $n exit $?"
}
infer_seq() {   # name gpu T stride gap   (attention on: windows as in training)
    local n=$1 g=$2 T=$3 ws=$4 gap=$5
    echo "$(date '+%F %T') start infer $n on GPU $g"
    python -u infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies 9999 \
        --weights outputs/runs/$n/best.pth --out $INF/${n}_all --gpu $g "${V3[@]}" \
        MODEL.TEMPORAL.SEQ_LEN $T MODEL.TEMPORAL.WINDOW_STRIDE $ws MODEL.TEMPORAL.FRAME_GAP $gap > $LOGS/infer_$n.log 2>&1
    echo "$(date '+%F %T') end   infer $n exit $?"
}
infer_frame() {   # name gpu   (attention off: frames are independent, per-frame as control_smooth_v3)
    local n=$1 g=$2
    echo "$(date '+%F %T') start infer $n on GPU $g"
    python -u infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --max_rallies 9999 \
        --weights outputs/runs/$n/best.pth --out $INF/${n}_all --gpu $g "${V3[@]}" > $LOGS/infer_$n.log 2>&1
    echo "$(date '+%F %T') end   infer $n exit $?"
}

(   train smooth_T4_v3           0 0 20000 2000 15000 4 2 0  5.0 True
    train control_smooth_T4_v3   0 0 20000 2000 15000 4 2 0  5.0 False
    infer_seq smooth_T4_v3 0 4 2 0
    infer_frame control_smooth_T4_v3 0 ) &
(   train smooth_gap2_v3         1 0 10000 1000 7500  8 4 10 3.5 True
    train control_smooth_gap2_v3 1 0 10000 1000 7500  8 4 10 3.5 False
    infer_seq smooth_gap2_v3 1 8 4 10
    infer_frame control_smooth_gap2_v3 1 ) &
(   train smooth_T4_gap2_v3         2 0 20000 2000 15000 4 2 10 3.5 True
    train control_smooth_T4_gap2_v3 2 0 20000 2000 15000 4 2 10 3.5 False
    infer_seq smooth_T4_gap2_v3 2 4 2 10
    infer_frame control_smooth_T4_gap2_v3 2 ) &
(   train smooth_v3_s1           3 1 10000 1000 7500  8 4 0  5.0 True
    train smooth_T16_v3          3 0 5000  500  3750  16 8 0 5.0 True
    infer_seq smooth_v3_s1 3 8 4 0
    infer_seq smooth_T16_v3 3 16 8 0 ) &
wait
echo "$(date '+%F %T') all done"
