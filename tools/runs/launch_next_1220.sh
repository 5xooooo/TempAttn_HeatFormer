#!/bin/bash
# Next runs (2026-12-20), A setting (official weights, 3 cameras [[0,4,9],[1,5,8]], attention on, lr x0.2 at 3/4).
#   name                      T  gap    steps  frames  smooth  question
#   smooth_T4_10k_v3          4  0.1 s  10000  40k     5       is the T4 gain only its 2x updates? (same updates as smooth_v3)
#   smooth_gap2_sm5_v3        8  0.2 s  10000  80k     5       is the 0.2 s gain due to its lower smooth weight (3.5)?
#   temporal_T2_gap2_40k_v3   2  0.2 s  40000  80k     0       same updates, frames and loss as baseline_v3 (smooth needs T>=3)
#   smooth_T4_gap4_v3         4  0.4 s  20000  80k     3.5     does a larger gap keep helping? (vs smooth_T4_gap2_v3)
# GPU 3 first runs a 300-step test of the untested 0.4 s gap and goes on only if it passes.
# Runs and test inference go to /train-data1 (/train-data-5-hdd is nearly full).
cd /train-data-5-hdd/chenglin/TempAttn_HeatFormer
source env.sh > /dev/null
R=/train-data1/chenglin/TempAttn_runs; I=/train-data1/chenglin/TempAttn_infer; L=outputs/runs/logs_1220
mkdir -p $R $I/tests $L
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")

train() {   # name gpu steps val_every lr_step T stride gap smooth [out_root]
    local n=$1 g=$2 st=$3 ve=$4 lrs=$5 T=$6 ws=$7 gap=$8 sm=$9 root=${10:-$R}
    echo "$(date '+%F %T') start train $n on GPU $g"
    python -u train_badminton.py --cfg configs/badminton_temporal.yaml --name $n --out_root $root --gpu $g --seed 0 \
        --max_steps $st --val_every $ve --val_max 0 --workers 4 "${V3[@]}" \
        TRAIN.MAX_STEPS $st TRAIN.VAL_EVERY $ve TRAIN.LR_STEPS "[$lrs]" \
        MODEL.TEMPORAL.SEQ_LEN $T MODEL.TEMPORAL.WINDOW_STRIDE $ws MODEL.TEMPORAL.FRAME_GAP $gap \
        MODEL.TEMPORAL.ATTENTION True LOSS.SMOOTH $sm > $L/$n.log 2>&1
    local rc=$?
    echo "$(date '+%F %T') end   train $n exit $rc best=$([ -f $root/$n/best.pth ] && echo yes || echo no) err=$(grep -c Error $L/$n.log)"
    return $rc
}
infer() {   # name gpu T stride gap [max_rallies] [run_root] [out]
    local n=$1 g=$2 T=$3 ws=$4 gap=$5 mr=${6:-9999} root=${7:-$R} out=${8:-$I/${1}_all}
    echo "$(date '+%F %T') start infer $n on GPU $g"
    python -u infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies $mr \
        --weights $root/$n/best.pth --out $out --gpu $g "${V3[@]}" \
        MODEL.TEMPORAL.SEQ_LEN $T MODEL.TEMPORAL.WINDOW_STRIDE $ws MODEL.TEMPORAL.FRAME_GAP $gap > $L/infer_$n.log 2>&1
    local rc=$?
    echo "$(date '+%F %T') end   infer $n exit $rc npz=$(find $out -name '*.npz' 2>/dev/null | wc -l) err=$(grep -c Error $L/infer_$n.log)"
    return $rc
}

( train smooth_T4_10k_v3 0 10000 1000 7500 4 2 0 5.0 && infer smooth_T4_10k_v3 0 4 2 0 ) &
( train smooth_gap2_sm5_v3 1 10000 1000 7500 8 4 10 5.0 && infer smooth_gap2_sm5_v3 1 8 4 10 ) &
( train temporal_T2_gap2_40k_v3 2 40000 4000 30000 2 1 10 0.0 && infer temporal_T2_gap2_40k_v3 2 2 1 10 ) &
(   train test_T4_gap4 3 300 150 225 4 2 20 3.5 $R/tests && \
    infer test_T4_gap4 3 4 2 20 1 $R/tests $I/tests/test_T4_gap4 && \
    [ $(find $I/tests/test_T4_gap4 -name '*.npz' | wc -l) -ge 2 ] && \
    train smooth_T4_gap4_v3 3 20000 2000 15000 4 2 20 3.5 && infer smooth_T4_gap4_v3 3 4 2 20 ) &
wait
echo "$(date '+%F %T') all done"
