#!/bin/bash
# Extend runs (2026-12-21): continue a finished run from its own last.pth for 80k more frames, so that
# single-frame and temporal models both end at 160k frames from the official weights.
#   name                    from (last.pth)               stage 2                    total updates  frames
#   baseline_v3_extend      baseline_v3 (40k x 2 random)  40000 steps x 2 random     80k            160k
#   smooth_T4_gap2_extend   smooth_T4_gap2_v3 (20k x T4)  20000 steps x T4, 0.2 s    40k            160k
# Checkpoints hold weights only: Adam and the lr schedule restart (lr 1e-5, x0.2 at 3/4 of stage 2).
# Stage 2 uses --seed 1 so it does not replay the data order of stage 1 (seed 0).
# Each GPU first runs a 300-step test plus a 1-rally inference and goes on only if it passes.
cd /train-data-5-hdd/chenglin/TempAttn_HeatFormer
source env.sh > /dev/null
R=/train-data1/chenglin/TempAttn_runs; I=/train-data1/chenglin/TempAttn_infer; L=outputs/runs/logs_1221
mkdir -p $R/tests $I/tests $L
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")
BASE_INIT=/train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/outputs/runs/baseline_v3/last.pth
T4_INIT=outputs/runs/smooth_T4_gap2_v3/last.pth
T4=(MODEL.TEMPORAL.SEQ_LEN 4 MODEL.TEMPORAL.WINDOW_STRIDE 2 MODEL.TEMPORAL.FRAME_GAP 10)

train() {   # name gpu cfg init steps val_every lr_step root [extra opts...]
    local n=$1 g=$2 cfg=$3 init=$4 st=$5 ve=$6 lrs=$7 root=$8; shift 8
    echo "$(date '+%F %T') start train $n on GPU $g"
    python -u train_badminton.py --cfg configs/badminton_$cfg.yaml --name $n --out_root $root --gpu $g --seed 1 \
        --init_weights $init --max_steps $st --val_every $ve --val_max 0 --workers 4 "${V3[@]}" \
        TRAIN.MAX_STEPS $st TRAIN.VAL_EVERY $ve TRAIN.LR_STEPS "[$lrs]" "$@" > $L/$n.log 2>&1
    local rc=$?
    echo "$(date '+%F %T') end   train $n exit $rc best=$([ -f $root/$n/best.pth ] && echo yes || echo no) err=$(grep -c Error $L/$n.log)"
    return $rc
}
infer() {   # name gpu cfg max_rallies root out [extra opts...]
    local n=$1 g=$2 cfg=$3 mr=$4 root=$5 out=$6; shift 6
    echo "$(date '+%F %T') start infer $n on GPU $g"
    python -u infer_badminton.py --cfg configs/badminton_$cfg.yaml --split test --max_rallies $mr \
        --weights $root/$n/best.pth --out $out --gpu $g "${V3[@]}" "$@" > $L/infer_$n.log 2>&1
    local rc=$?
    echo "$(date '+%F %T') end   infer $n exit $rc npz=$(find $out -name '*.npz' 2>/dev/null | wc -l) err=$(grep -c Error $L/infer_$n.log)"
    return $rc
}
ok() { [ $(find $1 -name '*.npz' 2>/dev/null | wc -l) -ge 2 ]; }

(   train test_base_extend 0 baseline $BASE_INIT 300 150 225 $R/tests && \
    infer test_base_extend 0 baseline 1 $R/tests $I/tests/test_base_extend && ok $I/tests/test_base_extend && \
    train baseline_v3_extend 0 baseline $BASE_INIT 40000 2000 30000 $R && \
    infer baseline_v3_extend 0 baseline 9999 $R $I/baseline_v3_extend_all ) &
(   train test_T4_extend 1 temporal $T4_INIT 300 150 225 $R/tests MODEL.TEMPORAL.ATTENTION True LOSS.SMOOTH 3.5 "${T4[@]}" && \
    infer test_T4_extend 1 temporal 1 $R/tests $I/tests/test_T4_extend "${T4[@]}" && ok $I/tests/test_T4_extend && \
    train smooth_T4_gap2_extend 1 temporal $T4_INIT 20000 2000 15000 $R MODEL.TEMPORAL.ATTENTION True LOSS.SMOOTH 3.5 "${T4[@]}" && \
    infer smooth_T4_gap2_extend 1 temporal 9999 $R $I/smooth_T4_gap2_extend_all "${T4[@]}" ) &
wait
echo "$(date '+%F %T') all done"
