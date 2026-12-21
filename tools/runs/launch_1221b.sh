#!/bin/bash
# Runs added 2026-12-21 after sweep1220_all (smooth_T4_gap4_v3 ties baseline_v3).
#   name                   GPU  from                          steps  T  gap    frames  question
#   smooth_T4_gap4_extend  3    smooth_T4_gap4_v3 last.pth    20000  4  0.4 s  +80k    160k frames, vs baseline_v3_extend
#   smooth_T4_gap8_v3      2    official weights              20000  4  0.8 s  80k     does a larger gap keep helping?
# The extend run uses --seed 1 (stage 1 used seed 0); Adam and the lr schedule restart.
# Each GPU first runs a 300-step test plus a 1-rally inference and goes on only if it passes.
cd /train-data-5-hdd/chenglin/TempAttn_HeatFormer
source env.sh > /dev/null
R=/train-data1/chenglin/TempAttn_runs; I=/train-data1/chenglin/TempAttn_infer; L=outputs/runs/logs_1221
mkdir -p $R/tests $I/tests $L
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")
SM=(MODEL.TEMPORAL.ATTENTION True LOSS.SMOOTH 3.5)
GAP4=(MODEL.TEMPORAL.SEQ_LEN 4 MODEL.TEMPORAL.WINDOW_STRIDE 2 MODEL.TEMPORAL.FRAME_GAP 20)
GAP8=(MODEL.TEMPORAL.SEQ_LEN 4 MODEL.TEMPORAL.WINDOW_STRIDE 2 MODEL.TEMPORAL.FRAME_GAP 40)
GAP4_INIT=$R/smooth_T4_gap4_v3/last.pth

train() {   # name gpu seed init(- for none) steps val_every lr_step root [extra opts...]
    local n=$1 g=$2 seed=$3 init=$4 st=$5 ve=$6 lrs=$7 root=$8; shift 8
    local ia=(); [ "$init" != "-" ] && ia=(--init_weights $init)
    echo "$(date '+%F %T') start train $n on GPU $g"
    python -u train_badminton.py --cfg configs/badminton_temporal.yaml --name $n --out_root $root --gpu $g --seed $seed \
        "${ia[@]}" --max_steps $st --val_every $ve --val_max 0 --workers 4 "${V3[@]}" \
        TRAIN.MAX_STEPS $st TRAIN.VAL_EVERY $ve TRAIN.LR_STEPS "[$lrs]" "$@" > $L/$n.log 2>&1
    local rc=$?
    echo "$(date '+%F %T') end   train $n exit $rc best=$([ -f $root/$n/best.pth ] && echo yes || echo no) err=$(grep -c Error $L/$n.log)"
    return $rc
}
infer() {   # name gpu max_rallies root out [extra opts...]
    local n=$1 g=$2 mr=$3 root=$4 out=$5; shift 5
    echo "$(date '+%F %T') start infer $n on GPU $g"
    python -u infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies $mr \
        --weights $root/$n/best.pth --out $out --gpu $g "${V3[@]}" "$@" > $L/infer_$n.log 2>&1
    local rc=$?
    echo "$(date '+%F %T') end   infer $n exit $rc npz=$(find $out -name '*.npz' 2>/dev/null | wc -l) err=$(grep -c Error $L/infer_$n.log)"
    return $rc
}
ok() { [ $(find $1 -name '*.npz' 2>/dev/null | wc -l) -ge 2 ]; }

(   train test_gap4_extend 3 1 $GAP4_INIT 300 150 225 $R/tests "${SM[@]}" "${GAP4[@]}" && \
    infer test_gap4_extend 3 1 $R/tests $I/tests/test_gap4_extend "${GAP4[@]}" && ok $I/tests/test_gap4_extend && \
    train smooth_T4_gap4_extend 3 1 $GAP4_INIT 20000 2000 15000 $R "${SM[@]}" "${GAP4[@]}" && \
    infer smooth_T4_gap4_extend 3 9999 $R $I/smooth_T4_gap4_extend_all "${GAP4[@]}" ) &
(   train test_T4_gap8 2 0 - 300 150 225 $R/tests "${SM[@]}" "${GAP8[@]}" && \
    infer test_T4_gap8 2 1 $R/tests $I/tests/test_T4_gap8 "${GAP8[@]}" && ok $I/tests/test_T4_gap8 && \
    train smooth_T4_gap8_v3 2 0 - 20000 2000 15000 $R "${SM[@]}" "${GAP8[@]}" && \
    infer smooth_T4_gap8_v3 2 9999 $R $I/smooth_T4_gap8_v3_all "${GAP8[@]}" ) &
wait
echo "$(date '+%F %T') all done"
