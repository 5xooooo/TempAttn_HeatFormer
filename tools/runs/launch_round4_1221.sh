#!/bin/bash
# Round 4 (2026-12-21): ablations of the winning setting (T4, 0.4 s gap) and a seed repeat of the main comparison.
# Every chain: stage 1 from the official weights (80k frames) -> stage 2 from stage 1's last.pth (+80k frames = 160k).
#   GPU  stage 1 (seed)                 stage 2 (seed)                     attention  smooth  note
#   0    control_smooth_T4_gap4_v3 (0)  control_smooth_T4_gap4_extend (1)  off        3.5     attention ablation
#   1    temporal_T4_gap4_v3 (0)        temporal_T4_gap4_extend (1)        on         0       smooth-loss ablation
#   2    smooth_T4_gap4_v3_s1 (1)       smooth_T4_gap4_s1_extend (2)       on         3.5     seed repeat of smooth_T4_gap4_*
#   3    baseline_v3_s1 (1)             baseline_v3_s1_extend (2)          single frame       seed repeat of baseline_v3_*
# Stage-1 test inference runs on the same GPU next to stage-2 training. Each GPU first runs a 300-step test plus a
# 1-rally inference of its stage-1 setting and goes on only if it passes.
cd /train-data-5-hdd/chenglin/TempAttn_HeatFormer
source env.sh > /dev/null
R=/train-data1/chenglin/TempAttn_runs; I=/train-data1/chenglin/TempAttn_infer; L=outputs/runs/logs_1221r4
mkdir -p $R/tests $I/tests $L
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")
GAP4=(MODEL.TEMPORAL.SEQ_LEN 4 MODEL.TEMPORAL.WINDOW_STRIDE 2 MODEL.TEMPORAL.FRAME_GAP 20)

train() {   # name gpu cfg seed init(- for none) steps val_every lr_step root [extra opts...]
    local n=$1 g=$2 cfg=$3 seed=$4 init=$5 st=$6 ve=$7 lrs=$8 root=$9; shift 9
    local ia=(); [ "$init" != "-" ] && ia=(--init_weights $init)
    echo "$(date '+%F %T') start train $n on GPU $g"
    python -u train_badminton.py --cfg configs/badminton_$cfg.yaml --name $n --out_root $root --gpu $g --seed $seed \
        "${ia[@]}" --max_steps $st --val_every $ve --val_max 0 --workers 4 "${V3[@]}" \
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

chain() {   # gpu cfg test_name s1_name s2_name s1_seed s2_seed steps val_every lr_step [extra opts...]
    local g=$1 cfg=$2 tn=$3 n1=$4 n2=$5 sd1=$6 sd2=$7 st=$8 ve=$9 lrs=${10}; shift 10
    local io=(); [ "$cfg" = temporal ] && io=("${GAP4[@]}")
    train $tn $g $cfg $sd1 - 300 150 225 $R/tests "$@" && \
    infer $tn $g $cfg 1 $R/tests $I/tests/$tn "${io[@]}" && ok $I/tests/$tn || return 1
    train $n1 $g $cfg $sd1 - $st $ve $lrs $R "$@" || return 1
    infer $n1 $g $cfg 9999 $R $I/${n1}_all "${io[@]}" &
    train $n2 $g $cfg $sd2 $R/$n1/last.pth $st $ve $lrs $R "$@" && \
    infer $n2 $g $cfg 9999 $R $I/${n2}_all "${io[@]}"
    wait
}

chain 0 temporal test_ctrl_sm_gap4 control_smooth_T4_gap4_v3 control_smooth_T4_gap4_extend 0 1 20000 2000 15000 \
    MODEL.TEMPORAL.ATTENTION False LOSS.SMOOTH 3.5 "${GAP4[@]}" &
chain 1 temporal test_temporal_gap4 temporal_T4_gap4_v3 temporal_T4_gap4_extend 0 1 20000 2000 15000 \
    MODEL.TEMPORAL.ATTENTION True LOSS.SMOOTH 0.0 "${GAP4[@]}" &
chain 2 temporal test_gap4_s1 smooth_T4_gap4_v3_s1 smooth_T4_gap4_s1_extend 1 2 20000 2000 15000 \
    MODEL.TEMPORAL.ATTENTION True LOSS.SMOOTH 3.5 "${GAP4[@]}" &
chain 3 baseline test_base_s1 baseline_v3_s1 baseline_v3_s1_extend 1 2 40000 2000 30000 &
wait
echo "$(date '+%F %T') all done"
