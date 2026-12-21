#!/bin/bash
# Re-run of the 4 test inferences of the window sweep that failed on 2026-12-19 because /train-data-5-hdd was full.
# Outputs now go to /train-data1/chenglin/TempAttn_infer/<name>_all. Same commands as launch_window_1219.sh.
# GPU 2/3 start at once (when empty); GPU 0/1 join after the swap test ends. Each worker takes the next job.
cd /train-data-5-hdd/chenglin/TempAttn_HeatFormer
source env.sh > /dev/null
LOGS=outputs/runs/logs_1219
INF=/train-data1/chenglin/TempAttn_infer
Q=$LOGS/rerun_queue; mkdir -p $INF $Q
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")
JOBS=("smooth_T16_v3 seq 16 8 0" "control_smooth_gap2_v3 frame" "control_smooth_T4_v3 frame" "control_smooth_T4_gap2_v3 frame")

infer() {   # gpu name kind [T stride gap]
    local g=$1 n=$2 k=$3
    echo "$(date '+%F %T') start infer $n on GPU $g"
    if [ $k = seq ]; then
        python -u infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies 9999 \
            --weights outputs/runs/$n/best.pth --out $INF/${n}_all --gpu $g "${V3[@]}" \
            MODEL.TEMPORAL.SEQ_LEN $4 MODEL.TEMPORAL.WINDOW_STRIDE $5 MODEL.TEMPORAL.FRAME_GAP $6 > $LOGS/infer_$n.log 2>&1
    else
        python -u infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --max_rallies 9999 \
            --weights outputs/runs/$n/best.pth --out $INF/${n}_all --gpu $g "${V3[@]}" > $LOGS/infer_$n.log 2>&1
    fi
    local rc=$?
    echo "$(date '+%F %T') end   infer $n exit $rc npz=$(find $INF/${n}_all -name '*.npz' 2>/dev/null | wc -l) err=$(grep -c Error $LOGS/infer_$n.log)"
}
gpu_free() { [ $(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 500 ]; }
worker() {
    local g=$1
    while true; do
        local left=0
        for j in "${JOBS[@]}"; do set -- $j; [ -d $Q/$1 ] || left=1; done
        [ $left = 0 ] && return
        if gpu_free $g; then
            for j in "${JOBS[@]}"; do
                set -- $j
                if mkdir $Q/$1 2>/dev/null; then infer $g "$@"; continue 2; fi
            done
        fi
        sleep 120
    done
}
worker 2 & sleep 5; worker 3 &
( until [ $(grep -c " end " outputs/runs/swap_test_1219.out) -ge 2 ]; do sleep 60; done
  echo "$(date '+%F %T') swap test done"
  worker 0 & sleep 5; worker 1 & wait ) &
wait
echo "$(date '+%F %T') all done"
