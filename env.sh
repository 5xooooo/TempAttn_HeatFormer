# Environment for TempAttn_HeatFormer on the shared lab server.
#
#   source env.sh          # from anywhere; sets paths and Python
#
# It does not choose a GPU: pass --gpu N to each run (N = nvidia-smi number).
#
# Everything below can be overridden by exporting the variable before sourcing,
# e.g. `export BADMINTON_CROPS_ROOT=/my/crops; source env.sh`.
# The shared files are read-only for other accounts; nothing here writes to them.

HEATFORMER_SHARED=${HEATFORMER_SHARED:-/train-data-5-hdd/chenglin}

export HEATFORMER_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export HEATFORMER_BASE_DATA_DIR=${HEATFORMER_BASE_DATA_DIR:-$HEATFORMER_SHARED/heatformer_ws/HeatFormer/data/base_data}
export BADMINTON_CROPS_ROOT=${BADMINTON_CROPS_ROOT:-$HEATFORMER_SHARED/heatformer_finetune/crops_1103}
export HEATFORMER_CKPT=${HEATFORMER_CKPT:-$HEATFORMER_SHARED/heatformer_ws/HeatFormer/lib/models/pretrain/model_best_iter3.pth.tar}
HEATFORMER_VENV=${HEATFORMER_VENV:-$HEATFORMER_SHARED/heatformer_ws/venv}

# The server's glibc refuses torch 1.12's executable-stack libraries without this.
export GLIBC_TUNABLES=glibc.rtld.execstack=2
# Use the shared venv's python as `python` (same effect as `source venv/bin/activate`).
export VIRTUAL_ENV=$HEATFORMER_VENV
case ":$PATH:" in *":$HEATFORMER_VENV/bin:"*) ;; *) export PATH="$HEATFORMER_VENV/bin:$PATH" ;; esac

_heatformer_ok=1
for _p in "$HEATFORMER_BASE_DATA_DIR/SMPL_NEUTRAL.pkl" "$BADMINTON_CROPS_ROOT" "$HEATFORMER_CKPT" "$HEATFORMER_VENV/bin/python"; do
    if [ ! -e "$_p" ]; then echo "[env.sh] missing: $_p"; _heatformer_ok=0; fi
done

# GPU numbers given to --gpu / CUDA_VISIBLE_DEVICES follow nvidia-smi.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

echo "[env.sh] repo   $HEATFORMER_ROOT_DIR"
echo "[env.sh] python $(command -v python)"
[ $_heatformer_ok = 1 ] && echo "[env.sh] data, checkpoint and SMPL files found"
unset _p _heatformer_ok
