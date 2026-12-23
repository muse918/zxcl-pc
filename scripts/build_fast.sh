#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${ZXCL_DATA_DIR:-"$ROOT/data"}
GRAPH=${GRAPH_BIN:-"$DATA/graph.bin"}
BACK=${FAST_BACKWARD_DIR:-"$DATA/backward_fast_v1"}
RAW=${PRUNED_DIR:-"$DATA/forward_pruned"}
PACKED=${PACKED_DIR:-"$DATA/forward_packed_v1"}
STAGE=${1:-plan}
if [[ "$STAGE" == packed ]]; then
  export ZXCL_PACKED=1
  STAGE=all
elif [[ "$STAGE" == lean ]]; then
  export ZXCL_PACKED=1
  BACK=${ZXCL_SCRATCH_DIR:-"$ROOT/work"}
fi
OUT=$RAW
if [[ ${ZXCL_PACKED:-0} == 1 ]]; then OUT=$PACKED; fi
case "$STAGE" in
  reuse|verify|plan) exec python3 "$ROOT/scripts/reuse_mdp.py" "$STAGE" "${@:2}" ;;
  pack|unpack|check-packed) ;;
  prune-original) BACK=${BACKWARD_DIR:-"$DATA/backward"} ;;
  expand-[0-9]) OUT=${FAST_EXPORT_DIR:-"$DATA/backward_export"} ;;
  step-[0-9]) export ZXCL_STEP_FROM=${ZXCL_STEP_FROM:-"$OUT"}
              OUT=${FAST_STEP_DIR:-"$DATA/forward_step"} ;;
  all|lean|backward|prune|check) ;;
  *) echo "usage: $0 {plan|reuse|verify|lean|packed|pack|unpack|check-packed|all|backward|prune|prune-original|check|expand-K|step-K}" >&2; exit 2 ;;
esac
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-6}
export ZXCL_BUILD_MIB=${ZXCL_BUILD_MIB:-$((${PRUNE_HOT_CAP_GIB:-8} * 1024))}
if [[ -z ${SOLVER_BIN:-} ]]; then
  cargo build --manifest-path "$ROOT/Cargo.toml" --release --locked --bin zxcl
  SOLVER_BIN="$ROOT/target/release/zxcl"
fi
case "$STAGE" in
  pack) exec "$SOLVER_BIN" pack-pruned "$RAW" "$PACKED" "${@:2}" ;;
  unpack) exec "$SOLVER_BIN" unpack-pruned "$PACKED" "${UNPACKED_DIR:-"$DATA/forward_export"}" "${@:2}" ;;
  check-packed) exec "$SOLVER_BIN" check-packed "$PACKED" "${@:2}" ;;
esac
[[ -s "$GRAPH" ]] || { echo "missing graph $GRAPH. Run scripts/download_graph.sh" >&2; exit 1; }
exec "$SOLVER_BIN" build-fast "$GRAPH" "$BACK" "$OUT" "$STAGE"
