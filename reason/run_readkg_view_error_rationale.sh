#!/usr/bin/env bash
set -euo pipefail

# Offline rationale analysis for the three READ-KG evidence views.
#
# Produces:
#   1) baseline failure type distribution
#   2) per-view complementary rescue statistics
#
# Usage:
#   bash run_readkg_view_error_rationale.sh {cwq|webqsp} {preflight|find_baseline|run}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
REASON="$ROOT/reason"
PYTHON="${PYTHON:-python}"
DATASET="${1:-}"
ACTION="${2:-}"
BASELINE_PRED="${BASELINE_PRED:-}"
BASELINE_FILTER_VIEW="${BASELINE_FILTER_VIEW:-}"
BASELINE_NAME="${BASELINE_NAME:-}"

case "$DATASET" in
  cwq)
    RET_DIR="${RET_DIR:-$ROOT/retrieve/cwq_entityref_gate_soft_May18-21:48:31}"
    VAL_RET="$RET_DIR/retrieval_result_val_top200.pth"
    VAL_PRED="${VAL_PRED:-logs/cwq_view_probe_val800_3view_real/predictions.jsonl}"
    OUT_PREFIX="${OUT_PREFIX:-logs/cwq_val_view_error_rationale}"
    ;;
  webqsp)
    RET_DIR="${RET_DIR:-$ROOT/retrieve/webqsp_entityref_gate_soft_May18-15:43:26}"
    VAL_RET="$RET_DIR/retrieval_result_val_top200.pth"
    VAL_PRED="${VAL_PRED:-logs/webqsp_view_probe_val_3view/predictions.jsonl}"
    OUT_PREFIX="${OUT_PREFIX:-logs/webqsp_val_view_error_rationale}"
    ;;
  *)
    echo "Usage: bash run_readkg_view_error_rationale.sh {cwq|webqsp} {preflight|find_baseline|run}" >&2
    exit 2
    ;;
esac

cd "$REASON"
mkdir -p logs

check_file() {
  local path="$1"
  if [[ -s "$path" ]]; then
    echo "OK   $path"
  else
    echo "MISS $path"
  fi
}

run_analysis() {
  baseline_args=(--baseline_view pathfirst)
  if [[ -n "$BASELINE_PRED" ]]; then
    baseline_args+=(--baseline_predictions "$BASELINE_PRED")
    baseline_args+=(--baseline_name "${BASELINE_NAME:-external_baseline}")
    if [[ -n "$BASELINE_FILTER_VIEW" ]]; then
      baseline_args+=(--baseline_filter_view "$BASELINE_FILTER_VIEW")
    fi
  fi

  "$PYTHON" experiments/analyze_view_error_rationale.py \
    --dataset "$DATASET" \
    --split val \
    "${baseline_args[@]}" \
    --failure_mode zero_f1 \
    --view "pathfirst=$VAL_PRED:1.0#view=pathfirst" \
    --view "minimal=$VAL_PRED:1.0#view=minimal" \
    --view "candidate=$VAL_PRED:1.0#view=candidate" \
    --retrieval "$VAL_RET" \
    --k 100 \
    --output_prefix "$OUT_PREFIX" \
    2>&1 | tee "${OUT_PREFIX}.log"
}

find_baseline() {
  "$PYTHON" - <<PY
import json
from pathlib import Path

dataset = "$DATASET"
roots = [Path("results/KGQA") / dataset / "SubgraphRAG", Path("logs")]
keywords = ("scored_100", "SubgraphRAG", "subgraphrag", "baseline")
rows = []
fallback_rows = []

def inspect(path):
    count = 0
    first = None
    views = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if first is None:
                first = record
            if record.get("view") is not None:
                views.add(str(record.get("view")))
            count += 1
            if count >= 5 and len(views) >= 3:
                break
    keys = ",".join(sorted(first.keys())[:12]) if first else ""
    return count, ",".join(sorted(views)) or "-", keys

for root in roots:
    if not root.exists():
        continue
    for path in root.rglob("*.jsonl"):
        text = str(path)
        low = text.lower()
        if "prediction" not in low and "predictions" not in low:
            continue
        name = path.name.lower()
        parent_parts = {part.lower() for part in path.parts}
        is_split_match = (
            "val" in parent_parts
            or "-val-" in name
            or "_val_" in name
            or name.startswith("val-")
            or name.startswith("val_")
        )
        if not is_split_match:
            continue
        try:
            count, views, keys = inspect(path)
        except Exception as exc:
            target = rows if any(key.lower() in low for key in keywords) else fallback_rows
            target.append((text, "ERR", "-", str(exc)))
            continue
        target = rows if any(key.lower() in low for key in keywords) else fallback_rows
        target.append((text, count, views, keys))

if not rows:
    print("No obvious SubgraphRAG val baseline found.")
    if fallback_rows:
        print("Other val prediction candidates:")
        print("path\\tfirst_rows_scanned\\tviews\\tkeys")
        for row in sorted(fallback_rows)[:80]:
            print("\\t".join(map(str, row)))
    else:
        print("Run this broader search on the server:")
        print("find results logs -type f -name '*predictions*.jsonl' | grep -Ei 'subgraphrag|scored_100|(^|[-_/])val([-_/]|$)'")
else:
    print("path\\tfirst_rows_scanned\\tviews\\tkeys")
    for row in sorted(rows):
        print("\\t".join(map(str, row)))
PY
}

case "$ACTION" in
  preflight)
    echo "=== view rationale inputs: $DATASET ==="
    check_file "$VAL_PRED"
    check_file "$VAL_RET"
    if [[ -n "$BASELINE_PRED" ]]; then
      check_file "$BASELINE_PRED"
      echo "BASELINE_NAME=${BASELINE_NAME:-external_baseline}"
      if [[ -n "$BASELINE_FILTER_VIEW" ]]; then
        echo "BASELINE_FILTER_VIEW=$BASELINE_FILTER_VIEW"
      fi
    else
      echo "BASELINE=pathfirst fallback from $VAL_PRED"
    fi
    echo
    echo "=== expected outputs ==="
    echo "${OUT_PREFIX}_error_type_distribution.csv"
    echo "${OUT_PREFIX}_error_type_patterns.csv"
    echo "${OUT_PREFIX}_view_complementarity.csv"
    echo "${OUT_PREFIX}_paper_summary.csv"
    echo "${OUT_PREFIX}_per_sample.csv"
    echo "${OUT_PREFIX}_summary.json"
    ;;
  find_baseline)
    find_baseline
    ;;
  run)
    run_analysis
    ;;
  *)
    echo "Usage: bash run_readkg_view_error_rationale.sh {cwq|webqsp} {preflight|find_baseline|run}" >&2
    exit 2
    ;;
esac
