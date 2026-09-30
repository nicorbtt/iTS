#!/bin/bash
# State of a run's jobs and the tail of its most recent logs.
#
#   cluster/status.sh [run_id] [lines]     default: the last run deployed from here, 20 lines
source "$(dirname "$0")/_common.sh"

RUN_ID=${1:-}
if [ -z "$RUN_ID" ]; then
    [ -f "$CLUSTER_DIR/.runs.log" ] || { echo "no runs deployed from this machine yet" >&2; exit 1; }
    RUN_ID=$(tail -1 "$CLUSTER_DIR/.runs.log" | cut -f1)
fi
LINES=${2:-20}
RUN_DIR="$ITS_ROOT/runs/$RUN_ID"

remote "RUN_DIR='$RUN_DIR' LINES='$LINES' bash -s" <<'EOF'
echo "==== $RUN_DIR"
if [ ! -f "$RUN_DIR/jobids" ]; then echo "deployed, never submitted"; exit 0; fi
ids=$(cut -d' ' -f1 "$RUN_DIR/jobids" | paste -sd, -)
echo "==== jobs: $ids"
sacct -j "$ids" -X --format=JobID%-20,JobName%-24,State%-12,Elapsed,ExitCode,NodeList%-12 \
    | awk 'NR<=2 || /RUNNING|PENDING/ || /FAILED|TIMEOUT|CANCELLED|OUT_OF_ME|NODE_FAIL/ {print; next} {done++} END {if (done) print "  (+" done " completed tasks not shown)"}'
echo
echo "==== state counts"
sacct -j "$ids" -X -n --format=State%-20 | sort | uniq -c
for f in $(ls -t "$RUN_DIR"/logs/* 2>/dev/null | head -2); do
    echo; echo "==== tail $f"; tail -n "$LINES" "$f"
done
EOF
