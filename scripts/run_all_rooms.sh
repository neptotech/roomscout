#!/bin/bash
# Run the four rooms one after another for one seed (each run writes its own
# overview, map, timeline and video), then a combined report for all four.
#   ./scripts/run_all_rooms.sh 42            # headless
#   GUI=true ./scripts/run_all_rooms.sh 42   # with Gazebo + RViz windows
# Results: ~/roomscout_maps/<room>_seed<seed>_<time>/ and report_seed<seed>_<time>/
SEED=${1:-42}
GUI=${GUI:-false}
OUT="$HOME/roomscout_maps"
mkdir -p "$OUT"
for W in living_room bedroom kitchen baby_room; do
  echo "=== $W  seed $SEED  (gui=$GUI) ==="
  # CPU snapshot every 5 s, handy to see if the laptop was the bottleneck
  (top -b -d 5 -n 180 -w 160 -o %CPU | awk '/^top -/{n=0} n++<18' \
      > "$OUT/cpu_${W}_seed${SEED}.log") &
  TOP=$!
  timeout 1200 ros2 launch roomscout_autonomy roomscout.launch.py \
      world:=$W seed:=$SEED gui:=$GUI rviz:=$GUI
  kill $TOP 2>/dev/null; pkill -f "top -b -d 5 -n 180" 2>/dev/null
  pkill -f "gz sim" 2>/dev/null; sleep 3
done
echo; echo "=== Summaries ==="
for f in $(ls -t "$OUT"/*_seed${SEED}_*/clearance_summary.json | head -4); do
  echo "$f"; cat "$f"; echo
done

# Combined report. Ground truth is only used here, after the runs.
TEST="$(cd "$(dirname "$(readlink -f "$0")")/../test" && pwd)"
RUNS=$(ls -td "$OUT"/*_seed${SEED}_*/ | head -4)
REPORT="$OUT/report_seed${SEED}_$(date +%Y%m%d_%H%M%S)"
echo; echo "=== Analysis -> $REPORT ==="
python3 "$TEST/run_report.py" $RUNS -o "$REPORT"
python3 "$TEST/reach_report.py" $RUNS -o "$REPORT/rule_boundaries.png"
for R in $RUNS; do cp "$R"/*.mp4 "$REPORT/" 2>/dev/null; done
for R in $RUNS; do
  python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print('%-28s %s  %.1f%%  objects %.3f m  fixed %.3f m' % (sys.argv[2], s['verdict'], s['true_coverage_pct'], s['min_clearance_foreign'], s['min_clearance_fixed']))" "$R/clearance_summary.json" "$(basename "$R")" 2>/dev/null
done
echo "open $REPORT"
