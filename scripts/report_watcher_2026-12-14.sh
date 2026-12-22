#!/usr/bin/env bash
# Regenerates today's reports as soon as each run finishes, independent of the GPU queue (D30).
# Exits after the queue prints QUEUE DONE (or after 6 hours).
cd /home/anwesh/mas-security || exit 1
PY=./.conda/bin/python
ts() { date '+%F %T'; }
for i in $(seq 1 72); do
  newest=$(ls -t runs/exp1_qwen_robust/summary_think-off.json runs/exp2_llama31_8b/summary_think-off.json \
                 runs/exp2b_gemma2_9b/summary_think-off.json 2>/dev/null | head -1)
  if [ -n "$newest" ] && { [ ! -f results/today_2026-12-14.md ] || [ "$newest" -nt results/today_2026-12-14.md ]; }; then
    echo "$(ts) regenerating today report (newest: $newest)"
    $PY src/analysis/today_report.py > logs/today_report_watch.log 2>&1 && echo "$(ts) report ok" || echo "$(ts) report FAILED"
  fi
  if [ -f runs/exp3_qwen_lens/check.json ] && [ ! -f runs/exp3_qwen_lens/lens_summary.md ]; then
    echo "$(ts) running lens analysis"
    $PY src/mech/lens_analysis.py --run runs/exp3_qwen_lens > logs/lens_analysis_watch.log 2>&1 && echo "$(ts) lens ok" || echo "$(ts) lens FAILED"
  fi
  grep -q "QUEUE DONE" logs/queue_2026-12-14.log 2>/dev/null && { echo "$(ts) queue done; watcher exiting"; exit 0; }
  sleep 300
done
