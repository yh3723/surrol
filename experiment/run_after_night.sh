#!/bin/sh
# Written 30 Dec 2026, 00:40. Waits until the night batch (run_night_29dec.sh) and every other job has finished, then
# starts run_needlepick_noise.sh if that script exists by then (Claude prepares and tests it during the night; if it
# is not ready, nothing is run).
# Use:  conda activate rlcw ; caffeinate -i sh run_after_night.sh
cd "$(dirname "$0")" || exit 1
while pgrep -f "run_night_29dec.sh|run_additions.sh|run_reproduction_corrected.sh|run_test_original_policies.sh|experiment.py|needlepick_tasks.py|baselines" >/dev/null; do
  echo "the night batch is still running, waiting 5 minutes ($(date '+%H:%M'))"; sleep 300
done
if [ -f run_needlepick_noise.sh ]; then
  echo "night batch finished; starting run_needlepick_noise.sh ($(date '+%d %b %H:%M'))"
  sh run_needlepick_noise.sh
else
  echo "night batch finished; nothing else was queued ($(date '+%d %b %H:%M'))"
fi
