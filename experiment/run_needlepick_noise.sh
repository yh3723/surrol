#!/bin/sh
# Written 30 Dec 2026. Exploratory addition, NOT required by the rule of 27 Dec (see RUN_NOTES.md, 30 Dec):
# NeedlePick policies trained with jitter of 2 mm, then of 1 mm, on the needle position (NP_TRAIN_JIT), corrected code,
# IROS 2021 release, 5 seeds, 100,000 steps; then the tests with position errors and the plane/height test,
# as for the policies trained without error. Results: results_2021/needlepick_sharednorm_jit2/ and _jit1/. About 4.5 hours.
# Finished parts are skipped. Use:  conda activate rlcw ; caffeinate -i sh run_needlepick_noise.sh
cd "$(dirname "$0")" || exit 1
while pgrep -f "run_night_29dec.sh|run_additions.sh|run_reproduction_corrected.sh|run_test_original_policies.sh|experiment.py|needlepick_tasks.py|baselines" >/dev/null; do
  echo "another job is still running, waiting 5 minutes ($(date '+%H:%M'))"; sleep 300
done
export SURROL_VERSION=2021 NP_NORM=shared
echo "START $(date '+%d %b %H:%M')"
for level in 2 1; do                      # 2 mm: the level of the design of 27 Dec; 1 mm: added 30 Dec (see RUN_NOTES.md)
  export NP_TRAIN_JIT=$level
  echo; echo "=== training jitter: $level mm ==="
  python needlepick.py train --parallel 3 || exit 1
  python needlepick.py status
  python needlepick.py evaluate --parallel 3 || exit 1
  python needlepick.py axes --parallel 3 || exit 1
done
unset SURROL_VERSION NP_NORM NP_TRAIN_JIT
echo; echo "=== tables and figures (reads the saved files only) ==="
python make_figures.py --results results_2021
python make_comparison.py
echo "NEEDLEPICK WITH NOISE DONE $(date '+%d %b %H:%M')"
