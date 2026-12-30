#!/bin/sh
# Written 30 Dec 2026 (see RUN_NOTES.md, 30 Dec 10:45). NeedlePick trained with three more sizes of jitter on the
# needle position: 0.01 mm (a control: should give the result of training without jitter if the code path is
# sound), 0.25 mm and 0.5 mm. Corrected code, IROS 2021 release, 5 seeds each, 100,000 steps, with the 200-episode
# test without error at the end of each run. No tests with position errors. About 2 hours.
# Results: results_2021/needlepick_sharednorm_jit0.01/, _jit0.25/, _jit0.5/; table needlepick_training_jitter_levels.csv.
# Finished runs are skipped. Use:  conda activate rlcw ; caffeinate -i sh run_needlepick_noise_levels.sh
cd "$(dirname "$0")" || exit 1
while pgrep -f "run_night_29dec.sh|run_needlepick_noise.sh|run_after_night.sh|experiment.py|needlepick_tasks.py|baselines" >/dev/null; do
  echo "another job is still running, waiting 5 minutes ($(date '+%H:%M'))"; sleep 300
done
export SURROL_VERSION=2021 NP_NORM=shared
echo "START $(date '+%d %b %H:%M')"
for level in 0.01 0.25 0.5; do
  export NP_TRAIN_JIT=$level
  echo; echo "=== training jitter: $level mm ==="
  python needlepick.py train --parallel 3 || exit 1
done
unset SURROL_VERSION NP_NORM NP_TRAIN_JIT
echo; echo "=== tables and figures (reads the saved files only) ==="
python make_figures.py --results results_2021
echo "NOISE LEVELS DONE $(date '+%d %b %H:%M')"
