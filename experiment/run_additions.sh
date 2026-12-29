#!/bin/sh
# Written 29 Dec 2026. Exploratory additions (see RUN_NOTES.md, entry of 29 Dec 13:00, written before this ran).
# They answer questions an outside reader would ask; none of them changes an earlier result file.
#   A. Default-branch files, tests only (policies of 27-28 Dec): the two TD3 ablations that had been tested without
#      error only (no target noise; no delay) and the running-mean filter on td3_jit5 and ddpg_clean policies.
#   B. IROS 2021 release: 40 new training runs (5 seeds each): td3_notargetnoise, td3_delay1, ddpg_nocap,
#      ddpg_jit2, ddpg_jit5, td3_off2, td3_off5 (50,000 steps) and td3_clean_100k (100,000 steps);
#      then the value-estimate test and the same tests as in A for all of them.
# All tests use the 200-episode confirmation test set. Finished parts are skipped, so the command can be repeated.
# Use:  conda activate rlcw ; caffeinate -i sh run_additions.sh
cd "$(dirname "$0")" || exit 1
while pgrep -f "run_needlepick_corrected.sh|run_2021_full.sh|needlepick.py|baselines.run" >/dev/null; do
  echo "another job is still running, waiting 5 minutes ($(date '+%H:%M'))"; sleep 300
done
echo "START $(date '+%d %b %H:%M')"
echo; echo "=== A. default-branch files: tests only ==="
unset SURROL_VERSION ONLY_CONDS
python experiment.py additions --parallel 3 || exit 1
echo; echo "=== B. IROS 2021 release: training, then tests ==="
export SURROL_VERSION=2021
export ONLY_CONDS=td3_clean,ddpg_clean,td3_jit2,td3_jit5,td3_1critic,td3_notargetnoise,td3_delay1,ddpg_nocap,ddpg_jit2,ddpg_jit5,td3_off2,td3_off5,td3_clean_100k
python experiment.py train --parallel 3 || exit 1
python experiment.py values --parallel 3 || exit 1
python experiment.py additions --parallel 3 || exit 1
python experiment.py status
unset SURROL_VERSION ONLY_CONDS
echo; echo "=== tables and figures (reads the saved files only) ==="
python make_figures.py
python make_figures.py --results results_2021
python make_comparison.py
echo "ADDITIONS DONE $(date '+%d %b %H:%M')"
