#!/bin/sh
# Written 29 Dec 2026. NeedlePick with the corrected goal normalisation (NP_NORM=shared, see needlepick.py), on both
# versions of the simulator: the IROS 2021 release first, then the default-branch files. For each version:
#   training, 5 seeds (DDPG + HER + demonstrations, 100,000 steps, 200 test episodes),
#   the tests with position errors (hypotheses N1 to N3, unchanged) and the plane/height test.
# Results go to results_2021/needlepick_sharednorm/ and results/needlepick_sharednorm/.
# The earlier results (needlepick/) are not read or changed. Finished parts are skipped.
# At the end: all tables and figures are rebuilt for both versions, and make_comparison.py writes the comparison tables.
# Use:  conda activate rlcw ; caffeinate -i sh run_needlepick_corrected.sh
cd "$(dirname "$0")" || exit 1
# Waits until no other training or test job of this project is running (two jobs at once make both slow).
while pgrep -f "run_2021_full.sh|run_tonight.sh|run_original_code.sh|experiment.py|baselines.run" >/dev/null; do
  echo "another job is still running, waiting 5 minutes ($(date '+%H:%M'))"; sleep 300
done
export NP_NORM=shared
echo "START $(date '+%d %b %H:%M')"
for v in 2021 default; do
  if [ "$v" = 2021 ]; then export SURROL_VERSION=2021; else unset SURROL_VERSION; fi
  echo; echo "=== simulator files: $v ==="
  python needlepick.py train --parallel 3 || exit 1
  python needlepick.py status
  python needlepick.py evaluate --parallel 3 || exit 1
  python needlepick.py axes --parallel 3 || exit 1
done
unset SURROL_VERSION NP_NORM
echo; echo "=== tables and figures (reads the saved files only) ==="
python make_figures.py
python make_figures.py --results results_2021
python make_comparison.py
echo "CORRECTED NEEDLEPICK DONE $(date '+%d %b %H:%M')"
