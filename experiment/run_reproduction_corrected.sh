#!/bin/sh
# Written 29 Dec 2026. The other cells of the reproduction table with the corrected goal normalisation
# (needlepick_tasks.py with NP_NORM=shared; see RUN_NOTES.md, entries of 29 Dec):
#   GauzeRetrieve with demonstrations, GauzeRetrieve without, NeedlePick without  -  5 seeds each, 100,000 steps,
#   200 test episodes per seed, on the IROS 2021 release first and then on the default-branch files.
# (NeedlePick with demonstrations is done by run_needlepick_corrected.sh.)
# The first versions of these cells (feasibility_test/*.csv, 26 to 28 Dec) are not read or changed.
# Finished runs are skipped, so the command can be repeated.
# Use:  conda activate rlcw ; caffeinate -i sh run_reproduction_corrected.sh
cd "$(dirname "$0")" || exit 1
while pgrep -f "run_needlepick_corrected.sh|run_additions.sh|run_2021_full.sh|experiment.py|baselines.run" >/dev/null; do
  echo "another job is still running, waiting 5 minutes ($(date '+%H:%M'))"; sleep 300
done
export NP_NORM=shared
echo "START $(date '+%d %b %H:%M')"
for v in 2021 default; do
  if [ "$v" = 2021 ]; then export SURROL_VERSION=2021; else unset SURROL_VERSION; fi
  for cell in "gauzeretrieve 1" "gauzeretrieve 0" "needlepick 0"; do
    set -- $cell
    echo; echo "=== simulator files: $v | task: $1 | demonstrations: $2 ==="
    NP_TASK=$1 NP_DEMOS=$2 python needlepick_tasks.py train --parallel 3 || exit 1
  done
done
unset SURROL_VERSION NP_NORM
echo; echo "=== tables and figures (reads the saved files only) ==="
python make_figures.py
python make_figures.py --results results_2021
python make_comparison.py
echo "REPRODUCTION CORRECTED DONE $(date '+%d %b %H:%M')"
