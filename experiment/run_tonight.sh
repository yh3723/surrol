#!/bin/sh
# Long unattended batch, written 28 Dec 2026. Keep the Mac plugged in with the lid open.
#   Part 1 (about 2.5 to 3 h): version check on the IROS 2021 release of SurRoL  -> results_2021/
#   Part 2 (about 1.5 h):      three ablations of the critic's value estimate    -> results/train, results/eval_values
#   Part 3 (1 min):            tables and figures rebuilt from the logged files
# Safe to start again after an interruption: finished runs are skipped.
# Use:  conda activate rlcw ; caffeinate -i sh run_tonight.sh
cd "$(dirname "$0")" || exit 1
echo "START $(date '+%d %b %H:%M')"
sh run_2021_check.sh || echo "PART 1 STOPPED EARLY - see the messages above"
unset SURROL_VERSION
echo; echo "=== Part 2: value-estimate ablations (default-branch SurRoL files) ==="
python experiment.py train --parallel 3 && python experiment.py values --parallel 3 || echo "PART 2 STOPPED EARLY - see results/logs"
echo; echo "=== Part 3: tables and figures ==="
python make_figures.py
python experiment.py status
echo "EVERYTHING DONE $(date '+%d %b %H:%M')"
