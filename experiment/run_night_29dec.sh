#!/bin/sh
# Written 29 Dec 2026. Runs the three batches prepared on 29 Dec one after the other (each waits for any job that is
# still running, skips what is already finished, and can be repeated):
#   1. run_additions.sh               exploratory additions E1 to E5 (about 6 hours)
#   2. run_reproduction_corrected.sh  the other cells of the reproduction table, corrected (about 4 hours)
#   3. feasibility_test/original_code/run_test_original_policies.sh   the authors'-code policies on our test episodes (about half an hour)
# Use:  conda activate rlcw ; caffeinate -i sh run_night_29dec.sh
cd "$(dirname "$0")" || exit 1
while pgrep -f "run_additions.sh" >/dev/null; do
  echo "run_additions.sh is already running elsewhere, waiting 5 minutes ($(date '+%H:%M'))"; sleep 300
done
sh run_additions.sh || echo "*** run_additions.sh stopped with an error; continuing with the next batch ***"
sh run_reproduction_corrected.sh || echo "*** run_reproduction_corrected.sh stopped with an error; continuing ***"
bash ../feasibility_test/original_code/run_test_original_policies.sh || echo "*** the test of the authors' policies stopped with an error ***"
python make_comparison.py
echo "NIGHT OF 29 DEC DONE $(date '+%d %b %H:%M')"
