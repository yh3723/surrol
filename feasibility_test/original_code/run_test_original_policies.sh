#!/bin/bash
# Written 29 Dec 2026. Tests the 15 policies saved by the authors' training code (runs/) on our fixed test episodes
# (200 per policy; see test_original_policies.py). Trains nothing; about half an hour.
# Use:  caffeinate -i bash run_test_original_policies.sh
set -u
cd "$(dirname "$0")" || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate surrol37 || { echo "environment surrol37 not found: run setup_original_code.sh first"; exit 1; }
export ROSETTA_ADVERTISE_AVX=1 TMPDIR=/tmp KMP_DUPLICATE_LIB_OK=TRUE
while pgrep -f "run_needlepick_corrected.sh|run_additions.sh|run_reproduction_corrected.sh|experiment.py|needlepick.py|baselines.run" > /dev/null; do
  echo "$(date +%H:%M) another batch is still running; waiting 5 minutes"; sleep 300
done
echo "START $(date '+%d %b %H:%M')"
python test_original_policies.py
