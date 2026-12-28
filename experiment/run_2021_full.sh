#!/bin/sh
# Written 29 Dec 2026. Repeats the whole NeedleReach study on the IROS 2021 release of SurRoL (SurRoL_2021/, commit
# a903fa6), so that every NeedleReach result exists on both versions of the simulator:
#   training of td3_jit2, td3_jit5 and td3_1critic (td3_clean and ddpg_clean are already there),
#   the planned 50-episode test, the 200-episode confirmation test, the plane/height test and the example traces.
# Same code, same hypotheses (H1 to H3), same seeds and error draws as on the default-branch files.
# Everything goes to results_2021/. Nothing in results/ is read or changed. Finished parts are skipped.
# Use:  conda activate rlcw ; caffeinate -i sh run_2021_full.sh
cd "$(dirname "$0")" || exit 1
export SURROL_VERSION=2021 ONLY_CONDS=td3_clean,ddpg_clean,td3_jit2,td3_jit5,td3_1critic
echo "START $(date '+%d %b %H:%M')"
python experiment.py train --parallel 3 || exit 1
python experiment.py evaluate --parallel 3 || exit 1
python experiment.py confirm --parallel 3 || exit 1
python experiment.py axes --parallel 3 || exit 1
python experiment.py trace --parallel 3 || exit 1
python experiment.py status
echo "2021 FULL STUDY DONE $(date '+%d %b %H:%M')"
