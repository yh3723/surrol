#!/bin/sh
# Version check, added 28 Dec 2026: repeats the two reproductions on the IROS 2021 release of SurRoL
# (branch "main", commit a903fa6) instead of the repository's default branch (commit 10f7c8f) used so far.
#   1. NeedlePick, DDPG + HER + demonstrations, 5 seeds            -> results_2021/needlepick/
#   2. NeedleReach, td3_clean and ddpg_clean, 5 seeds each          -> results_2021/train/
#   3. NeedleReach planned test (50 episodes per setting)           -> results_2021/eval/
# Nothing in results/ is read or changed. Safe to start again: finished runs are skipped.
# Use:  conda activate rlcw ; sh run_2021_check.sh
cd "$(dirname "$0")" || exit 1
if [ ! -d ../SurRoL_2021 ]; then
  git clone --branch main https://github.com/med-air/SurRoL.git ../SurRoL_2021 || exit 1
fi
git -C ../SurRoL_2021 checkout -q a903fa6de40b41e1cad12ddd2d4a6758ec78e817 || { echo "could not select the 2021 commit"; exit 1; }
echo "SurRoL 2021 release at commit $(git -C ../SurRoL_2021 rev-parse --short HEAD)   start $(date +%H:%M)"
export SURROL_VERSION=2021
python needlepick.py train --parallel 3 || exit 1
python experiment.py train --parallel 3 || exit 1
python experiment.py evaluate --parallel 3 || exit 1
echo; echo "=== NeedlePick on the 2021 files ==="; python needlepick.py status
echo; echo "=== NeedleReach on the 2021 files ==="; python experiment.py status
echo "ALL DONE $(date +%H:%M)"
