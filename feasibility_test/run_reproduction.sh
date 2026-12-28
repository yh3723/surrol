#!/bin/sh
# Reproduction runs added 28 Dec 2026. They complete the table "without / with demonstrations" for the two
# grasping tasks, with 5 seeds in every cell (authors' settings, 100,000 steps, script train_surrol_herdemo.py):
#   GauzeRetrieve with demonstrations     seeds 0-4   (new)
#   NeedlePick without demonstrations     seeds 0-4   (new)
#   GauzeRetrieve without demonstrations  seeds 3-4   (seeds 0-2 were run on 26 Dec)
# Runs 3 at a time; a run whose result file is already complete is skipped. Usage: sh run_reproduction.sh
cd "$(dirname "$0")" || exit 1
{
for s in 0 1 2 3 4; do echo "gauzeretrieve $s herdemo"; done
for s in 0 1 2 3 4; do echo "needlepick $s her"; done
for s in 3 4; do echo "gauzeretrieve $s her"; done
} | xargs -P 3 -L 1 sh -c '
  task=$0; seed=$1; kind=$2
  if [ "$kind" = her ]; then extra="--n_demos 0 --batch 256 --random_eps 0.3 --noise_eps 0.2"; else extra=""; fi
  out="${task}_ddpg${kind}_seed${seed}.csv"
  if [ -f "$out" ] && [ "$(wc -l < "$out")" -ge 21 ]; then echo "skip  $out (already complete)"; exit 0; fi
  echo "start $task seed $seed ($kind)  $(date +%H:%M)"
  python train_surrol_herdemo.py --task $task --algo ddpg --seed $seed $extra > "${task}_ddpg${kind}_seed${seed}.log" 2>&1
  echo "done  $task seed $seed ($kind)  $(date +%H:%M)  last check: $(tail -1 "$out")"
'
echo "ALL DONE $(date +%H:%M)"
