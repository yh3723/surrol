#!/bin/bash
# Cross-check with the SurRoL authors' own training code (OpenAI Baselines, TensorFlow 1.14, SurRoL branch main).
# Written 28 Dec 2026. Needs the environment made by setup_original_code.sh.
#   A. NeedleReach, HER, seeds 0-4: the settings of the authors' run/her_ecmreach.sh with the task name changed
#      (the repository has no NeedleReach script).
#   B. NeedlePick, HER + demonstrations, seeds 0-4: the authors' run/herdemo_needlepick.sh, every setting unchanged;
#      100 demonstrations made once by the authors' surrol/data/data_generation.py. In public Baselines the
#      command's --batch_size=1024 has no effect (see run_baselines.py), so these runs train with batches of 256,
#      of which 128 are demonstration samples.
#   C. As B, with the batch size forced to the 1024 that the command names (128 of them demonstration samples).
# Each run: 100,000 steps = 50 epochs; success on 20 test episodes after every epoch is in <run>/progress.csv.
# Three runs at a time. Finished runs are skipped, so the same command can be started again after an interruption.
# Use:  caffeinate -i bash run_original_code.sh
set -u
cd "$(dirname "$0")" || exit 1
HERE="$(pwd)"; ENV=surrol37
EPOCH_STEPS=2000; STEPS="${ORIG_STEPS:-1e5}"; SEEDS="${ORIG_SEEDS:-0 1 2 3 4}"; PAR="${ORIG_PARALLEL:-3}"; OUT="${ORIG_OUT:-$HERE/runs}"
if [ -z "${ORIG_NO_CONDA:-}" ]; then
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$ENV" || { echo "environment $ENV not found: run setup_original_code.sh first"; exit 1; }
fi
export ROSETTA_ADVERTISE_AVX=1 TMPDIR=/tmp KMP_DUPLICATE_LIB_OK=TRUE HERE OUT STEPS

# wait for any other batch of this project to finish, so that the runs do not slow each other down
while pgrep -f "run_tonight.sh|run_2021_check.sh|run_reproduction.sh|experiment.py|needlepick.py|train_surrol" > /dev/null; do
  echo "$(date +%H:%M) another batch is still running; waiting 5 minutes"; sleep 300
done
echo "START $(date '+%d %b %H:%M')"
mkdir -p "$OUT"
python -c "import tensorflow as tf, gym, numpy, pybullet, baselines, surrol, platform; print('python', platform.python_version(), platform.machine(), '| tensorflow', tf.__version__, '| gym', gym.__version__, '| numpy', numpy.__version__)" 2>/dev/null | tee "$OUT/versions.txt"
python -m pip freeze > "$OUT/pip_freeze.txt" 2>/dev/null

DEMO="$(python -c 'import os, surrol; print(os.path.join(list(surrol.__path__)[0], "data", "demo", "data_NeedlePick-v0_random_100.npz"))' 2>/dev/null)"
[ -n "$DEMO" ] || { echo "could not locate the SurRoL package"; exit 1; }
if [ ! -f "$DEMO" ]; then
  echo "making 100 NeedlePick demonstrations with the authors' script"
  python "$HERE/make_demos.py" --env NeedlePick-v0 > "$OUT/make_demos.log" 2>&1 || { echo "demonstrations FAILED, see runs/make_demos.log"; tail -5 "$OUT/make_demos.log"; exit 1; }
  tail -2 "$OUT/make_demos.log"
fi
cp "$DEMO" "$OUT/" && (cd "$OUT" && (md5 -q "$(basename "$DEMO")" 2>/dev/null || md5sum "$(basename "$DEMO")") > demo_file_md5.txt)
export DEMO

one_run() {   # $1 = task (reach|pick|pick1024), $2 = seed
  task=$1; seed=$2
  unset ORIG_FORCE_BATCH
  case "$task" in
    reach)    name="needlereach_her_seed$seed" ;;
    pick)     name="needlepick_herdemo_seed$seed" ;;
    pick1024) name="needlepick_herdemo_batch1024_seed$seed"; export ORIG_FORCE_BATCH=1024 ;;
  esac
  dir="$OUT/$name"
  want=$(python -c "print(int(float('$STEPS')) // 2000 + 1)")
  if [ -f "$dir/progress.csv" ] && [ "$(wc -l < "$dir/progress.csv")" -ge "$want" ]; then echo "skip  $name (already complete)"; return 0; fi
  rm -rf "$dir"; mkdir -p "$dir"
  echo "start $name  $(date +%H:%M)"
  if [ "$task" = reach ]; then
    python "$HERE/run_baselines.py" --num_env=2 --alg=her --env=NeedleReach-v0 --num_timesteps=$STEPS \
      --save_path="$dir/policy" --log_path="$dir" --n_cycles=20 --seed=$seed > "$dir/console.log" 2>&1
  else
    python "$HERE/run_baselines.py" --num_env=2 --alg=her --env=NeedlePick-v0 --num_timesteps=$STEPS --policy_save_interval=5 \
      --demo_file="$DEMO" --save_path="$dir/policy" \
      --bc_loss=1 --q_filter=1 --num_demo=100 --demo_batch_size=128 --prm_loss_weight=0.001 --aux_loss_weight=0.0078 \
      --n_cycles=20 --batch_size=1024 --random_eps=0.1 --noise_eps=0.1 \
      --log_path="$dir" --seed=$seed > "$dir/console.log" 2>&1
  fi
  code=$?
  last=$(python - "$dir/progress.csv" <<'PY' 2>/dev/null
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print("epochs %d, last test success %.2f, best %.2f" % (len(rows), float(rows[-1]["test/success_rate"]), max(float(r["test/success_rate"]) for r in rows)))
PY
)
  echo "done  $name  $(date +%H:%M)  exit $code  ${last:-no progress file}"
}
export -f one_run

{ for s in $SEEDS; do echo "reach $s"; done; for s in $SEEDS; do echo "pick $s"; done; for s in $SEEDS; do echo "pick1024 $s"; done; } | xargs -P "$PAR" -L 1 bash -c 'one_run "$0" "$1"'

echo; echo "=== summary: test success in the last epoch of each run ==="
python - "$OUT" <<'PY'
import csv, glob, os, sys
for task in ("needlereach_her", "needlepick_herdemo", "needlepick_herdemo_batch1024"):
    vals = []
    for d in sorted(glob.glob(os.path.join(sys.argv[1], task + "_seed[0-9]*"))):
        try:
            rows = list(csv.DictReader(open(os.path.join(d, "progress.csv"))))
            vals.append((os.path.basename(d), len(rows), float(rows[-1]["test/success_rate"])))
        except Exception as e:
            vals.append((os.path.basename(d), 0, float("nan")))
    for v in vals: print("  %-28s epochs %2d  last-epoch test success %.2f" % v)
PY
grep -c "Joint position out of valid range" "$OUT"/*/console.log 2>/dev/null | sed 's/^/  warnings: /'
echo "ORIGINAL-CODE RUNS DONE $(date '+%d %b %H:%M')"
