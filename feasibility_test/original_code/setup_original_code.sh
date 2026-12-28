#!/bin/bash
# Sets up the SurRoL authors' own training stack (Python 3.7, TensorFlow 1.14, OpenAI Baselines) on an Apple-silicon
# Mac by running Intel (x86_64) builds under Apple's Rosetta translation, then runs a 2-epoch smoke test.
# Written 28 Dec 2026. Tested by Claude on Linux x86_64 only; NOT tested on a Mac before this run.
# Use:  bash setup_original_code.sh        (from any folder; takes about 10 to 20 minutes, mostly downloads)
set -u
cd "$(dirname "$0")" || exit 1
HERE="$(pwd)"; ROOT="$(cd ../.. && pwd)"; ENV=surrol37
say() { printf '\n=== %s ===\n' "$1"; }

if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  if ! /usr/bin/pgrep -q oahd; then
    echo "Rosetta is not installed. Install it yourself with this command, then run this script again:"
    echo "    softwareupdate --install-rosetta"
    exit 1
  fi
  export CONDA_SUBDIR=osx-64          # Intel builds, run through Rosetta
fi
source "$(conda info --base)/etc/profile.d/conda.sh" || { echo "conda not found"; exit 1; }

say "1/5 Python 3.7 environment '$ENV' (Intel build)"
if ! conda env list | grep -q "^$ENV "; then
  conda create -y -n "$ENV" -c conda-forge python=3.7 pip || { echo "FAILED at step 1 (conda create)"; exit 1; }
fi
conda activate "$ENV" || { echo "FAILED at step 1 (conda activate)"; exit 1; }
[ "$(uname -s)" = "Darwin" ] && conda config --env --set subdir osx-64
python -c "import platform, sys; print('python', sys.version.split()[0], platform.machine())"

say "2/5 MPI and PyBullet from conda-forge"
conda install -y -c conda-forge mpi4py openmpi pybullet || { echo "FAILED at step 2 (conda install)"; exit 1; }

say "3/5 TensorFlow 1.14, gym 0.15.6 and the other packages"
pip install "tensorflow==1.14.0" "protobuf<3.21" "numpy==1.21.6" "gym==0.15.6" scipy pandas imageio imageio-ffmpeg \
    opencv-python-headless "cloudpickle<1.4" click joblib tqdm roboticstoolbox-python || { echo "FAILED at step 3 (pip)"; exit 1; }
pip install "git+https://github.com/openai/baselines.git@ea25b9e8b234e6ee1bca43083f8f3cf974143998" || { echo "FAILED at step 3 (baselines)"; exit 1; }
pip install "numpy==1.21.6" "gym==0.15.6" "protobuf<3.21" "cloudpickle<1.4" || { echo "FAILED at step 3 (pins)"; exit 1; }

say "4/5 SurRoL, IROS 2021 release (branch main, commit a903fa6)"
if [ ! -d "$ROOT/SurRoL_2021" ]; then
  git clone --branch main https://github.com/med-air/SurRoL.git "$ROOT/SurRoL_2021" || { echo "FAILED at step 4 (git clone)"; exit 1; }
fi
git -C "$ROOT/SurRoL_2021" checkout -q a903fa6de40b41e1cad12ddd2d4a6758ec78e817 || { echo "FAILED at step 4 (checkout)"; exit 1; }
pip install --no-deps -e "$ROOT/SurRoL_2021" || { echo "FAILED at step 4 (pip install surrol)"; exit 1; }

say "5/5 Smoke test: the authors' HER training on NeedleReach for 2 epochs"
export ROSETTA_ADVERTISE_AVX=1       # lets TensorFlow 1.14 see the AVX instructions that Rosetta translates
export TMPDIR=/tmp                   # Open MPI on macOS needs a short temporary path
export KMP_DUPLICATE_LIB_OK=TRUE
python -c "import tensorflow as tf, gym, numpy, pybullet, mpi4py, baselines, surrol; print('tensorflow', tf.__version__, '| gym', gym.__version__, '| numpy', numpy.__version__)" 2>&1 | grep -v Warning | tail -3
mkdir -p "$HERE/logs"
python "$HERE/run_baselines.py" --num_env=2 --alg=her --env=NeedleReach-v0 --num_timesteps=4000 --n_cycles=20 --seed=0 \
    --log_path="$HERE/logs/smoke_test" > "$HERE/logs/smoke_test.out" 2>&1
code=$?
if [ $code -eq 0 ] && [ -f "$HERE/logs/smoke_test/progress.csv" ] && [ "$(wc -l < "$HERE/logs/smoke_test/progress.csv")" -ge 3 ]; then
  echo "test success rate per epoch:"; cut -d, -f1,8 "$HERE/logs/smoke_test/progress.csv"
  echo; echo "ORIGINAL CODE WORKS on this machine  ($(date +%H:%M))"
else
  echo "SMOKE TEST FAILED (exit $code). Last lines of logs/smoke_test.out:"; tail -25 "$HERE/logs/smoke_test.out"
fi
