#!/bin/bash
# Set-up for the main experiments (written 30 Dec 2026). Run once, from the repository's top folder:
#     bash setup.sh
# What it does:
#   1. downloads the SurRoL code (Xu et al., IROS 2021; MIT licence) twice, at the two versions this project uses:
#        SurRoL/       default branch SR-VPPV, commit 10f7c8fbb8f6585cb41e09a2ff9231b126266765
#        SurRoL_2021/  branch main (the IROS 2021 release), commit a903fa6de40b41e1cad12ddd2d4a6758ec78e817
#      SurRoL is not stored in this repository.
#   2. makes the ONE change to SurRoL's files that this project needs: in SurRoL/ the Linux-only EGL renderer is
#      loaded only where it exists (two lines of surrol/gym/surrol_env.py). SurRoL_2021/ is left unchanged; our
#      scripts skip the renderer there themselves. The other compatibility fixes are in our own scripts.
#   3. makes the conda environment "rlcw" from environment_portable.yml, unless it exists already (SKIP_ENV=1
#      skips this). environment_portable.yml has the same Python, PyBullet and pip packages at the same versions as
#      environment.yml (the exact record of the Mac that produced the results), without the macOS system libraries.
# Folders that already exist are checked, not downloaded again. Nothing outside this folder is changed, apart from
# the new conda environment.
set -u
cd "$(dirname "$0")" || exit 1
URL=https://github.com/med-air/SurRoL.git
C_DEFAULT=10f7c8fbb8f6585cb41e09a2ff9231b126266765
C_2021=a903fa6de40b41e1cad12ddd2d4a6758ec78e817
ENVFILE=SurRoL/Benchmark/state_based/surrol/gym/surrol_env.py
MD5_ORIGINAL=a1f07bcc719892a6703901f307a634af
MD5_CHANGED=4522b8e114191a949612e66593993bdf
md5of() { (md5 -q "$1" 2>/dev/null || md5sum "$1" | cut -d' ' -f1); }

get() {   # $1 = folder, $2 = commit
  if [ ! -d "$1/.git" ]; then
    git clone "$URL" "$1" || { echo "download of SurRoL into $1 FAILED"; exit 1; }
  fi
  have=$(git -C "$1" rev-parse HEAD)
  if [ "$have" != "$2" ]; then
    git -C "$1" checkout --quiet "$2" || { echo "$1: could not switch to commit $2"; exit 1; }
  fi
  echo "$1: commit $(git -C "$1" rev-parse HEAD)"
}
get SurRoL "$C_DEFAULT"
get SurRoL_2021 "$C_2021"

case "$(md5of "$ENVFILE")" in
  "$MD5_CHANGED")  echo "SurRoL: renderer change already made" ;;
  "$MD5_ORIGINAL")
    python3 - "$ENVFILE" <<'PY' || { echo "the change to $ENVFILE FAILED"; exit 1; }
import sys
path = sys.argv[1]
text = open(path, encoding="utf-8").read()
old = '                plugin = p.loadPlugin(egl.get_filename(), "_eglRendererPlugin")\n'
new = ('                if egl is not None:  # EGL exists on Linux only; not needed for state-based training (macOS fix)\n'
       '                    plugin = p.loadPlugin(egl.get_filename(), "_eglRendererPlugin")\n')
assert text.count(old) == 1, "the line to change was not found exactly once"
open(path, "w", encoding="utf-8").write(text.replace(old, new))
PY
    [ "$(md5of "$ENVFILE")" = "$MD5_CHANGED" ] && echo "SurRoL: renderer change made" || { echo "$ENVFILE is not as expected after the change"; exit 1; } ;;
  *) echo "$ENVFILE is neither the original nor the changed file of commit 10f7c8f: stop and check it"; exit 1 ;;
esac

if [ -z "${SKIP_ENV:-}" ]; then
  if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found: install Miniconda or Miniforge, then run this script again (or make the environment by hand, see README)"; exit 1
  fi
  if conda env list | awk '{print $1}' | grep -qx rlcw; then
    echo "conda environment rlcw exists already: left as it is"
  elif [ -f environment_portable.yml ]; then
    conda env create -n rlcw -f environment_portable.yml || { echo "making the environment FAILED: see the README, section Installation, for the short list of packages"; exit 1; }
  else
    echo "environment_portable.yml is missing"; exit 1
  fi
fi
echo "SET-UP DONE. Next:  conda activate rlcw  and see the README, section Running the experiments."
