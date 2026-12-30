#!/bin/bash
# Written 30 Dec 2026. Records the software environments this project was run with (brief, section 10:
# "environment.yml or requirements.txt, recording your software environment"; README: "exact package versions").
# It only reads the two conda environments and writes text files; it installs and changes nothing.
#   rlcw      all our own training, tests, tables and figures        -> environment.yml, requirements_lock.txt
#   surrol37  the authors' original training code (Python 3.7, Rosetta) -> feasibility_test/original_code/environment_surrol37.yml,
#                                                                        feasibility_test/original_code/requirements_lock_surrol37.txt
# Use:  bash make_environment_files.sh
cd "$(dirname "$0")" || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh" || { echo "conda not found"; exit 1; }
conda env export -n rlcw --no-builds | grep -v "^prefix:" > environment.yml && echo "written: environment.yml"
conda run -n rlcw python -m pip freeze > requirements_lock.txt && echo "written: requirements_lock.txt ($(wc -l < requirements_lock.txt) packages)"
if conda env list | grep -q "surrol37"; then
  conda env export -n surrol37 --no-builds | grep -v "^prefix:" > feasibility_test/original_code/environment_surrol37.yml && echo "written: feasibility_test/original_code/environment_surrol37.yml"
  conda run -n surrol37 python -m pip freeze > feasibility_test/original_code/requirements_lock_surrol37.txt && echo "written: feasibility_test/original_code/requirements_lock_surrol37.txt"
fi
{ echo "recorded: $(date '+%Y-%m-%d %H:%M')"; sw_vers 2>/dev/null; echo "machine: $(uname -m)"; sysctl -n machdep.cpu.brand_string 2>/dev/null; echo "memory_bytes: $(sysctl -n hw.memsize 2>/dev/null)"; } > machine.txt && echo "written: machine.txt"
echo "ENVIRONMENT FILES DONE"
