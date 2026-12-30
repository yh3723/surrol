# Licence and attribution notes

Everything reused in this project, with its source, version, licence and how it is used here (Sections 10 and 14
of the coursework brief). None of the third-party code below is stored in this repository; it is downloaded by
`setup.sh`, by the conda environment files, or by `feasibility_test/original_code/setup_original_code.sh`.

| What | Source and version | Licence | How it is used here |
|---|---|---|---|
| SurRoL simulator, tasks and scripted controllers | https://github.com/med-air/SurRoL, commit `10f7c8f` (default branch `SR-VPPV`) and commit `a903fa6` (branch `main`, the IROS 2021 release) | MIT, Copyright (c) 2021 Med-AIR@CUHK | Called from `experiment/*.py`. One file changed in the `10f7c8f` copy (the EGL renderer is loaded only where it exists; see `setup.sh`). The `a903fa6` copy is unchanged |
| SurRoL training settings | The authors' `run/*.sh` scripts in the same repository | MIT | Read and re-implemented in `experiment/experiment.py` and `experiment/needlepick.py`; no code copied |
| OpenAI Baselines (HER, DDPG) | https://github.com/openai/baselines, commit `ea25b9e` | MIT | Unchanged; run through `feasibility_test/original_code/run_baselines.py` for the cross-check with the authors' own training code |
| Stable-Baselines3 | https://github.com/DLR-RM/stable-baselines3, release 2.9.2 | MIT | Unchanged; its TD3, HER replay buffer and policy classes are subclassed in `experiment/*.py` |
| PyTorch | https://pytorch.org, release 2.14.1 | BSD 3-Clause | Unchanged |
| Gymnasium | https://github.com/Farama-Foundation/Gymnasium, release 1.4.0 | MIT | Unchanged |
| PyBullet | https://github.com/bulletphysics/bullet3, release 3.2.5 (conda-forge) | zlib | Unchanged; the physics engine under SurRoL |
| NumPy | https://numpy.org, release 2.2.6 | BSD 3-Clause | Unchanged |
| Matplotlib | https://matplotlib.org, version in `requirements_lock.txt` | Matplotlib licence (BSD-compatible) | Unchanged; figures |
| TensorFlow 1.14, gym 0.15.6 | Versions in `feasibility_test/original_code/requirements_lock_surrol37.txt` | Apache 2.0; MIT | Unchanged; needed by OpenAI Baselines, cross-check only |
| Paper template and starter-repository headings | Provided for BIOE70077 by Dr Faraz Janan, Imperial College London | Provided for use in this coursework | The README's headings follow the starter repository's |

Files in this repository that were produced by third-party code:

- `feasibility_test/original_code/runs/data_NeedlePick-v0_random_100.npz`: 100 demonstrations made by SurRoL's own
  `surrol/data/data_generation.py` (MIT), used by the authors' training code in the cross-check.
- `feasibility_test/original_code/runs/*/policy`: policies trained by OpenAI Baselines on SurRoL.

The code written for this project (`experiment/`, `feasibility_test/`, `setup.sh`, `make_environment_files.sh`)
is my own; see the README for how AI tools were used in writing it. **[TO DECIDE: a licence for my own code,
for example MIT, or none.]**
