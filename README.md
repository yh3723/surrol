# Target-position error in SurRoL surgical-robot policies

Coursework for Reinforcement Learning for Bioengineers (BIOE70077), Imperial College London, 2026-27.
Author: Yasmina Hajj Shehadeh.

> **Status on 30 December 2026: experiments finished, paper being written.** Items still to complete in this
> README before submission are marked **[TO COMPLETE]**: the paper's final title, the commit or tag that matches
> the submitted paper, the list of which file is which figure and table of the paper, and the AI tool versions.

## Coursework task

How does error in the observed target position affect policies trained on SurRoL's NeedleReach task, and does
training with noise make them less sensitive to it?

Policies are trained with DDPG and with TD3, both with hindsight experience replay (HER), on exact positions.
They are then tested with two kinds of Gaussian error on the target position they observe: *jitter* (a new error
at every step) and *offset* (one error held for the whole episode), with standard deviations of 1 to 8 mm per
axis, against a success tolerance of 5 mm. Two mitigations are tested: training with noise, and a running mean
of the observed target.

Three hypotheses (H1 to H3) with numerical thresholds were written before the tests were run. They, the later
hypotheses for the second task (N1 to N5) and for the ablations (V1 to V3, P1, P2), and every analysis that was
added after results were known (labelled exploratory) are in `docs/design_and_hypotheses.md`, with the dates on
which they were written. `RUN_NOTES.md` records what was run, when, and what happened, including what did not
work.

## Source paper and repository

- Paper: J. Xu, B. Li, B. Lu, Y.-H. Liu, Q. Dou and P.-A. Heng, "SurRoL: An Open-source Reinforcement Learning
  Centered and dVRK Compatible Platform for Surgical Robot Learning", IEEE/RSJ International Conference on
  Intelligent Robots and Systems (IROS), 2021. arXiv:2108.13035.
- Repository: https://github.com/med-air/SurRoL
- Versions built from (both are used, and compared, in this project):
  - default branch `SR-VPPV`, commit `10f7c8fbb8f6585cb41e09a2ff9231b126266765` (folder `SurRoL/`);
  - branch `main`, the IROS 2021 release, commit `a903fa6de40b41e1cad12ddd2d4a6758ec78e817` (folder
    `SurRoL_2021/`).
- Licence: MIT.
- For the cross-check with the authors' own training code: OpenAI Baselines,
  https://github.com/openai/baselines, commit `ea25b9e` (MIT).

SurRoL and Baselines are not stored in this repository. `setup.sh` downloads SurRoL at the two commits.

## My contribution

**Inherited, unchanged:** the SurRoL simulator, its tasks (NeedleReach, NeedlePick, GauzeRetrieve), their
scripted controllers, and the training settings in the authors' `run/*.sh` scripts; OpenAI Baselines' HER and DDPG
(used only in `feasibility_test/original_code/`); the TD3, replay-buffer and network classes of
Stable-Baselines3.

**The one change to inherited files:** in `SurRoL/Benchmark/state_based/surrol/gym/surrol_env.py` (commit
10f7c8f), line 56 is wrapped in `if egl is not None:` so that the Linux-only EGL renderer is loaded only where it
exists. `setup.sh` makes this change and checks the result. `SurRoL_2021/` is not changed.

**Mine (everything in this repository):**

| File | What it is |
|---|---|
| `experiment/experiment.py` | Main study on NeedleReach: the Gymnasium wrapper for SurRoL, a re-implementation of the authors' HER training schedule in Stable-Baselines3 (the authors' TensorFlow 1.14 code does not run natively on this machine), the error model (jitter and offset), training with noise, the running-mean filter, the test protocol on fixed episodes, and the TD3 ablations |
| `experiment/needlepick.py` | Second task: NeedlePick with HER and demonstrations (behaviour cloning with a Q-filter) re-implemented from the authors' settings, tests with errors on the needle position, two filters, training with noise |
| `experiment/needlepick_tasks.py` | The copy of `needlepick.py` that produced the corrected reproduction results for GauzeRetrieve and for training without demonstrations (29 and 30 Dec). `needlepick.py` now has the same options; this file is kept so that those results stay traceable to the code that made them |
| `experiment/make_figures.py`, `experiment/make_comparison.py` | Every table and figure, made from the saved raw results |
| `experiment/run_*.sh` | The batches as they were run |
| `feasibility_test/` | Earlier test scripts and their raw results (before the main study); `original_code/` holds the wrapper scripts that run the authors' own code and test its policies on this project's test episodes |
| `docs/` | Design and hypotheses; settings table (paper, authors' code as it runs, this project) |

The scripts were written with an AI assistant; see the acknowledgement below.

## Installation

Tested on macOS 26.2 (Apple M5, arm64). Needs git and conda (Miniconda or Miniforge).

```
git clone https://github.com/yh3723/surrol.git
cd surrol
bash setup.sh
conda activate rlcw
```

`setup.sh` downloads SurRoL at the two commits above, makes the one change described above, and creates the conda
environment `rlcw` from `environment_portable.yml`.

Exact package versions: `environment.yml` (conda export) and `requirements_lock.txt` (`pip freeze`) are the record
of the environment that produced every result, on macOS. `environment_portable.yml` has the same Python, PyBullet
and pip packages at the same versions, without the macOS system libraries, and is the file to install from.
Checked on 30 Dec 2026 on a second machine (Linux, x86_64), starting from a fresh download of this repository at
commit `9e82192`: the environment installs in full from this file, `setup.sh` reproduces the SurRoL files exactly,
and every table regenerates from the stored raw results with identical content (see Regenerating the figures and
tables). The main packages are Python 3.10.15, PyTorch 2.14.1,
Stable-Baselines3 2.9.2, Gymnasium 1.4.0, NumPy 2.2.6 and PyBullet 3.2.5 (conda-forge package `pybullet` 3.25).
PyBullet is installed from conda-forge: on this machine it did not compile with pip. Each training run also writes the versions it ran with to its own
`config.json`.

The cross-check with the authors' own code needs a second environment (Python 3.7, TensorFlow 1.14, gym 0.15.6;
on Apple chips it runs under Rosetta). It is made by `feasibility_test/original_code/setup_original_code.sh`;
see `feasibility_test/original_code/SETUP_NOTES.md`. Its versions are in
`feasibility_test/original_code/environment_surrol37.yml` and `requirements_lock_surrol37.txt`.

## Data and environment setup

There is no dataset. The data come from interaction with the SurRoL simulator (PyBullet), which `setup.sh`
downloads. All tasks use low-dimensional state observations, not images.

- 1 mm of the real scene is 0.005 simulator units (SurRoL scales the scene by 5).
- Episodes have 50 steps and always run to the end. Success is read at the last step: the tool tip (NeedleReach)
  or the needle (NeedlePick) is within 5 mm of the true target.
- Demonstrations for NeedlePick and GauzeRetrieve: 100 successful episodes of the task's own scripted controller,
  made by the training script at the start of each run (start seeds 50000 and up).
- Trained policies are not in the supplementary folder. They are stored in this repository next to each run's
  results (`policy.zip`, `policy_weights.pt`, and `policy` for the authors' code), about 660 MB in total:
  https://github.com/yh3723/surrol/tree/main/experiment

## Running the experiments

All commands are run from `experiment/` with the `rlcw` environment active. Every command skips runs that have
finished, so it can be started again after an interruption. Three runs are made at a time (`--parallel 3`).
Seeds are 0, 1, 2, 3, 4 for every condition.

The simulator version is chosen with an environment variable: without it the default-branch files (`SurRoL/`)
are used and results go to `results/`; with `SURROL_VERSION=2021` the IROS 2021 release (`SurRoL_2021/`) is used
and results go to `results_2021/`.

**Baseline: the source paper's method and tasks**

| Experiment | Command |
|---|---|
| NeedleReach, DDPG + HER and TD3 + HER, no noise (conditions `ddpg_clean`, `td3_clean`) | `python experiment.py train` |
| NeedlePick, DDPG + HER + demonstrations | `NP_NORM=shared python needlepick.py train` |
| GauzeRetrieve with demonstrations; GauzeRetrieve and NeedlePick without | `bash run_reproduction_corrected.sh` |
| The authors' own code (Baselines), NeedleReach and NeedlePick | `bash ../feasibility_test/original_code/run_original_code.sh` |
| The authors' policies on this project's 200 test episodes | `bash ../feasibility_test/original_code/run_test_original_policies.sh` |

**Contribution: position errors and mitigations**

| Experiment | Command |
|---|---|
| Training of all NeedleReach conditions, including training with noise (`td3_jit2`, `td3_jit5`) and the ablations | `python experiment.py train` |
| Planned test: every policy, the scripted controller and a random policy; no error, and jitter and offset at 1, 2, 3, 5, 8 mm; 50 fixed episodes per setting | `python experiment.py evaluate` |
| Confirmation test: the same on 200 new episodes per setting | `python experiment.py confirm` |
| Errors on the table plane only, or on height only | `python experiment.py axes` |
| Critic value estimates of the ablation conditions | `python experiment.py values` |
| Exploratory additions (ablations under errors, DDPG trained with noise, training with an offset, longer training, the filter on other policies) | `python experiment.py additions` |
| NeedlePick: tests with errors on the needle position, with and without filters | `NP_NORM=shared python needlepick.py evaluate` then `... axes` |
| NeedlePick trained with noise (2 and 1 mm), and the control levels (0.01, 0.25, 0.5 mm) | `bash run_needlepick_noise.sh`, `bash run_needlepick_noise_levels.sh` |
| The whole study on the IROS 2021 release | `bash run_2021_full.sh`, then `bash run_additions.sh` |

`python experiment.py status` and `python needlepick.py status` show what has finished. The exploratory
conditions (`ddpg_jit2`, `ddpg_jit5`, `td3_off2`, `td3_off5`, `td3_clean_100k`) were trained on the IROS 2021
release only; `run_additions.sh` names them.

**Hyperparameters.** The settings of every run are written by the run itself to `config.json` in its folder
(`results*/train/<condition>/seed<k>/`, `results*/needlepick*/train/...`). `docs/settings_table.md` lists them
setting by setting next to the paper's and the authors' code's. In short, for NeedleReach: HER with the "future"
strategy and 4 relabelled goals; cycles of 100 environment steps, then 40 gradient steps with batches of 256,
then one soft target update (tau 0.05); learning rate 0.001; gamma 0.98; critic targets clipped to [-50, 0];
action penalty 1.0; exploration noise 0.2 and a random action with probability 0.3; three hidden layers of 256
units; 50,000 environment steps. TD3 adds a second critic, target-action noise 0.2 clipped at 0.5, and an actor
update on every second gradient step only. NeedlePick follows the authors'
`run/herdemo_needlepick.sh`: 100,000 steps, batches of 1024 of which 128 are demonstration samples, exploration
noise 0.1 and random actions with probability 0.1, behaviour-cloning weight 0.0078 with a Q-filter.

**Random seeds.** Training seeds 0 to 4. Test episodes use fixed start seeds, and the errors are drawn from fixed
seeds, so every controller faces the same episodes and the same errors: planned test 10000 to 10049, confirmation
test 30000 to 30199, NeedlePick test 40000 to 40199, learning-curve checks 20000 and up.

## Expected runtime and hardware

Measured on a MacBook Pro 14-inch, Apple M5, 16 GB memory, macOS 26.2, CPU only, three runs at a time. Each run
records its own training time (`final.json`; collected in `results*/tables/training_runs.csv` and
`needlepick*_training.csv`).

| Run | Time per run |
|---|---|
| NeedleReach training, 50,000 steps, default-branch files | 15 to 16 minutes |
| NeedleReach training, 50,000 steps, IROS 2021 release | about 8 minutes |
| NeedlePick training, 100,000 steps, plus its 200-episode test, default-branch files | 34 to 37 minutes |
| NeedlePick training, 100,000 steps, plus its 200-episode test, IROS 2021 release | 19 to 20 minutes |

In total: 180 training runs (36 conditions counted per simulator version, 5 seeds each) and 44.9 hours of
training time, 22.0 on the default-branch files and 22.9 on the IROS 2021 release; with three runs at a time that
is about 15 hours of real time. Per condition: `results*/tables/compute_time.csv`, written by `make_configs.py`.
The tests and the 15 runs of the authors' own code come on top and were not timed per run.

## Regenerating the figures and tables

From `experiment/`, with the `rlcw` environment active:

```
python make_figures.py
python make_figures.py --results results_2021
python make_comparison.py
python make_paper_tables.py
python make_paper_tables.py --results results_2021
python make_configs.py
```

These read the saved raw results only (no simulator is started) and write `results/tables/*.csv`,
`results/figures/*.pdf` and `.png`, and the same under `results_2021/`; `make_paper_tables.py` writes the paper's
tables as LaTeX to `results*/tables/tex/`; `make_configs.py` writes `configs/` and the compute-time tables. One run is one sample: every interval is
a 95% percentile bootstrap over the 5 seeds (10,000 resamples).

Second-machine check (30 Dec 2026, Linux x86_64, commit `9e82192`): the first three commands above reproduced every
stored CSV table with identical content. Re-running a stored policy test there (TD3, seed 0, the first 10
episodes of each of the 11 settings) gave the same success in 108 of 110 episodes; final distances agreed to
0.001 mm without error and differed by rounding that grows with the error size. So tables are reproduced exactly
from the raw results, and re-run tests are reproduced closely but not episode for episode on another processor.

**[TO COMPLETE when the paper is final: one line per figure and table of the paper, with its file.]**

## Known limitations

- Simulation only. Nothing was run on a real robot, and the tasks use state observations, not camera images.
- The error model is simple: Gaussian, independent per axis, either new at every step or fixed for an episode.
  Real errors may be correlated in time and between axes. The sizes (1 to 8 mm) were chosen, not measured.
- Error is added to one quantity only: the target position (NeedleReach) or the needle position (NeedlePick).
  Errors in orientation, in the robot's own state, and delays were not tested.
- Five seeds per condition. Small differences between conditions cannot be resolved with five seeds, and the
  paper says where that is the case.
- The training code is a re-implementation in Stable-Baselines3 of the authors' settings, not the authors' code.
  The cross-check with their code covers NeedleReach and NeedlePick without position errors only.
- Two versions of the simulator give different NeedlePick results; both are reported.
- **A defect that was found and corrected.** The first NeedlePick code normalised the goal with statistics of
  its own, which on the IROS 2021 release made the goal height unreadable to the policy. It was found on 29 Dec
  and corrected (`NP_NORM=shared`); the affected runs were repeated. The same defect was in the first reproduction
  script (`feasibility_test/train_surrol_herdemo.py`); those results were repeated with the corrected code too. The first results are kept in
  `results*/needlepick/` and are reported as such, not deleted.
- Analyses added after the planned results were known are exploratory and are labelled so everywhere.
- Things that did not work are in `RUN_NOTES.md`.

## Generative AI acknowledgement and collaboration

**[DRAFT, to be checked and completed by me before submission.]**

I used Claude (Anthropic, https://claude.ai), in the Claude desktop and web apps, from
**[TO COMPLETE: first and last date]**. Model versions: **[TO COMPLETE from the app]**. I used it to: compare candidate
papers; write the training, test and figure scripts in this repository and check them; propose and review the
experimental design; find and check references; explain concepts; and review my writing.

Agents, plugins and connections used, all built and supplied by Anthropic inside the Claude apps:

- the Claude desktop app's connection to one folder on my computer (this repository's folder), used to read
  result files and to write scripts and notes into it;
- Claude's cloud workspace, used to test scripts before I ran them (nothing from it is a reported result);
- Claude's document and spreadsheet tools, used for the design notes and the reference checklist;
- the Claude Science plugin's literature tools, used to look up references in Crossref and to check DOIs;
- the Claude desktop app's built-in browser, used to read the module's coursework support page;
- web search and page fetch, used to find papers and documentation.

No password, credential or personal data was given to any of these.

Every run reported in the paper was run on my own computer **[TO CONFIRM: and started by me in Terminal]**,
and its raw results are in this repository. I confirm that the submitted work is my own and that every reported result comes from my own
logged runs.

Collaboration: **[TO COMPLETE: "none", or who, what was shared, and what each did independently.]**

## Citation and licence

See `LICENSE_NOTES.md` for everything reused, with versions and licences.

- J. Xu et al., "SurRoL: An Open-source Reinforcement Learning Centered and dVRK Compatible Platform for Surgical
  Robot Learning", IROS 2021. Code: https://github.com/med-air/SurRoL (MIT).
- A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations", Journal of Machine
  Learning Research, 2021. Code: https://github.com/DLR-RM/stable-baselines3 (MIT).
- P. Dhariwal et al., "OpenAI Baselines", 2017. Code: https://github.com/openai/baselines (MIT).

## Folder structure

The brief's suggested folder names map to this repository as follows.

| Brief | Here |
|---|---|
| `src/` | `experiment/experiment.py`, `experiment/needlepick.py`, `experiment/needlepick_tasks.py` |
| `scripts/` | `experiment/run_*.sh`, `experiment/make_figures.py`, `experiment/make_comparison.py`, `experiment/make_paper_tables.py`, `experiment/make_configs.py`, `setup.sh` |
| `configs/` | `configs/` (one file per condition, collected by `experiment/make_configs.py` from the `config.json` of every run); `docs/settings_table.md` |
| `results/raw/` | `experiment/results/` and `experiment/results_2021/`: `train/` (learning curves, final records), `eval*/` (one row per test episode), `needlepick*/`, `gauzeretrieve*/`, `logs/`; `feasibility_test/` |
| `figures/` | `experiment/results/figures/`, `experiment/results_2021/figures/` |
| `environment.yml` | `environment_portable.yml`, `environment.yml`, `requirements_lock.txt`, `machine.txt` |
| licence note | `LICENSE_NOTES.md` |

```
setup.sh                  downloads SurRoL at the two commits and makes the environment
experiment/               the study: code, batch scripts, results, tables, figures
  results/                runs on the default-branch SurRoL files
  results_2021/           runs on the IROS 2021 release
  pilot_results/          pilot runs, not part of the results
feasibility_test/         earlier test runs; original_code/ = the authors' own code and its runs
docs/                     design and hypotheses; settings table
RUN_NOTES.md              what was run, why, and what happened
```

The paper itself is not in this repository until it has been marked.
