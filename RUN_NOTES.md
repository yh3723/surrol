# Run notes

What was run, why, and what happened, including what did not work. This is the record the brief asks for (Section 7, "Run and record"). Times are local (Dubai, UTC+4). Raw results are in `feasibility_test/` (test runs) and `experiment/results/` (main experiment).

Hardware: MacBook Pro 14-inch, Apple M5 chip, 16 GB memory, macOS Tahoe 26.2 (arm64), CPU only.
Software (main experiment): Python 3.10.15, PyTorch 2.14.1, Stable-Baselines3 2.9.2, Gymnasium 1.4.0, NumPy 2.2.6, PyBullet (conda-forge; version to record), SurRoL commit 10f7c8fbb8f6585cb41e09a2ff9231b126266765.
Tools: scripts were written by Claude (Anthropic) and some commands were run through the Claude desktop app; see the AI acknowledgement in the README.

## Set-up (December)

- Installed SurRoL in a conda environment (`rlcw`). The README targets Ubuntu, Python 3.7, Gym 0.15.6 and OpenAI Baselines with TensorFlow 1.14, which do not install on an Apple-silicon Mac, so training was re-implemented in Stable-Baselines3.
- Five compatibility patches, all needed to run state-based tasks on macOS:
  1. cache textures across resets (memory leak, about 50 MB per episode);
  2. skip the Linux-only EGL renderer plugin;
  3. stub the Taichi/MPM soft-body module, which crashes in background processes on macOS and is not used by these tasks;
  4. use the simulation-only task files (`*_org.py`; the main files import robot-hardware packages);
  5. a Gymnasium wrapper with a 50-step episode limit.
- PyBullet failed to compile with pip; installed it from conda-forge instead.

## Test runs (feasibility_test/)

| Date | Script and settings | Result | What we learned |
| --- | --- | --- | --- |
| 14 Dec | `train_needlereach.py`, DDPG + HER, Stable-Baselines3 defaults, seed 0 | Peaked at 50% success at 40,000 steps, fell to 35% by 116,000 (60 min) | Bug: evaluation shared the training simulator. Fixed in v2 (separate evaluation process, observation normalisation, HER-style settings) |
| 14 Dec | `train_needlereach_v2.py`, TD3 + HER, seed 0 | 87% at 5,000 steps; 100% from 10,000 to 95,000 (89 min) | NeedleReach learns reliably |
| 14 Dec | `train_needlereach_v2.py`, DDPG + HER, seed 0 | 100% at 5,000 steps, then 0% from 10,000 to 250,000 | DDPG collapsed under these settings |
| 23 Dec | `train_surrol.py --task gauzeretrieve --algo td3`, seeds 0 and 1, 120 min each | 0% at every check (about 455,000 and 535,000 steps) | Learning from scratch fails on a grasping task, as the paper reports. Note: these were our test settings, not the authors' |
| 24 Dec | `train_surrol_demo.py`, GauzeRetrieve, TD3 + HER + 100 scripted demonstrations, seeds 0 and 1, 120 min | Seed 0: up to 10% early (10,000 steps), then 0%; seed 1: 0% throughout | Our first demonstration method did not follow the authors' settings: behaviour-cloning term too weak, demonstrations diluted in the replay buffer, no random exploration |
| 25 Dec | Compared with the authors' `run/herdemo_needlepick.sh`; wrote `train_surrol_herdemo.py` with their settings | – | Authors used 100,000 steps; length was not the problem |
| 25 Dec | `train_surrol_herdemo.py --task needlepick --algo ddpg`, seeds 0 and 1 (100,000 steps, about 35 min) | Final success 63% and 80% (best checks 73% and 83%); large swings between checks | Grasping is learned with the authors' demonstration settings, in the range of the paper's NeedlePick results |
| 25 Dec | `train_surrol.py --task needlereach --algo td3`, seeds 1 and 2, 15 min | 100% from 5,000 (seed 1) and 10,000 (seed 2) steps | Confirmation on new seeds |

## Main experiment (experiment/)

- **25 Dec, script checks** before running (`experiment.py`), done in a separate Linux workspace:
  - noise sizes: per-axis standard deviation 5.0 mm at the 5 mm setting;
  - jitter changes every step, and offset is constant within an episode;
  - every controller faces the same errors;
  - normalisation formula identical to Stable-Baselines3's;
  - a saved policy reloads with identical behaviour (mean final distance 52.7991 vs 52.7992 mm);
  - scripted and random controllers run under all noise settings.
- **25 Dec, two problems found and fixed** before the main runs:
  1. Mid-training evaluations re-seeded NumPy's global random generator, which also drives exploration. Seeds were therefore not fully independent; now the generator state is saved and restored around every evaluation. (The earlier test scripts had the same issue.)
  2. Achieved and desired goals were normalised separately. The main script now uses one shared goal normaliser, as in the authors' baselines code. A short TD3 test before this change had 0% success at 8,000 steps, but the change was not tested on its own, and an earlier test script learned NeedleReach with separate normalisation, so this is not shown to be the cause. (Corrected 26 Dec: the first version of this note stated it as the cause.)
- **25 Dec, pilot on the Mac** (`pilot_results/`, not part of the results; 20,000 steps):
  - td3_clean reached 100% by epoch 6, final distance 0.6 mm;
  - ddpg_clean reached 100% by epoch 5, final distance 2.7 mm;
  - each took about 7 min.
- **25 Dec, design changes** after the pilots and before any test with position errors, logged in the design doc:
  - fixed 50-step episodes, with success at the last step;
  - the authors' baselines-HER training schedule;
  - budget 50,000 steps;
  - shared goal normaliser;
  - NeedleReach only;
  - H1 restricted to jitter.
- **25 Dec 16:42, main training started:** `python experiment.py train --parallel 3`, 4 conditions × 5 seeds, about 16 min per run. The first finished runs (td3_clean seeds 0–4, ddpg_clean seed 0) all reached 100% success.
- **25 Dec 18:39, evaluation:** `python experiment.py evaluate --parallel 3`. 27 controllers (20 trained policies, 5 clean TD3 policies with a running-mean filter, the scripted controller, a random policy), 11 error settings, 50 episodes each. All finished without errors.
- **25 Dec, NeedlePick seed 2** (`train_surrol_herdemo.py`, authors' settings): 77% at the last check. The three seeds ended at 63%, 80% and 77%; each value is one check on 30 episodes and swings between checks are large, so these are weak estimates. Policies were not saved.
- **26 Dec, GauzeRetrieve from scratch with the authors' settings** (`train_surrol_herdemo.py --n_demos 0 --batch 256 --random_eps 0.3 --noise_eps 0.2`, DDPG, seeds 0 to 2, 100,000 steps, about 18 to 20 min each): 0% at all 20 checks of every seed. Agrees with the paper's statement that the grasping tasks are not solved without demonstrations.
- **26 Dec, first look at the main results** (50 episodes, mean over 5 seeds). Success of clean-trained TD3 under jitter: 100% up to 2 mm, 86% at 3 mm, 44% at 5 mm, 16% at 8 mm. Under offset: 81% at 2 mm, 50% at 3 mm, 17% at 5 mm. Noise training changed jitter results by 0 to +10 points and offset results by +4 to +19 points, which was not predicted. The running-mean filter gave 98 to 100% under jitter and no change under offset.
- **26 Dec, audit against the brief.** Findings recorded in the design document's change log: seed-only intervals are too narrow because all seeds share the same 50 test episodes; the target height is identical in every test episode (checked on 40), a possible shortcut for noise-trained policies; the NeedlePick comparison with the paper's Table III (81.3 +/- 1.5%) needs saved policies and a 200-episode test. Analyses added after seeing the results are marked as such there.
- **26 Dec 17:18, repository:** first commits pushed to https://github.com/yh3723/surrol (public).
- **26 Dec, evaluation script extended** (`experiment/experiment.py`, new commands `confirm`, `axes`, `trace`; added after the planned results had been seen). `confirm`: all 27 controllers, the same 11 error settings, 200 new episodes each (episode seeds 30,000 to 30,199, new error draws). `axes`: errors on the table plane only or on height only, 3 and 5 mm, 100 episodes, scripted controller and the clean, 2 mm and 5 mm TD3 policies. `trace`: tip position at every step for 3 episodes. The new tests also record the final tip error per axis, the discounted return (gamma 0.98) and the critic's value at the first step. Checks before use: training function unchanged apart from one line that also saves the normalisation numbers as `obs_stats.json`; on a test policy the planned test gave a file identical byte for byte to the old script's; planned error draws identical to the old function's. Not yet checked on the real saved policies, because they only load with NumPy 2 (the checking machine had NumPy 1.25); this means the README must state NumPy 2.2.6.
- **26 Dec, table and figure script** (`experiment/make_figures.py`). Reads only the logged CSV files and writes `results/tables/` and `results/figures/` (PDF and PNG). Every interval is given twice: resampling seeds only, and resampling seeds and episodes together (10,000 resamples, percentile method); also the median and interquartile mean over seeds, the probability of improvement, the offset prediction from the error distribution, and (new test sets only) value estimates and per-axis tip errors. Checked on the 50-episode results: the numbers match the earlier hand check (clean TD3, jitter 5 mm minus no error: -55.6 points; seeds only [-58, -54]; seeds and episodes [-68, -43]). The confirmation, plane/height and tip-path parts were exercised on made-up test files only, so they still have to be checked on the real files.
- **26 Dec 19:38 to 27 Dec 00:41, confirmation run:** `python experiment.py confirm --parallel 3; python experiment.py axes --parallel 3; python experiment.py trace`, then a repeat of one planned evaluation. All finished without errors: 27 files in `results/eval_confirm/` (200 episodes per setting; random policy 200 episodes), 16 files in `results/eval_axes/` (100 episodes per setting), 4 tip-path files in `results/traces/`. Repeat check: `results/repeat_check/td3_clean_seed0.csv` is identical byte for byte to `results/eval/td3_clean_seed0.csv`, so the same policy on the same episodes gives the same numbers on this Mac.
- **27 Dec, NeedlePick script** (`experiment/needlepick.py`). Same training code as `feasibility_test/train_surrol_herdemo.py` (DDPG + HER + demonstrations, the authors' settings), with three changes: the policy and the normalisation numbers are saved (`policy.zip`, `policy_weights.pt`, `obs_stats.json`); check episodes during training no longer re-seed the training random numbers; a 200-episode test (start seeds 40000 to 40199) is run at the end, for comparison with the paper's Table III. Also tests the scripted controller on the same 200 episodes. Checked with a short run: all files written, and a policy reloaded from the saved weights gave a test file identical to the one written at the end of training. No test with position errors is in this script yet; the hypotheses are written first.
- **27 Dec, tables and figures made:** `python make_figures.py` run on the Mac; 10 tables in `results/tables/`, figures in `results/figures/` (PDF and PNG).

## Still to run (in this order)

1. NeedlePick training, 5 seeds: `python needlepick.py train --parallel 3` (started 27 Dec 12:20).
2. Push the NeedlePick hypotheses to GitHub before any NeedlePick test with errors is run (`docs/design_and_hypotheses.md`).
3. NeedlePick tests with position errors (test code not yet written on 27 Dec 13:30; about 2.5 hours).
4. TD3 with one critic: 5 training runs and their 200-episode confirmation test (agreed 27 Dec; code not yet written; about 1.5 hours).
5. Only if hypothesis N1 is supported: 5 NeedlePick runs trained with 2 mm jitter, and their tests (about 2 hours).
6. `python make_figures.py` again, then push.
