# Run notes

What was run, why, and what happened, including what did not work. This is the record the brief asks for (Section 7, "Run and record"). Times are local (Dubai, UTC+4). Raw results are in `feasibility_test/` (test runs) and `experiment/results/` (main experiment).

Hardware: MacBook Pro, Apple silicon (arm64), macOS 26.2, CPU only. **Add model and chip:** ______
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
  2. Achieved and desired goals were normalised separately. Because the true targets lie in a small patch, HER's relabelled goals were clipped. Now one shared goal normaliser is used, as in the authors' baselines code. Before this fix, a short TD3 test had 0% success at 8,000 steps.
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
- **Evaluation:** not yet run.

## Still to run

- NeedlePick seed 2 with `train_surrol_herdemo.py` (same settings as seeds 0 and 1).
- `python experiment.py evaluate --parallel 3` after training finishes.
- Optional: GauzeRetrieve from scratch with the authors' settings, so that check matches the authors exactly.
