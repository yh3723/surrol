# Run notes

What was run, why, and what happened, including what did not work. This is the record the brief asks for (Section 7, "Run and record"). Times are local (Dubai, UTC+4). Raw results are in `feasibility_test/` (test runs) and `experiment/results/` (main experiment).

Hardware: MacBook Pro 14-inch, Apple M5 chip, 16 GB memory, macOS Tahoe 26.2 (arm64), CPU only.
Software (main experiment): Python 3.10.15, PyTorch 2.14.1, Stable-Baselines3 2.9.2, Gymnasium 1.4.0, NumPy 2.2.6, PyBullet 3.2.5 (conda-forge), SurRoL commit 10f7c8fbb8f6585cb41e09a2ff9231b126266765.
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
- **27 Dec 12:20 to 13:35, NeedlePick training** (`python needlepick.py train --parallel 3`, DDPG + HER + demonstrations, authors' settings, 100,000 steps, about 34 min per run). Success on the 200 test episodes (start seeds 40000 to 40199): seed 0 80.5%, seed 1 70.0%, seed 2 74.0%, seed 3 41.0%, seed 4 71.0%; mean 67.3%. The scripted controller scored 99.5% on the same episodes. For comparison the paper shows about 55% after 50 epochs in Fig. 5 (read by eye) and reports 81.3 +/- 1.5% in Table III (training length not given). The spread between our seeds is much larger than the paper's.
- **27 Dec 13:33, hypotheses pushed** (commit a8aaee3): NeedlePick design and hypotheses N1 to N5 in `docs/design_and_hypotheses.md`, before the test code below was written.
- **27 Dec, NeedlePick tests with errors added to `needlepick.py`** (commands `evaluate` and `axes`). Checks before use: with no error, a reloaded policy gives the same rows as the test at the end of training; the error is added to observation entries 7-9, 10-12, 13-15 and the achieved goal only; the rebuilt scripted controller succeeded on the same 12 of 12 error-free episodes as the original and gave the same actions, except that in 1 of 3 episodes inspected step by step it switched waypoint one step earlier (the observation is stored in single precision and the switch threshold is 0.1 mm).
- **27 Dec, scripts updated while the NeedlePick tests ran.** `experiment.py`: new condition `td3_1critic` (TD3 with one critic instead of two, nothing else changed; ablation agreed 27 Dec). It trains with the usual `train` command and is tested with `confirm`; it is left out of the planned 50-episode test. Checked with a short run: the saved policy has one critic, and the test writes its file. `make_figures.py`: NeedlePick tables and figures added; the one-critic rows added; comparisons between two settings of the same policies now resample seeds in pairs (point estimates identical; NeedleReach interval ends moved by less than 1 point, except the running mean under offset, whose difference is exactly zero). The NeedlePick training table and figure were checked on the real training files; the NeedlePick error tables and figures only on made-up test files, so they still need checking on the real files.
- **27 Dec 14:01 to 16:37, NeedlePick tests with errors** (`python needlepick.py evaluate --parallel 3; python needlepick.py axes --parallel 3`). All finished without errors: 17 files in `results/needlepick/eval/` (200 episodes per setting) and 6 in `results/needlepick/eval_axes/` (100 episodes per setting). With no error the five policies give the same success as the test at the end of training (80.5, 70.0, 74.0, 41.0, 71.0%).
- **27 Dec, first look at the NeedlePick results** (check run of `make_figures.py` on a copy of the files; the numbers for the paper come from running it on the Mac). Against the hypotheses fixed that morning: N1 (2 mm jitter costs at least 20 points) narrowly not met: drop 19.7 points, 95% interval 11.5 to 27.0. N2 (offset at least 10 points worse than jitter): met at 2 mm (15.7 points, interval 8.6 to 22.5), not met at 3 mm (8.1 points, interval 2.6 to 13.7). N3: met in all three parts (running mean: success 0% in every setting, a loss of 67.3 points with no error; exponential average: 1.9 points lost with no error, 14.4 points gained under 2 mm jitter). By the rule written before the tests, N1 not being met means no NeedlePick policy is trained with noise. Scripted controller: 0% under every jitter size; under offset 57.0, 30.0, 12.0, 5.5 and 1.5% at 0.5, 1, 2, 3 and 5 mm, below the learned policies from 1 mm upwards.
- **27 Dec 18:08 to 19:32, TD3 with one critic** (`python experiment.py train --parallel 3 && python experiment.py confirm --parallel 3 && python make_figures.py`). Five training runs, about 15 min each, all at 100% success in the last check; five 200-episode confirmation tests; then all tables and figures remade, now including NeedlePick (15 tables in `results/tables/`). No errors. Result (`results/tables/comparisons_confirm.csv`, `value_estimates_confirm.csv`): success with one critic equals success with two critics at every error setting (differences within 2.4 points, all 95% intervals include zero). Critic's value at the first step minus the return obtained: DDPG +0.04, TD3 with one critic -3.06, TD3 with two critics -3.39. So the second critic accounts for only about 0.3 of TD3's low estimate; the rest comes from target noise or the delayed actor, which were not separated.
- **27 Dec, NeedlePick official tables** (`results/tables/needlepick_comparisons.csv`): identical to the first look above. N1 not met (19.7 points, threshold 20); N2 met at 2 mm, not at 3 mm; N3 met. By the rule fixed before the tests, no NeedlePick policy is trained with noise.
- **Pushes:** 27 Dec 18:09 (commit 1b191d7: NeedlePick training and tests with errors, script updates) and 28 Dec 12:28 (TD3 one-critic ablation, NeedlePick tables and figures, design document). All results, tables, figures and scripts up to 27 Dec are in the repository.
- **28 Dec, reproduction table to be completed** (`feasibility_test/run_reproduction.sh`, written 28 Dec). The paper's claim is that the grasping tasks fail without demonstrations and are learned with them. Until now each grasping task had only one of the two cells. The script runs, with the authors' settings and 100,000 steps: GauzeRetrieve with demonstrations (seeds 0-4), NeedlePick without demonstrations (seeds 0-4), and GauzeRetrieve without demonstrations for seeds 3-4 (seeds 0-2 were run on 26 Dec), so that every cell has 5 seeds. These runs use the earlier script `train_surrol_herdemo.py`, in which check episodes re-seed the training random numbers; the NeedlePick-with-demonstrations cell uses `experiment/needlepick.py`, where that was fixed. Results are learning curves with 30 check episodes per point.
- **28 Dec, second audit against the brief** (Claude doc "RL coursework - audit against the brief", section "Re-audit, 28 December"). Of the 13 problems of 26 Dec, nine are fixed, three partly and one is open. Twelve new points, the main ones: the paper is not started; the method must be explained in Yasmina's own words; the authors' original training code (OpenAI Baselines, TensorFlow 1.14) has never been run; no reference has been verified; no set-up script, environment file or full README yet.

## Still to run

1. `sh run_reproduction.sh` in `feasibility_test/` (12 runs, 3 at a time, about 2 hours).

## 28 Dec 2026: which version of SurRoL we use, and a first test of the authors' own training code

Found by Claude on 28 Dec while preparing the original-code check. Nothing here is a reported result.

1. Version of the simulator. Our clone (commit 10f7c8f, 11 Aug 2025) is the repository's default branch,
   `SR-VPPV`. The repository README says the IROS 2021 code is on branch `main` (last commit a903fa6,
   28 Jun 2023). The task files we use (`*_org.py` in `Benchmark/state_based/surrol/tasks`) differ from
   the 2021 files:
   - all three tasks: an endoscope arm (ECM) and a camera view are added to the scene; the shared arm file
     `psm_env.py` limits the yaw change per step to 20 degrees (2021: 30 degrees);
   - NeedlePick: `haptic = True` makes `_meet_contact_constraint_requirement` always true, so the needle is
     attached to the gripper as soon as both jaws touch it (2021: only after the needle is lifted); the
     contact test in `psm_env.py` was also rewritten (both jaws must touch a rigid object).
   NeedleReach's task logic is otherwise the same. Effect on our numbers: not yet measured.
   To do: say this in the paper's settings table; test NeedleReach and NeedlePick on the 2021 files.
2. Authors' training code. Installed on a Linux x86_64 machine (Claude's cloud workspace: Ubuntu 24.04,
   2 cores, Python 3.7.12, TensorFlow 1.14.0, gym 0.15.6, OpenAI Baselines commit ea25b9e, SurRoL `main`).
   Command: `run_baselines.py --num_env=2 --alg=her --env=NeedleReach-v0 --num_timesteps=1e5 --n_cycles=20 --seed=0`
   (the settings of the authors' `run/her_ecmreach.sh`, with NeedleReach). It trains: test success rate by
   epoch 0.15, 0.60, 0.95, 0.65, then 1.00 from epoch 4 to at least epoch 10 (about 40 s per epoch).
   One seed, launched by the agent, on the agent's machine. Recipe: `feasibility_test/original_code/`.
3. Reference checklist created (Claude Sheet "RL coursework - reference checklist"): 38 candidate
   references; 29 arXiv records and 17 DOIs checked against arXiv/Crossref for title, authors and year (one more DOI found but its second check did not run).
   What each paper says is NOT yet checked; Yasmina opens each one and records the date.

4. Measured difference between the two versions (Claude's workspace, same start seeds and same actions, 28 Dec):
   in the 2021 files the simulator runs for 0.25 s after each reset before the needle position is read
   (`step(0.25)` in `surrol_env.py`), so the needle has settled on the tray; the default-branch files omit this
   step. Result: the needle, and with it the NeedleReach target and the NeedlePick grasp point, is 2.27 mm lower
   in the 2021 files (same in the table plane; the target height is constant across episodes in both versions).
   With identical random actions the tool-tip positions are identical in NeedleReach. The task's own scripted
   controller succeeds in 30 of 30 episodes in both versions, for NeedleReach and NeedlePick.
5. Version check prepared: `experiment.py` and `needlepick.py` take `SURROL_VERSION=2021` (2021 release in
   `SurRoL_2021/`, results in `experiment/results_2021/`; nothing in `results/` is read or changed; default
   behaviour unchanged, checked). `experiment/run_2021_check.sh` clones branch `main` at a903fa6 and runs
   NeedlePick training (5 seeds), NeedleReach training (td3_clean, ddpg_clean, 5 seeds each) and the planned
   50-episode NeedleReach test. Not yet run.

## 28 Dec 2026, 12:40 to about 14:35: reproduction table completed with 5 seeds per cell

`sh feasibility_test/run_reproduction.sh` (script `train_surrol_herdemo.py`, DDPG + HER, 100,000 steps, default-branch
SurRoL files, 3 runs at a time). Success rate in the last check of each run (30 episodes at 100,000 steps):

| Task | Without demonstrations (authors' HER settings) | With 100 demonstrations (authors' HER+DEMO settings) |
|---|---|---|
| GauzeRetrieve | 0, 0, 0, 0, 0 % (0 % at all 20 checks of every seed; seeds 0-2 from 26 Dec, seeds 3-4 today) | 66.7, 60.0, 56.7, 63.3, 86.7 % (mean 66.7 %; all five today) |
| NeedlePick | 0, 0, 0, 0, 0 % (0 % at all 20 checks of every seed; all five today) | not rerun today: the 5-seed result is the one of 27 Dec from `experiment/needlepick.py`, 80.5, 70.0, 74.0, 41.0, 71.0 % on 200 test episodes (mean 67.3 %) |

Notes for the paper: (1) the NeedlePick-with-demonstrations cell comes from a different script and a larger test
(200 episodes) than the other three cells (30-episode last check); say so under the table. (2) A 30-episode check is
coarse (one episode = 3.3 points) and the last check of a run swings between checks (best checks of the GauzeRetrieve
runs: 76.7, 93.3, 80.0, 86.7, 93.3 %). (3) Paper, Fig. 5 read by eye: HER alone 0 on both tasks; HER+DEMO about
0.78 on GauzeRetrieve and about 0.55 on NeedlePick at 50 epochs. (4) `train_surrol_herdemo.py` saves no policies.

## 28 Dec 2026, afternoon: code prepared, not yet run (predictions written before the runs)

- `experiment.py`: three new conditions, each one change from its parent, to explain the critic's value estimates
  (exploratory): `td3_notargetnoise` (TD3 without noise on the target action), `td3_delay1` (TD3 with the actor
  updated on every step), `ddpg_nocap` (DDPG whose critic target is not capped at 0; lower limit kept). New command
  `values`: tests them without position error on the 200 confirmation episodes, into `results/eval_values/`.
  Checked on Claude's machine: the existing conditions (`td3_clean`, `ddpg_clean`, `td3_1critic`) give identical
  learning-curve output with the old and the new file (same seed, 400 steps).
- Predictions (also in the design document, section "Additions of 28 December"): V1 removing the target noise moves
  TD3's gap (critic's first estimate minus return obtained; -3.39 for TD3) towards zero by at least 1.5; V2 removing
  the delay changes it by less than 1.0; V3 removing the cap makes DDPG's estimate (+0.04) more positive by at least
  0.5. Thresholds chosen before the runs, arbitrary. All three reported whatever the outcome.
- `make_figures.py`: adds `tables/value_estimates_ablations.csv`, `value_estimates_ablations_per_seed.csv` and
  `figures/fig_value_ablations` when `results/eval_values/` is complete. Tested with made-up numbers only.
- `experiment/run_tonight.sh`: runs `run_2021_check.sh`, then the ablations (train, values), then `make_figures.py`.
- `feasibility_test/original_code/setup_original_code.sh`: sets up the authors' own stack (Python 3.7, TensorFlow
  1.14, OpenAI Baselines ea25b9e, SurRoL branch main a903fa6) on the Mac as Intel builds under Rosetta and runs a
  2-epoch NeedleReach test. `run_baselines.py` now also skips the Linux-only EGL renderer where it is missing.
  Tested on Linux only (2 epochs: test success 0.55, 0.45); not tested on a Mac.
- The first authors'-code run on Claude's Linux machine (see above) was stopped by the system at epoch 15 of 50:
  test success 1.00 from epoch 4 to epoch 15.
- Reference checklist and Lecture 8 Sections 3 and 4 covered with Yasmina today.

## 28 Dec 2026, 15:30 to 15:36: the authors' original training code runs on the Mac

`bash feasibility_test/original_code/setup_original_code.sh` (run by Yasmina). Environment `surrol37`: Intel builds
of Python 3.7, TensorFlow 1.14.0, gym 0.15.6, OpenAI Baselines (commit ea25b9e) and SurRoL branch main (a903fa6),
run through Apple's Rosetta translation on the M5 MacBook Pro. The 2-epoch smoke test of the authors' HER training
on NeedleReach (`run_baselines.py --num_env=2 --alg=her --env=NeedleReach-v0 --num_timesteps=4000 --n_cycles=20
--seed=0`) completed: test success 0.00 and 0.10 after epochs 0 and 1 (log in `original_code/logs/smoke_test/`).
The same command with the same seed gave 0.55 and 0.45 on Claude's Linux machine, so runs are not identical across
the two machines; two epochs say nothing about final performance. This is a set-up test, not a reported result.
Pushed before it: commit 5c255f2 (predictions for the value-estimate ablations and the version check).

## 28 Dec 2026, 17:40: long batch started; script for the full original-code runs prepared

- 17:40 Yasmina started `caffeinate -i sh run_tonight.sh` (2021 version check, then the value-estimate ablations).
- `feasibility_test/original_code/run_original_code.sh` (not yet run): the authors' own training code on the Mac,
  5 seeds each, 100,000 steps: (A) NeedleReach, HER, settings of the authors' `run/her_ecmreach.sh` with the task
  name changed; (B) NeedlePick, HER + demonstrations, the authors' `run/herdemo_needlepick.sh` unchanged; (C) as B
  with the batch size forced to 1024. Results go to `original_code/runs/`. Tested on Claude's Linux machine with one
  seed and 2 epochs per variant (all three ran; no reported result).
- Found while testing, in the source of public OpenAI Baselines (commit ea25b9e, `baselines/her/her.py`):
  `prepare_params` copies the default batch size (256) into the DDPG settings at line 119, and the command-line
  settings are applied only afterwards (`params.update(kwargs)`, line 124). So `--batch_size=1024` in the authors'
  NeedlePick command has no effect in public Baselines: training uses batches of 256, of which 128 are demonstration
  samples (the run log prints `_batch_size: 256`). `--random_eps`, `--noise_eps`, `--n_cycles` and the demonstration
  settings do take effect. The authors' README says they used a modified Baselines, which is not published, so the
  batch size they actually trained with is not known. Our re-implementation (`experiment/needlepick.py`) uses 1024
  with 128 demonstration samples, as the command reads. Variant C tests the 1024 reading with the authors' code.
- Three compatibility steps are needed to run the authors' commands with the public packages, all in wrapper files
  and none changing SurRoL or Baselines: register the environments with gym; let Baselines read the demonstration
  file under NumPy >= 1.16.3 (`allow_pickle`); skip the Linux-only EGL renderer on macOS. The authors'
  demonstration script opens a simulator window; `make_demos.py` runs it without one. It sets no random seed, so
  the demonstration file is saved with the runs (`runs/data_NeedlePick-v0_random_100.npz`, with its md5).

## 28 Dec 17:40 to 29 Dec 01:27: results of the two long batches (both run by Yasmina on the Mac)

### A. `run_tonight.sh` (17:40 to 20:37)

1. NeedlePick on the 2021 release files, our code (`needlepick.py`, DDPG + HER + demonstrations, 100,000 steps,
   about 19 min per run; 200 test episodes, start seeds 40000 to 40199): seed 0 9.5%, seed 1 55.5%, seed 2 25.5%,
   seed 3 24.5%, seed 4 50.0%; mean 33.0% (95% seed-bootstrap interval 19 to 48). Scripted controller 99.5%.
   Same code on the default-branch files (27 Dec): mean 67.3% (53 to 77). Difference -34 points (-53 to -14).
   The warning "Joint position out of valid range!" (printed by `surrol/robots/arm.py`) occurs 3 to 55 times per run
   on the 2021 files and 0 times on the default-branch files.
2. NeedleReach on the 2021 release files, our code: `td3_clean` and `ddpg_clean`, 5 seeds each, all at 100% in the
   last training check (about 8 min per run). Planned 50-episode test, mean success over seeds, default-branch
   files -> 2021 files:
   td3_clean: none 100->100; jitter 1/2/3/5/8 mm 100->100, 100->100, 86->87, 44->47, 16->20;
   offset 1/2/3/5/8 mm 100->100, 81->80, 50->52, 17->20, 5->7.
   ddpg_clean: none 100->100; jitter 96->100, 98->100, 95->96, 51->52, 32->33; offset 83->83, 56->54, 34->34,
   13->14, 5->3.
   td3_clean + running mean: none 100->100; jitter 100->100, 100->100, 100->100, 100->100, 98->99; offset as td3_clean.
   scripted: none 100->100; jitter 100->100, 100->100, 98->98, 84->84, 52->54; offset 100->100, 84->80, 50->52,
   20->20, 4->4.
   (The 2021 policies are newly trained on the 2021 files; the test seeds and error draws are the same.)
3. Value-estimate ablations (15 training runs, all at 100% in the last check; 200 confirmation episodes without
   error; table `results/tables/value_estimates_ablations.csv`, figure `fig_value_ablations`). Critic's first
   estimate minus the return obtained, mean of 5 seeds [95% seed-bootstrap interval]; difference from the parent:
   ddpg_clean +0.04 [0.02, 0.06]; ddpg_nocap +0.39 [0.25, 0.59], difference +0.35 [0.21, 0.54];
   td3_clean -3.39 [-3.52, -3.27]; td3_1critic -3.06, difference +0.33 [0.16, 0.51];
   td3_delay1 -3.54 [-3.66, -3.41], difference -0.15 [-0.33, +0.02];
   td3_notargetnoise -0.01 [-0.06, +0.03], difference +3.38 [3.25, 3.51]. Success without error 100% everywhere.
   Against the predictions written before the runs: V1 (target noise, at least +1.5) supported; V2 (delay, within
   1.0) supported; V3 (cap, at least +0.5) NOT met at the stated threshold: the direction is as predicted and the
   interval excludes 0, but the size is +0.35.

### B. `run_original_code.sh` (20:42 to 01:27): the authors' own code (Baselines ea25b9e, TensorFlow 1.14.0, SurRoL a903fa6)

Environment as printed: Python 3.7.12 x86_64 (Rosetta), gym 0.15.6, NumPy 1.21.6. 100,000 steps = 50 epochs; success on
20 test episodes after each epoch (`runs/<run>/progress.csv`). Demonstration file md5 4bb55946aa7b031b1273b03793d4e86a.
- NeedleReach, HER, seeds 0-4: first epoch (counted from 0) with 100% test success: 3, 4, 7, 2, 2. After that every
  epoch is at 100% except one (seed 3, last epoch, 65%). Paper, Fig. 5 read by eye: 100% at about epoch 13 to 14.
- NeedlePick, HER + demonstrations, command unchanged (batch of 256 in effect): last epoch 65, 75, 70, 70, 80%
  (mean 72%); mean of the last 5 epochs per seed 66, 69, 71, 42, 69% (mean 63.4%, interval 53 to 70).
- NeedlePick, batch size forced to 1024: last epoch 80, 80, 45, 80, 90% (mean 75%); last 5 epochs 71, 74, 45, 81,
  77% (mean 69.6%, interval 57 to 78). Difference 1024 minus 256 (last 5 epochs): +6 points (-8 to +20).
- Paper: about 55% at 50 epochs (Fig. 5, by eye); 81.3 +/- 1.5% in Table III (200 episodes, training length not given).
- "Joint position out of valid range!" warnings per run: 0 in NeedleReach; 3 to 242 in NeedlePick (also present in
  our native runs on the 2021 files, see A1, so not specific to Rosetta).

### What this shows, and what is open

- NeedleReach: the authors' code, our code on the default-branch files and our code on the 2021 files agree.
- NeedlePick: on the same 2021 files the authors' code reaches about 63 to 72%, our re-implementation 33%. The
  re-implementation therefore does NOT match the authors' code on NeedlePick. On the default-branch files it
  reaches 67%. Cause not yet known. The NeedlePick tests with position errors (N1 to N3) used our policies on the
  default-branch files. To do: compare the two implementations line by line; decide what the paper reports.

## 29 Dec 2026, 02:25: decided before running: the whole NeedleReach study repeated on the 2021 release

`experiment/run_2021_full.sh`: trains `td3_jit2`, `td3_jit5` and `td3_1critic` on the 2021 files (5 seeds each) and
runs the planned test, the confirmation test, the plane/height test and the traces there, into `results_2021/`.
Same hypotheses H1 to H3 with the same thresholds, same seeds and error draws. Known at this point: on the 2021
files `td3_clean`, `ddpg_clean`, the running-mean filter and the scripted controller give the same planned-test
success as on the default-branch files (within 4 points); the noise-trained conditions have not been run there.
Both versions will be reported whatever the outcome.

## 29 Dec 2026, 02:30 to 02:45: a defect found in our NeedlePick training code (not yet re-run)

Looking for the reason why our NeedlePick code reaches 33% on the 2021 files where the authors' code reaches 63 to 72%.
- Found by comparing `experiment/needlepick.py` with `baselines/her` and by reading the saved normalisation numbers
  (`obs_stats.json` of the trained policies): our code normalised the desired goal with its own statistics. The lift
  target has the same height in every episode, so the standard deviation of that component was 0.000157 simulator
  units (0.03 mm). With the clip at 5 standard deviations, every hindsight goal more than about 0.16 mm away from the
  target height was clipped to the same value: the networks could not tell goal heights apart. The authors' code has
  one goal normaliser fed by relabelled goals, and `experiment.py` (NeedleReach) already used shared goal statistics
  for this reason. `needlepick.py` kept the per-part normalisation of the first test script of 25 Dec. This is a
  defect of our re-implementation (written by Claude), present in all NeedlePick runs of 25 to 28 Dec, on both
  versions of the simulator.
- Whether it explains the gap is not yet known. Correction prepared: `NP_NORM=shared` (desired goal normalised with
  the achieved goal's statistics, variance floor 1e-4, as in `experiment.py`); results go to `needlepick_sharednorm/`;
  without the variable the code behaves exactly as before (checked: identical test file for the same seed).
- Planned run (`experiment/run_needlepick_corrected.sh`): corrected code, 5 seeds, on the 2021 files and on the
  default-branch files, then the tests with position errors and the plane/height test on both.
  Written before the run: (P1) on the 2021 files the corrected code reaches a mean success of at least 50%, at least
  15 points above the 33.0% of the uncorrected code; (P2) hypotheses N1 to N3 are tested again on the corrected
  policies with their thresholds unchanged. The uncorrected results stay in the repository and are reported as such.
  While this was written, one diagnostic run of the corrected code (seed 0, 2021 files) was in progress on Claude's
  machine; its outcome was not yet known.

## 29 Dec 2026, 03:35: outcome of the diagnostic run, and analysis code added (no reported result here)

- Diagnostic run on Claude's Linux machine, NOT a result for the paper: corrected code (`NP_NORM=shared`), 2021 files,
  seed 0, 100,000 steps. Success in the 30 check episodes, every 5,000 steps:
  0.00 0.17 0.23 0.23 0.43 0.27 0.27 0.40 0.13 0.37 0.50 0.63 0.60 0.80 0.73 0.77 0.97 0.93 0.87 0.80;
  final test 81.5% of 200 episodes. The uncorrected code with the same seed on the Mac: 9.5%; its 5-seed mean: 33.0%.
  One seed on another computer shows a direction only. Predictions P1 and P2 above were written when this run was
  at 10,000 steps (success 0.17); they are tested by the 5 seeds of `run_needlepick_corrected.sh` on the Mac.
- `run_needlepick_corrected.sh` now waits until no other job runs, and at its end rebuilds all tables and figures
  (`make_figures.py` for `results/` and `results_2021/`) and runs the new `make_comparison.py`.
- `experiment/make_comparison.py` (new; reads saved files only): tables `original_code_runs.csv`,
  `original_code_summary.csv`, `reproduction_table.csv`, `reproduction_differences.csv`, `version_success_*.csv`,
  `version_comparisons_*.csv` and figure `fig_reproduction` (authors' code and ours on the 2021 files).
  `make_figures.py`: the NeedlePick part now also runs for `needlepick_sharednorm/` (names start with
  `needlepick_corrected`). Checked: with the files of 28 Dec all 17 existing tables come out identical to before.
- Epoch numbering of the authors' runs: the entry of 29 Dec above counts epochs from 0 as Baselines prints them
  (first epoch at 100%: 3, 4, 7, 2, 2). `original_code_runs.csv` counts completed epochs from 1 (4, 5, 8, 3, 3).
- `docs/settings_table.md` (new): paper / authors' code as it runs / our code, setting by setting, and the
  differences between the two versions of the simulator files.

## 29 Dec 2026, 02:30 to 06:04: the whole NeedleReach study on the 2021 release (run on the Mac); read 10:40

`run_2021_full.sh` finished at 06:04. All 25 training runs reached 100% in their last check. Tables computed by
Claude from a copy of the Mac's result files with `make_figures.py --results results_2021` and `make_comparison.py`;
the same tables are written into the repository when these scripts run on the Mac (end of
`run_needlepick_corrected.sh`). Differences in success rate, mean of 5 seeds [95% interval over seeds];
default-branch files first, 2021 files second.

- H1 (clean TD3, jitter 5 mm minus no error, planned test): -0.556 [-0.580, -0.540] and -0.532 [-0.572, -0.496].
  Supported on both.
- H2 (offset minus jitter, clean TD3): at 2, 3, 5, 8 mm: -0.188, -0.356, -0.272, -0.108 and -0.200, -0.348, -0.272,
  -0.132; every interval excludes 0 on both. Supported on both.
- H3 (training with noise minus clean TD3). Offset 3 mm: td3_jit2 +0.188 [0.124, 0.256] and +0.168 [0.112, 0.228];
  td3_jit5 +0.176 and +0.156. Jitter 5 mm: td3_jit5 +0.096 [0.056, 0.136] and +0.092 [0.032, 0.148]; td3_jit2 +0.040
  [0.004, 0.076] and +0.032 [-0.016, 0.080]. No cost without error on either. Same reading on both: a gain of at
  most about 19 points, far below the running-mean filter under jitter (+0.556 and +0.528 at 5 mm).
- Critic's value minus return at the first step (confirmation episodes): TD3 -3.39 and -3.49; TD3 with one critic
  -3.06 and -3.16; DDPG +0.04 and -0.04.
- Plane/height test, offset in height 5 mm, td3_jit2 minus clean TD3: +0.174 [0.134, 0.214] and +0.186 [0.142, 0.236].
- All comparisons: of 58 in the planned test, 51 give the same answer on both versions to "does the interval
  exclude 0"; of 69 in the confirmation test, 57. Every comparison where the two versions differ is at most about
  6 points in size on both versions. No comparison of 10 points or more changes sign or loses its interval.
- Reading: the NeedleReach findings do not depend on which of the two versions of the SurRoL files is used.

## 29 Dec 2026, 13:00: a second defect check, and exploratory additions decided BEFORE running them

### Found by reading the code (no run): the reproduction table of 26 to 28 Dec has the same normalisation defect

`feasibility_test/train_surrol_herdemo.py` (GauzeRetrieve with and without demonstrations, NeedlePick without
demonstrations) normalises the desired goal with its own statistics, as `needlepick.py` did before the correction of
29 Dec. In GauzeRetrieve the goal height is also the same in every episode (`_sample_goal` in the task file). The
numbers of that table (GauzeRetrieve 66.7% with demonstrations, 0% without; NeedlePick 0% without) were therefore
obtained with the defect. They stay in the repository as they are. To do (30 Dec): corrected runs for these cells.

### Exploratory additions (`experiment/run_additions.sh`), written before any of them was run

Reason: a reader from outside would ask these questions and the study did not answer them. All are labelled
exploratory in the paper: they were added after the main results were known. Tests: the 200-episode confirmation
test set (same start seeds and error draws as `eval_confirm/`), results in `eval_additions/`. New training is done
on the IROS 2021 release only (5 seeds each, settings otherwise unchanged); the tests of existing policies also on
the default-branch files. What is expected is written here so that the outcome can be held against it; a
difference "within 5 points" means that its 95% interval over seeds includes 0 or that it is smaller than 5 points.

- E1, which of TD3's three changes causes the difference between DDPG and TD3 under position errors. Known: DDPG
  is 8 to 28 points worse than TD3 under offsets of 1 to 3 mm and 7 to 9 points better under jitter of 3 to 5 mm
  (confirmation test, both versions); TD3 with one critic is within 5 points of TD3. Not yet tested with errors:
  TD3 without the delay (`td3_delay1`) and TD3 without target noise (`td3_notargetnoise`). Expected: the version
  without target noise behaves like DDPG (within 5 points of DDPG at offset 2 mm and at jitter 5 mm), the version
  without the delay like TD3, because target noise was also what changed the critic's value estimate.
- E2, training with jitter for DDPG (`ddpg_jit2`, `ddpg_jit5`); H3 used TD3 only. Expected: as for TD3, a gain of
  at least 10 points over `ddpg_clean` under an offset of 3 mm, and no loss without error.
- E3, training with an offset instead of jitter (`td3_off2`, `td3_off5`: one error drawn per training episode for
  acting, and one per sampled transition, the same on state and next state, for learning). Expected: a gain under
  an offset of 3 mm at least as large as with jitter training (at least 15 points over `td3_clean`), and success
  under an offset of 5 mm still below 50%, because the policy cannot observe the offset.
- E4, training twice as long (`td3_clean_100k`, 100,000 steps = the 50 epochs of the paper's Fig. 5). Expected:
  within 5 points of `td3_clean` at every setting.
- E5, the running-mean filter on other policies (tests only): on `td3_jit5` policies and on `ddpg_clean` policies.
  Expected: at least 95% success under jitter of 5 mm for both; under an offset of 3 mm the filtered `td3_jit5`
  policies keep a gain of at least 10 points over the filtered `td3_clean` policies.
- Also trained on the 2021 release, so that every analysis exists on the paper's version of the code: the three
  value-estimate ablations (`td3_notargetnoise`, `td3_delay1`, `ddpg_nocap`), with the value test. Expected: V1 to
  V3 read as on the default-branch files.
- Code: `experiment.py` gains these conditions, offset training, a training length per condition and the command
  `additions`; `make_figures.py` gains the tables `success_additions.csv`, `comparisons_additions.csv` and the
  figures `fig_ablations`, `fig_training_noise`. Checked before delivery: `td3_jit2` and `ddpg_clean` give the same
  learning-curve file with the old and the new script (seed 3, 400 steps); all 17 existing tables come out identical.
- Not done and stated as limits: other kinds of error (delay, orientation, errors on the robot's own state), other
  tasks, image input, a real robot, and tests of the authors'-code policies under position errors.

### Rule of 27 Dec that may now apply (NeedlePick)

The design fixed on 27 Dec says: if N1 is supported, five more seeds are trained with 2 mm jitter on the needle
position (N4, N5). N1 was missed by 0.3 points with the defective code. P2 re-tests N1 to N3 on the corrected
policies; if N1 is supported there, the follow-up runs are due by that rule. `needlepick.py` has no training with
noise yet; to be written on 30 Dec if needed.

## 29 Dec 2026, 14:00: corrected NeedlePick on the 2021 release (read from the Mac's files while the run continued)

`run_needlepick_corrected.sh` had finished its 2021 part (training, tests with errors, plane/height test) and was
training on the default-branch files. Tables computed by Claude from a copy of the result files with
`make_figures.py --results results_2021` and `make_comparison.py`; the run writes the same tables at its end.

- Success of the corrected code, 200 test episodes per seed: 83.5, 87.0, 63.5, 54.5, 43.0%; mean 66.3%
  (95% interval over seeds 51.7 to 80.9). First code, same files: 33.0%. Difference +33.3 points (11.9 to 54.4).
  **P1 is met** (mean at least 50% and at least 15 points above 33.0%).
- Against the authors' code on the same files (mean of the last 5 epochs): +2.9 points (-14.1 to +21.1) against
  the runs as published (batch 256), -3.3 points (-21.3 to +15.9) against batch 1024. No difference shown; the
  intervals are wide (5 seeds each).
- P2, hypotheses N1 to N3 on the corrected policies (2021 files), thresholds unchanged:
  N1 not met: jitter of 2 mm lowers success by 15.8 points (10.3 to 21.7); threshold 20.
  N2 met at 2 mm (offset 17.8 points below jitter, 11.2 to 24.0) and not at 3 mm (9.7 points, 6.3 to 13.2);
  threshold 10. Same reading as with the first code.
  N3: running mean lowers success without error by 66.2 points (met, threshold 20); exponential average lowers it
  by 3.6 points (met, at most 5); exponential average under jitter of 2 mm gains 5.5 points (3.6 to 7.7), NOT the
  10 points required. N3 is therefore met in two of its three parts. With the first code all three parts were met:
  this conclusion changes with the correction and is reported so.
- Decided now, before the default-branch tests of the corrected policies exist: the rule of 27 Dec (train with
  noise only if N1 is supported) is applied to the 2021 release, the paper's version of the code. N1 is not
  supported there, so the rule does not call for NeedlePick policies trained with noise. Because a reader would
  still ask whether training with noise helps on the second task, such runs may be added as an exploratory
  addition (code not written yet; decision on 30 Dec), and would be reported as not required by the rule.

## 29 Dec 2026, 14:05: two more batches prepared (written before running)

- `experiment/run_reproduction_corrected.sh`: the other cells of the reproduction table with the corrected
  normalisation: GauzeRetrieve with and without demonstrations, NeedlePick without; 5 seeds, 100,000 steps, 200 test
  episodes per seed; 2021 release, then default-branch files. Code: `experiment/needlepick_tasks.py`, which is
  `needlepick.py` plus two switches (`NP_TASK=gauzeretrieve`, `NP_DEMOS=0`). It is a separate file only because
  `needlepick.py` was in use by a running job when it was delivered; checked: without the switches it gives the
  same test file as `needlepick.py` (seed 2, 600 steps, 2021 files). The two files will be merged on 30 Dec.
  Without demonstrations the Baselines defaults are used (batch 256, noise 0.2, random actions 0.3, actor loss
  not scaled); the first version of these cells had kept the actor-loss weight 0.001.
  Expected: GauzeRetrieve with demonstrations at least 63% on the 2021 files (paper's Fig. 5: about 0.78 read by
  eye; first version on the default-branch files: 66.7%); without demonstrations below 10% for both tasks (paper: 0).
- `feasibility_test/original_code/test_original_policies.py` (+ `run_test_original_policies.sh`): the 15 policies
  saved by the authors' code are tested on our fixed test episodes (200 per policy; NeedlePick start seeds
  40000-40199, NeedleReach 30000-30199), so that both kinds of policy are compared on the same episodes. Checked on
  Claude's machine: a policy trained there with the authors' code (NeedleReach, 4 epochs, 100% in its own tests)
  loads and reaches 100% of 30 fixed episodes; the same start seed gives the same needle and target position in
  both software environments (NeedlePick, seed 40000). Expected: NeedlePick within 10 points of the last-5-epoch
  means (63.4% and 69.6%); NeedleReach at least 95%, except possibly seed 3, whose last training epoch tested at 65%.
- `experiment/run_night_29dec.sh` runs the additions (E1 to E5), these two batches, and the tables, in this order.
- `make_comparison.py` now also lists these cells and the same-episode comparison in `reproduction_table.csv` and
  `reproduction_differences.csv`.

## 29 Dec 2026, 22:45: first outcomes of the additions (default-branch files; read while the batch continued)

Part A of `run_additions.sh` (tests only, policies of 27-28 Dec, 200-episode confirmation test) was finished; part B
(2021 release) had finished its 40 training runs (all 100% without error in their last check) and its value tests.
Tables computed by Claude from a copy of the Mac's files with `make_figures.py`; the batch writes them at its end.
Differences in success, mean of 5 seeds [95% interval over seeds].

- E1 supported. TD3 without target noise against TD3: jitter 3 and 5 mm +0.093 [0.066, 0.118] and +0.085
  [0.051, 0.117]; offset 1, 2, 3 mm -0.087 [-0.150, -0.039], -0.190 [-0.270, -0.100], -0.094 [-0.135, -0.042].
  DDPG against TD3 for comparison: +0.086, +0.073; -0.177, -0.280, -0.123. TD3 without target noise against DDPG:
  jitter 5 mm +0.012 [-0.025, 0.044]; offset 2 mm +0.090 [-0.005, 0.185] (interval includes 0, but 9 points: target
  noise explains the jitter difference fully and about two thirds of the offset difference). TD3 without the delay
  and TD3 with one critic: within 5 points of TD3 at every setting listed in E1.
- E5. `td3_jit5` + running mean: 99.7% at jitter 5 mm (expected at least 95%: met); at offset 3 mm +0.189
  [0.155, 0.217] over filtered `td3_clean` (expected at least 10 points: met). `ddpg_clean` + running mean: 90.3%
  [83.4, 96.4] at jitter 5 mm (expected at least 95%: NOT met).
- E2, E3, E4 and the 2021 part of E1 and E5: tests running.

## 30 Dec 2026, 00:45: NeedlePick trained with jitter, prepared (written before running)

Exploratory, not required by the rule of 27 Dec (N1 is not supported on the corrected policies). Reason for running
it anyway: a reader will ask whether training with noise, the remedy tested on NeedleReach, carries over to the
second task. `experiment/run_needlepick_noise.sh`: 5 seeds, 2021 release, corrected code, 100,000 steps, jitter of
2 mm (standard deviation per axis) on the needle position during training, applied to the same parts of the
observation as in the tests; then the tests with errors and the plane/height test as for the clean-trained policies.
Results in `results_2021/needlepick_sharednorm_jit2/`; comparison table `needlepick_jit2_vs_clean.csv`.

- Predictions: those written on 27 Dec. N4: at least 10 points more success than the clean-trained policies under
  jitter of 2 mm. N5: the gain is larger for errors on height only than for errors on the table plane only.
- Known before running: the two sets of policies are trained separately, 5 seeds each, and the clean-trained seeds
  range from 43.0% to 87.0% without error. An interval of about +/-15 to 20 points on the difference is to be
  expected (seen in a dry run of the table code with a copy of the clean results as stand-in), so a true gain of 10
  points may not be distinguishable from none. Whatever comes out is reported with its interval.
- Code: `needlepick.py` is now `needlepick_tasks.py` (29 Dec) plus the switch `NP_TRAIN_JIT`. Checked: without the
  switch it gives the same test file as before (seed 2, 600 steps, 2021 files); with it a short run completes.
  `make_figures.py` gains the tables for this folder; checked: all existing tables come out identical.
- A sanity run of the jitter training on Claude's machine (seed 0, full length) was started at 00:37; its outcome is
  added below. It is not a result for the paper.
- Outcome of the sanity run on Claude's machine (seed 0, 2021 release, 2 mm training jitter, full length; NOT a result
  for the paper): it completed; success in the 30 check episodes stayed between 0 and 17% during the whole run, and
  the final test gave 10.5% of 200 episodes. The corrected code without training jitter reached 81.5% with the same
  seed on the same machine (29 Dec). One seed, but the direction is clear: with jitter of 2 mm in training, this
  seed hardly learned the grasp in 50 epochs.
- Decided at 02:00 on 30 Dec, after this sanity run and before any run on the Mac: a second level, 1 mm, is added
  to `run_needlepick_noise.sh` (5 seeds, same tests; results in `needlepick_sharednorm_jit1/`), so that the paper
  does not rest on one training-noise size that may simply be too large for a grasp. No threshold is set for 1 mm;
  it is reported descriptively. The 2 mm level and N4, N5 stay as designed on 27 Dec. That the 1 mm level was
  chosen after seeing a one-seed result for 2 mm is stated in the paper.

## 30 Dec 2026, 10:45: outcomes of the night batch (`run_night_29dec.sh`) and of `run_needlepick_noise.sh`

Everything finished on the Mac without errors. Numbers are from the tables the scripts wrote on the Mac
(`results/tables/`, `results_2021/tables/`). Differences in success, mean of 5 seeds [95% interval over seeds];
confirmation test unless stated. Each expectation is held against what was written before the runs.

### Reproduction table, corrected code (expectations of 29 Dec 14:05)

- GauzeRetrieve with demonstrations: 76.0% [68.7, 83.3] on the 2021 release (75.5, 65.0, 88.0, 69.0, 82.5) and 79.4%
  [75.9, 83.7] on the default-branch files; paper's Fig. 5 about 0.78 (read by eye). Expected at least 63%: met.
  The first version (defect, default-branch files, 30-episode checks) had given 66.7%.
- Without demonstrations: 0% in every seed for GauzeRetrieve and NeedlePick, on both versions (paper: 0). Met.
- The authors'-code policies on our 200 fixed test episodes (2021 release): NeedleReach 100, 100, 100, 84.5, 100%;
  NeedlePick as published (batch 256 in effect) 66.0, 53.5, 69.0, 59.5, 70.0%, mean 63.6% [57.8, 68.8]; batch 1024
  forced 82.5, 83.0, 68.0, 75.5, 83.0%, mean 78.4% [72.5, 82.9]. Expected within 10 points of the last-5-epoch
  means (63.4%, 69.6%): met (0.2 and 8.8 points). Paper's Table III: 81.3%.
- On these same episodes: batch 1024 minus batch 256 = +14.8 points [7.1, 22.4]: the batch size the authors' script
  names matters, and with it their code comes within 3 points of their Table III. Our corrected code (66.3%) minus
  the authors' code: +2.7 [-13.1, 18.4] against batch 256, -12.1 [-27.4, 3.4] against batch 1024. Reading: our code
  matches the authors' code as published; against their code with the batch of 1024 it is 12 points lower with an
  interval that includes 0. Our code uses a batch of 1024, so this remaining difference is not explained.

### Additions E1 to E5

- E1, default-branch files: supported (entry of 29 Dec 22:45). 2021 release: TD3 without target noise minus TD3:
  jitter 3 and 5 mm +0.074 [0.059, 0.090], +0.061 [0.041, 0.080] (DDPG: +0.078, +0.082); offset 2 and 3 mm -0.106
  [-0.223, 0.016], -0.007 [-0.070, 0.058] (DDPG: -0.237, -0.085). Against DDPG at offset 2 mm: +0.131 [0.035, 0.225]:
  NOT within 5 points. So: target noise explains DDPG's advantage under jitter on both versions; of DDPG's
  disadvantage under offset it explains about two thirds on the default-branch files and under half on the 2021
  release. Without the delay and with one critic: within 5 points of TD3 on both versions. E1 is supported for
  jitter and only partly for offset.
- E2 (2021 release), DDPG trained with jitter minus DDPG: offset 3 mm +0.244 [0.194, 0.296] (2 mm level) and
  +0.298 [0.266, 0.325] (5 mm level); without error 0.000. Expected at least 10 points and no loss: met.
  Under jitter of 5 mm: -0.056 [-0.084, -0.031] and +0.068 [0.037, 0.100].
- E3 (2021 release), TD3 trained with an offset minus TD3: offset 3 mm +0.169 [0.121, 0.226] (2 mm) and +0.211
  [0.155, 0.270] (5 mm); against jitter training of the same size: -0.019 [-0.055, 0.016] and -0.004 [-0.054, 0.046].
  Success under an offset of 5 mm: 28.8% and 35.7%. Expected at least 15 points, at least as much as jitter
  training, and below 50% at 5 mm: met (equal to jitter training, not larger). Not expected: offset training of
  5 mm also helps under jitter of 5 mm, +0.189 [0.145, 0.236], more than jitter training of 5 mm (+0.058 [0.003, 0.117]
  between the two).
- E4 (2021 release), TD3 trained for 100,000 steps minus TD3: at most +0.045 [-0.027, 0.130] (offset 2 mm).
  Expected within 5 points everywhere: met.
- E5: `td3_jit5` + running mean under jitter 5 mm: 99.7% and 99.6% (default, 2021); over filtered `td3_clean` at
  offset 3 mm +0.189 [0.155, 0.217] and +0.215 [0.161, 0.274]: met. `ddpg_clean` + running mean under jitter 5 mm:
  90.3% and 94.1%; expected at least 95%: NOT met on either version.
- V1 to V3 on the 2021 release (critic's value minus return): TD3 -3.49; without target noise -0.19 (difference
  +3.29); one critic +0.33; without delay +0.005; DDPG -0.04; DDPG without the cap +0.44 (difference +0.48, threshold
  0.5). Same reading as on the default-branch files: V1 and V2 supported, V3 not met at its threshold.

### NeedlePick trained with jitter (exploratory; predictions N4, N5 of 27 Dec)

- Success without error, 200 test episodes: trained with 2 mm jitter 16.0, 21.5, 22.0, 14.5, 22.5%, mean 19.3%;
  with 1 mm 26.0, 14.0, 38.0, 22.5, 11.5%, mean 22.4%; trained without (corrected code) 66.3%.
  Difference: -0.470 [-0.617, -0.322] and -0.439 [-0.604, -0.269].
- N4 (at least 10 points more than clean under jitter of 2 mm): NOT met; the difference is -0.273 [-0.389, -0.157].
  The jitter-trained policies are better only under jitter of 5 mm (+0.129 [0.080, 0.175]; 1 mm level: +0.182),
  where the clean-trained policies have almost stopped succeeding.
- N5 (gain larger for height-only errors than for plane-only errors): the difference of the two gains is positive
  in all four settings (+0.03 to +0.10 for the 2 mm level) but only one of eight intervals excludes 0. Not supported.
- Reading: training with jitter on the needle position, at 1 mm as at 2 mm, prevents most of the learning of the
  grasp within 50 epochs. The remedy that helped on NeedleReach does not carry over to NeedlePick in this form.
- Open point (found 30 Dec 10:45): 1 mm and 2 mm give almost the same result, so it is not shown that the loss
  grows with the size of the noise; a fault in the jitter path of the code would look the same. Control prepared:
  the same training with jitter of 0.01 mm (should reproduce the result without jitter if the code path is sound)
  and with 0.25 and 0.5 mm (`run_needlepick_noise_levels.sh`, training and the 200-episode test only).
  Written before running: with 0.01 mm the mean success is within 15 points of 66.3%.

## 30 Dec 2026, 12:45: the planned comparisons as one family (analysis only, no run)

`make_figures.py` now writes `comparisons_planned_adjusted.csv` and `comparisons_confirm_adjusted.csv`: the 28
comparisons that belong to H1, H2 and H3 (1 + 5 + 22) are treated as one family and each gets, beside its 95%
interval over seeds, a Bonferroni-adjusted interval (level 1 - 0.05/28 = 99.82%, same bootstrap over seeds).
Computed by Claude from a copy of the Mac's result files; the table is written on the Mac at the next run of the script.

- Planned test, default-branch files: 16 of 28 intervals exclude 0 at 95%, 14 after adjustment. H1 and every part
  of H2 from 2 mm upwards keep their interval (H1: -0.556, adjusted -0.592 to -0.540). The two that lose it are small
  gains of H3: `td3_jit2` under jitter 5 mm (+0.040) and `td3_jit5` under offset 2 mm (+0.084).
- Planned test, 2021 release: 13 of 28 at 95%, 10 after adjustment; H1 and H2 from 2 mm upwards unchanged (H1: -0.532,
  adjusted -0.592 to -0.484); the three that lose it are H3 gains of 6 to 9 points.
- Reading: the conclusions on H1 and H2 do not depend on the adjustment; H3's small gains under jitter are not
  reliable, which agrees with reporting H3 as not supported. All other comparisons in the paper (ablations,
  additions, NeedlePick) are exploratory and unadjusted, and are labelled so.
- With 5 seeds the adjusted interval is close to the widest that resampling 5 values can give; this is stated as a
  limit of the study.
- Checked: all previously existing tables come out identical with the changed script.

## 30 Dec 2026, 14:40: outcome of the control for NeedlePick trained with jitter (`run_needlepick_noise_levels.sh`)

Run on the Mac, 12:27 to 14:37, 2021-release files, corrected normalisation, 5 seeds per level, 200 fixed test
episodes per seed, no position error at test. Table: `experiment/results_2021/tables/needlepick_training_jitter_levels.csv`.

| training jitter (mm per axis) | per seed (%) | mean (%) | difference from no jitter, points (95% interval over seeds) |
|---|---|---|---|
| 0 (reference) | 83.5, 87.0, 63.5, 54.5, 43.0 | 66.3 | |
| 0.01 | 81.0, 76.0, 64.0, 33.0, 64.5 | 63.7 | -2.6 (-24.4 to 17.4) |
| 0.25 | 83.5, 46.5, 56.5, 54.0, 74.5 | 63.0 | -3.3 (-22.2 to 15.4) |
| 0.5 | 83.5, 55.0, 36.0, 35.5, 70.5 | 56.1 | -10.2 (-31.7 to 11.8) |
| 1 | 26.0, 14.0, 38.0, 22.5, 11.5 | 22.4 | -43.9 (-60.8 to -26.8) |
| 2 | 16.0, 21.5, 22.0, 14.5, 22.5 | 19.3 | -47.0 (-62.1 to -32.4) |

- Against the expectation written at 10:45 (with 0.01 mm the mean is within 15 points of 66.3%): **met** (63.7%).
  The code path that adds the jitter does not by itself lower success, so the low success at 1 and 2 mm is not
  explained by that kind of fault. The results of the 1 and 2 mm levels stand as reported at 10:45.
- What the control does not exclude: a fault whose effect grows with the size of the noise. The lines of
  `needlepick.py` that add the jitter (function `jitter`, used in `_prep` and `_sample_action`) were read again at
  14:35: the same error is added to the needle position, the relative position, the waypoint and the achieved goal
  of one observation; state and next state get separate errors, as jitter means; the reward and the relabelled goals
  use the stored positions without error. No fault found.
- Shape of the result: little change up to 0.5 mm (intervals include 0), a large loss at 1 mm and above. The cause
  of the step between 0.5 and 1 mm was not tested. Seed-to-seed spread is large at every level without loss
  (standard deviation 15 to 21 points), so the levels up to 0.5 mm cannot be told apart with 5 seeds.
- For comparison: the policies trained without jitter lose 15.8 points when 2 mm of jitter is added at test only.
  Training with 1 mm of jitter therefore costs more than testing with 2 mm.
- All of this is exploratory (levels chosen after earlier results were known) and is reported as such.

Also on 30 Dec (no run): reference check. Hwang et al. 2020 (`hwang2020calibration`) reports error in where the
robot goes (mean 2.96 mm before their calibration, 0.65 mm after), not error in camera estimates of an object's
position; the Introduction's sentence on camera estimates needs a different reference. Read for that purpose:
Özgüner et al. 2020 (robot sent to points located by the da Vinci endoscope: tool-tip error mean 2.1 mm, maximum
4.3 mm, 195 points) and Jiang et al. 2023 (needle position from endoscope images, simulation: average 1.76 mm).
Both added to `references.bib` with their Crossref records; to be opened and ticked by Yasmina before use.
`needlepick_tasks.py` is kept: it is the script that produced the corrected reproduction cells of 29-30 Dec.

## 30 Dec 2026, 15:00: repository files for reproduction (no run)

- `setup.sh` (new): downloads SurRoL at commits 10f7c8f (`SurRoL/`) and a903fa6 (`SurRoL_2021/`), makes the one
  change to `surrol_env.py` in the first, and creates the `rlcw` environment from `environment.yml`.
  Checked in Claude's Linux workspace (download and file change only, not the environment): the fingerprints (md5)
  of all 653 files under `SurRoL/Benchmark/state_based/surrol` match the copy on the Mac that produced the results.
  For `SurRoL_2021/surrol` all 159 files match; the Mac has one more file, the demonstration file that the
  authors' script wrote during the cross-check. So the only change to inherited files is the two-line EGL change.
  Not yet checked: creating the environment from `environment.yml` on a second machine.
- `make_environment_files.sh` (new): records both conda environments and the machine. To be run once on the Mac.
- `README.md` rewritten with the starter repository's headings and the eleven items of Section 10 of the brief;
  items still open are marked TO COMPLETE. `LICENSE_NOTES.md` added.
- `experiment/make_paper_tables.py` (new): writes tables in the template's layout from the existing success
  tables. Checked on a copy of the Mac's tables: no existing file changes; values agree with the CSV files.
- Trained policies stay in the repository (about 660 MB) and will be left out of the supplementary zip, with a
  link from the README, as the brief asks.

## 30 Dec 2026, 16:15: check that nothing is left to run, and a reproduction on a second machine (no reported run)

- Completeness, read from the Mac's files: every training condition has 5 finished seeds on both simulator
  versions (65 runs on the default-branch files, 115 on the IROS 2021 release); every test file that the scripts
  expect exists; no log contains an error; no raw result is newer than the tables made from it.
- One table step was missing: `python make_figures.py` had not been run for `results/` since the adjusted
  intervals were added at 12:45, so `results/tables/comparisons_*_adjusted.csv` did not exist on the Mac. The
  numbers for the default-branch files quoted at 12:45 came from the same script run on a copy. To be made on the
  Mac (tables only, no simulator).
- `experiment/make_configs.py` (new): one configuration file per condition in `configs/`, collected from each
  run's `config.json`. It checks that all seeds of a condition ran with identical settings and software versions:
  true for all 36 conditions. Training time: 180 runs, 44.9 hours (22.0 default branch, 22.9 IROS 2021 release).
- Second machine (Claude's Linux workspace, x86_64, not a reported result): fresh download of the repository at
  commit 9e82192; `setup.sh`; environment installed in full from `environment_portable.yml` (PyTorch 2.14.1,
  Stable-Baselines3 2.9.2, Gymnasium 1.4.0, NumPy 2.2.6). `make_figures.py` (both versions) and
  `make_comparison.py` reproduced every stored CSV table with identical content. One stored policy test repeated
  there (`td3_clean` seed 0, first 10 episodes of each of the 11 settings): same success in 108 of 110 episodes;
  final distance equal to 0.001 mm without error, differences growing with the error size (largest 7.1 mm at 8 mm
  jitter). Re-run tests are therefore close but not identical across processors; the paper's numbers are the Mac's.
- By design, written down on 29 Dec before running: the exploratory conditions E2 to E4 and NeedlePick trained
  with noise exist on the IROS 2021 release only. Not run on the default-branch files; the paper says which
  version each exploratory number comes from.
- References: Barragan et al. 2024 and Lin et al. 2024 added (closest earlier work); checklist sheet rows 39 to 42.
