# RL coursework – research question and experimental design

Dec 23, 2026 · @Yasmina

## Status and open decisions

The main experiment started on 25 December on NeedleReach only: 4 conditions × 5 seeds. The settings below were fixed after pilot runs and before any test with position errors.

**Done so far**

- SurRoL runs on the MacBook with five compatibility patches; training re-implemented in Stable-Baselines3.
- NeedleReach reproduced: TD3 + HER and DDPG + HER both reach 100% success in pilot and test runs.
- GauzeRetrieve learned from scratch (TD3 + HER, 2 seeds × 2 h): 0%, as the paper reports for grasping tasks without demonstrations.
- NeedlePick with demonstrations, authors’ settings: 63%, 80% and 77% success at 100,000 steps (seeds 0 to 2), each from one check on 30 episodes.
- Main experiment: all 20 training runs and all 27 evaluations finished on 25 December without errors. GauzeRetrieve was rerun from scratch with the authors’ settings on 26 December: 0% on all 3 seeds.

**Decisions**

| Decision | Choice | Date | Reason |
| --- | --- | --- | --- |
| Task for the main experiment | NeedleReach only | 25 Dec | GauzeRetrieve does not learn without demonstrations; one task fits the brief’s advice on a small, well-controlled study |
| Training budget | 50,000 steps (25 paper epochs) | 25 Dec | Pilots reach 100% by epoch 5–6; margin for noise-trained runs |
| Test noise levels | 0, 1, 2, 3, 5, 8 mm | 23 Dec | Unchanged |
| Training noise | Jitter 2 mm and 5 mm | 23 Dec | Unchanged |

**Change log** (changes after the design was first written on 23 December; all made before any test with position errors; no hypothesis’s prediction changed)

| Date | Change | Reason |
| --- | --- | --- |
| 25 Dec | Episodes always run 50 steps; success is measured at the last step | Matches the authors’ baselines code; removes lucky early successes under jitter |
| 25 Dec | Training follows the authors’ baselines-HER schedule and settings (see Experimental design) | NeedlePick with demonstrations learned only once the authors’ settings were copied; one schedule for every condition |
| 25 Dec | Budget 30,000 → 50,000 steps | Margin after pilots |
| 25 Dec | Achieved and desired goals share one normaliser | As in baselines; separate statistics clipped HER’s relabelled goals |
| 25 Dec | Main experiment on NeedleReach only | GauzeRetrieve result above |
| 25 Dec | H1 stated for jitter; offset tested through H2 | Under offset a drop of 20 points follows from geometry alone, so it was not a real test |
| 25 Dec | Learning-curve tests: 20 episodes on separate seeds (20,000–20,019) at epochs 1–10, 15, 20, 25 | Keeps the final test set unseen during training |
| 25 Dec | Extra test condition td3\_clean\_avg: the clean-trained TD3 policies with a running-mean filter on the observed target (no retraining) | Hard-to-beat comparison for training with noise (brief, Section 13): averaging is the obvious fix for jitter on a still target. Added before any test with position errors |
| 26 Dec | Intervals resample seeds and test episodes (two-level bootstrap); seed-only intervals are reported beside them | Added after the main results were seen: all seeds share the same 50 test episodes, so seed-only intervals are too narrow |
| 26 Dec | Confirmation test: every controller on 200 new episodes per setting (start seeds 30,000–30,199, new error draws) | Added after the main results were seen, to confirm them on episodes not used before. The 50-episode results stay as the planned analysis; both are reported |
| 26 Dec | Exploratory test: errors on the table plane only, and on height only | Added after the main results were seen, to test one explanation of the H3 outcome: the target height is the same in every episode (checked on 40 test episodes), so a noise-trained policy may learn to ignore it. Reported as exploratory |
| 26 Dec | Extra summaries from the saved policies, with no retraining: probability of improvement; critic value estimates against observed returns for DDPG and TD3; example tip paths | The standard set of results taught in Lab 8; added after the main results were seen and reported as descriptive |
| 26 Dec | NeedlePick proposed as a second task: 5 seeds with the authors’ demonstration settings, saved policies, a 200-episode test, then the same error tests. Its hypotheses will be written in this document before any NeedlePick test with errors | A numeric reproduction against Table III, and a grasping task for the main question. No NeedlePick result with errors exists at this date |
| 27 Dec | Confirmation, plane/height and tip-path tests run (26 to 27 Dec); tables and figures made with make\_figures.py. The repeat of one planned evaluation was identical to the original file | Record of when the added tests were run. The confirmation results agree with the planned 50-episode results |
| 27 Dec | NeedlePick design fixed: error model, controllers, hypotheses N1 to N5 and the rule for the follow-up runs (section “Second task”). NeedlePick training without errors started (needlepick.py, 5 seeds) | Written after the NeedleReach results were seen and before any NeedlePick test with errors was coded or run |
| 27 Dec | Ablation agreed: TD3 with one critic instead of two, 5 seeds, every other setting unchanged, tested on the 200-episode confirmation set. Not yet run | Lecture 8: a controlled comparison changes one thing; DDPG against TD3 changes three. Added after the main results were seen; reported as exploratory |
| 27 Dec | Intervals for comparisons between two settings of the same trained policies (jitter against no error, offset against jitter, filter against no filter) now resample the seeds in pairs. Comparisons between different training conditions are unchanged | Correction to the analysis, made after the NeedleReach results were seen and before any NeedlePick result with errors: each policy should be compared with itself. Point estimates are identical; in NeedleReach the interval ends moved by less than 1 point, except the running mean under offset, whose difference is exactly zero and now has a zero-width interval |
| 27 Dec | NeedlePick training finished: success 80.5%, 70.0%, 74.0%, 41.0% and 71.0% on 200 test episodes (mean 67.3%); scripted controller 99.5%. All five policies are kept | Record of the error-free result before the tests with errors. No seed is dropped or replaced; the spread is reported |
| 27 Dec | NeedlePick outcome against the hypotheses (results/tables/needlepick\_comparisons.csv). N1 not met: 2 mm jitter lowers success by 19.7 points (95% interval 11.5 to 27.0), threshold 20. N2 met at 2 mm (15.7 points, 8.6 to 22.5) and not at 3 mm (8.1 points, 2.6 to 13.7). N3 met in all parts. Decision by the rule fixed before the tests: no NeedlePick policy is trained with noise, so N4 and N5 are not tested | The thresholds were written before the tests and are not moved. The near miss of N1 is reported as a miss, with its interval |
| 27 Dec | One-critic ablation run (5 seeds, 200-episode confirmation test). Success equal to TD3 with two critics at every setting; value estimate 3.06 too low against 3.39 with two critics and +0.04 for DDPG | Exploratory. It corrects the first reading of the value estimates: the second critic is a small part of TD3’s low estimates on this task (note 7) |

## Source paper, code and versions

The environment is inherited unchanged apart from five documented patches; the RL algorithms come from Stable-Baselines3; the experiments and analysis are the student’s own.

| Component | Source | Version | Licence |
| --- | --- | --- | --- |
| Source paper | Xu et al., “SurRoL: An Open-source Reinforcement Learning Centered and dVRK Compatible Platform for Surgical Robot Learning”, IROS 2021 ([arXiv:2108.13035](https://arxiv.org/abs/2108.13035)) | – | – |
| Simulator (tasks NeedleReach, GauzeRetrieve, NeedlePick) | [github.com/med-air/SurRoL](https://github.com/med-air/SurRoL), simulation-only task files (`*_org.py`) | commit `10f7c8f` (11 Aug 2025) | MIT |
| RL algorithms (TD3, DDPG, HER replay) | Stable-Baselines3 | pin exact version in `requirements.txt` | MIT |
| Physics engine | PyBullet (conda-forge build on macOS) | pin | zlib |

**Difference from the original implementation.** The paper’s training code needs Python 3.7 and TensorFlow 1.14, which do not install on Apple Silicon. The same algorithms are therefore run from Stable-Baselines3, with the original HER code’s settings (observation normalisation, gamma 0.98, tau 0.05, three 256-unit layers). This is stated in the Methodology and treated as a source of difference in the reproduction.

**Patches to the inherited code** (applied automatically by a setup script, listed in the README):

1. Cache textures across resets (fixes a \~50 MB-per-episode memory leak).
2. Skip the Linux-only EGL rendering plugin when it is absent (macOS).
3. Stub the unused soft-body (Taichi/MPM) module, which crashes background processes on macOS.
4. Use the simulation-only task files, which do not load the real-robot (dVRK/ROS) software.
5. A Gymnasium wrapper around the old-Gym API, with the 50-step episode limit from the paper.

**The student’s own work:** the coursework task and hypotheses, the observation-noise wrappers, the experimental design, all runs and the analysis, the figures, and the paper.

## Motivation from the literature

SurRoL’s benchmark policies are trained and tested on exact object positions, but a real da Vinci only ever has estimates of them; how much estimation error these policies tolerate is not reported.

- **The original benchmark uses ground-truth state.** SurRoL’s experiments use low-dimensional observations taken directly from the simulator (object positions, tip position, jaw state); vision is supported but was not the focus ([Xu et al., 2021](https://arxiv.org/abs/2108.13035)).
- **Real systems estimate positions from cameras.** The same group’s follow-up adds visual parsing and a perceptual regressor in front of the policy before deploying on the da Vinci Research Kit ([“Surgical embodied intelligence for generalized task autonomy”, Science Robotics, 2025](https://doi.org/10.1126/scirobotics.adt3093)), so the policy receives estimated, not true, positions.
- **Estimates are imperfect.** The da Vinci’s forward kinematics are inaccurate because of potentiometer sensing, hysteresis and cable slack ([GASv2, arXiv 2508.11200](https://arxiv.org/abs/2508.11200)); thin, reflective needles are hard to track visually ([“Learning to Localize, Grasp, and Hand Over”, arXiv 2112.04071](https://arxiv.org/abs/2112.04071)).
- **Pose-based policies are known to be fragile, but this is untested for SurRoL’s state-based policies.** Image-based surgical grasping work reports that pose-estimation-based methods fail under estimation error and evaluates robustness to kinematic error and image noise ([“Grasp Anything for Surgery”, arXiv 2405.17940](https://arxiv.org/abs/2405.17940)). SurRoL itself reports one train/test mismatch study, on grasp physics for NeedlePick, where success dropped from 76.5–81.3% to as low as 34.2% when training and test conditions differed ([Xu et al., 2021](https://arxiv.org/abs/2108.13035), Table III).

**Gap addressed:** a controlled, multi-seed measurement of how state-based SurRoL policies degrade as position-estimation error grows, compared with the task’s scripted controller, and whether training with matched noise recovers the loss.

*To do while reading: open each paper, note its authors, year and venue, and confirm it says what is claimed here before citing it (brief: no unchecked references).*

## Coursework task and hypotheses

**Coursework task.** How does error in the estimated position of the target (the needle in SurRoL’s NeedleReach task) change the success of TD3 + HER policies trained on exact positions, compared with the task’s scripted controller, and does training with position noise recover the loss?

Two kinds of error are tested, because they correspond to different real failures:

- **Jitter:** fresh random error at every control step, like frame-to-frame noise in a camera-based estimate.
- **Offset:** one random error drawn per episode and held fixed, like a calibration or registration error between camera and robot.

Both are zero-mean Gaussian per axis with standard deviation σ, in millimetres of the real scene (SurRoL scales the scene by 5, so 1 mm = 0.005 simulator units); success keeps the paper’s 0.5 cm tolerance, measured on the true positions.

**Hypotheses** (each could be shown false by the experiment):

1. **H1, degradation under jitter.** For policies trained on exact positions, success under jitter falls as σ grows; at σ = 5 mm (the size of the success tolerance) it is at least 20 percentage points below success at σ = 0. Under a fixed offset a drop of this size follows from geometry alone, so offset is tested through H2.
2. **H2, offset is worse than jitter.** At equal σ, a fixed offset lowers success more than jitter, because a closed-loop policy can average out jitter over 50 steps but cannot detect a consistent offset. A controller that reached the estimated target exactly would succeed only when the offset is under 5 mm. That share, computed in advance from the Gaussian, is 100%, 90%, 57%, 20% and 6% at σ = 1, 2, 3, 5 and 8 mm. How far measured success sits from this prediction is itself a result.
3. **H3, training with noise helps against jitter only.** Policies trained with jitter of σ\_train keep at least 10 points more success than clean-trained policies under test jitter ≥ σ\_train, at a cost of at most 5 points at σ = 0. Against a fixed offset they should not help, because the true position cannot be recovered from the observations.

**Exploratory, not a main claim:** whether DDPG is less stable than TD3 across seeds (the earlier collapse happened under different settings), reported as the share of seeds whose learning curve drops after reaching high success.

## Experimental design

The experiment trains 4 conditions × 5 seeds on NeedleReach, then tests every trained policy under 11 noise settings. Most of the comparison therefore costs evaluation time, not training time.

**Variables**

| Role | Variable | Levels |
| --- | --- | --- |
| Independent (test) | Noise type | none, jitter, offset |
| Independent (test) | Noise size σ | 0, 1, 2, 3, 5, 8 mm (0 counted once) |
| Independent (training) | Training condition | clean; jitter σ\_train = 2 mm; jitter σ\_train = 5 mm |
| Independent (method) | Algorithm | TD3 + HER (main); DDPG + HER (the paper’s method) |
| Dependent | Success rate | share of test episodes whose tip is within 5 mm of the true target at the last of 50 steps |
| Dependent | Final error | distance from the true target at the last step, mm |
| Dependent | Steps to success | first step within 5 mm |
| Control | Baseline | TD3 + HER trained clean, tested at σ = 0 |

**Training conditions** (seeds 0–4, 50,000 steps each, identical settings)

| Condition | Algorithm | Training noise | Runs |
| --- | --- | --- | --- |
| td3\_clean (baseline) | TD3 + HER | none | 5 |
| ddpg\_clean (method comparison) | DDPG + HER | none | 5 |
| td3\_jit2 (noise-trained, small) | TD3 + HER | jitter 2 mm | 5 |
| td3\_jit5 (noise-trained, large) | TD3 + HER | jitter 5 mm | 5 |

**Training settings** (the authors’ baselines-HER settings, from their run scripts and the library defaults):

- HER with “future” relabelling, 4 relabelled goals per transition.
- Cycles of 100 environment steps, then 40 gradient steps of batch 256, then one soft target update (polyak 0.95).
- Learning rate 10⁻³; discount 0.98 (1 − 1/50); target values clipped to \[−50, 0\]; action penalty 1.0 × mean squared action.
- Exploration: Gaussian noise 0.2, and a uniformly random action with probability 0.3.
- Observations normalised with running statistics (minimum standard deviation 0.01, clipped at 5), with one shared normaliser for achieved and desired goals.
- Networks: 3 × 256. TD3 adds twin critics, target smoothing (0.2, clipped 0.5) and actor updates every second gradient step.
- Fixed 50-step episodes.

**Where the noise goes.** Only the target position the policy sees (its desired goal) is perturbed; rewards and success always use the true target. NeedleReach’s observation holds the arm’s own state and the target only, so the target is the single input that carries the needle’s position. During noise training, fresh noise is added both when acting and to every sampled training batch, including HER’s relabelled goals, while rewards are computed on the true positions.

**Reference points** (the lecture’s distinction between a baseline and a reference): a uniformly random policy as the floor, and the task’s built-in scripted controller as the “good rule”. The scripted controller is also tested under every noise setting, which shows whether the learned policy is more or less robust than a hand-written controller given the same wrong positions.

**Fairness rules:** every condition gets the same environment steps, the same hyperparameters (no per-condition tuning), the same seeds and the same test episodes; any departure is reported.

## Baseline reproduction

The reproduction covers three of the paper’s findings. For NeedleReach it is a scaled, qualitative reproduction (25 of the 50 epochs in Figure 5): the same learning pattern under the paper’s task definitions and the authors’ training settings, with more seeds.

| Finding in the paper | Our runs | Seeds | Status |
| --- | --- | --- | --- |
| With HER, NeedleReach is learned quickly (Section III; Figure 5) | DDPG + HER and TD3 + HER, td3\_clean and ddpg\_clean conditions of the main experiment | 5 each | Running; pilots reached 100% by epoch 5–6 |
| HER alone does not solve the grasping tasks | GauzeRetrieve, TD3 + HER from scratch: 0% after 2 h | 2 | Done; agrees with the paper |
| Grasping tasks are solvable with demonstrations (HER+DEMO) | NeedlePick, DDPG + HER + 100 scripted demonstrations, authors’ settings (run/herdemo\_needlepick.sh), 100,000 steps: 63%, 80% and 77% at the last check (30 episodes each). The published value to compare with is Table III: 81.3 ± 1.5% for policies trained and tested with realistic grasping (3 policies, 200 test episodes each); the table does not name the algorithm | 2 of 3 | Seed 2 to run |

**What is matched:** task definitions, 50-step episodes, the 0.5 cm success tolerance measured at the last step, the epoch definition (40 episodes), and the authors’ training settings: the baselines-HER defaults plus the options in their run scripts.

**What differs, and is stated in the paper:**

- Implementation: Stable-Baselines3/PyTorch, re-implementing the authors’ baselines/TensorFlow 1.14 training code, which does not install on an Apple-silicon Mac.
- One environment process instead of two (the per-epoch number of episodes is the same).
- TD3 + HER added as the main method; DDPG + HER kept as the paper’s method.
- Seeds: 5 instead of 3 for NeedleReach.
- Hardware: a MacBook Pro CPU.

**Reproduction is judged successful if** DDPG + HER and TD3 + HER reach the paper’s NeedleReach plateau within a similar number of epochs (read off Figure 5), and NeedlePick with demonstrations, tested on 200 episodes per policy, has an interval that overlaps the 81.3 ± 1.5% of Table III, among the paper’s NeedlePick results. Any difference is reported with its most likely explanation (implementation, settings, evaluation protocol), not smoothed over. A first demonstration attempt that did not follow the authors’ settings, and gave 0%, is reported too.

**Read from the paper’s Fig. 5** (27 Dec, by eye from the published figure, so approximate). One epoch is 40 episodes of 50 steps, which is 2,000 environment steps. NeedleReach with HER reaches a success rate of 1.0 at about epoch 13 to 14 and stays there to epoch 50; DDPG and PPO without HER stay at 0. NeedlePick with HER + demonstrations rises to about 0.55 at epoch 50 and is still rising; HER alone stays at 0. GauzeRetrieve with HER + demonstrations reaches about 0.78 at epoch 50; HER alone stays at 0. Table III reports 81.3 ± 1.5% for NeedlePick on 200 test episodes per policy, and the paper does not say how long those policies were trained. Fig. 5 (about 0.55 at 50 epochs) and Table III (81.3%) are therefore both reference points for our NeedlePick runs.

**Scope of the state-based setting** (Sec. III-A-3, checked against the paper by Yasmina on 27 Dec): the low-dimensional state, in the authors’ words, “abstracts away the perception procedure”. Quote this phrase with the section number when motivating errors on observed positions.

## Second task: NeedlePick with errors on the needle position

The second task tests whether the NeedleReach findings carry over to a task that needs a grasp. This section was written on 27 December 2026, after the NeedleReach results had been seen and before any NeedlePick test with position errors was coded or run. The five NeedlePick training runs, which use no errors, were started the same day.

**Question for this task:** when the observed position of the needle is wrong, how far does NeedlePick success fall, is a fixed offset again worse than jitter, and does the filter that worked in NeedleReach still work once the object moves?

**Error model**

| Item | Setting |
| --- | --- |
| Where the error goes | Every observed quantity that comes from the needle position: needle position, needle position relative to the tool tip, grasp-point position, and the achieved goal. One error vector per step, the same on all four, as one perception error on the needle would give |
| What stays exact | Tool-tip position and angles, jaw, needle angles, the lift target. The physics, the reward and the success test always use the true positions |
| Size | Gaussian, independent per axis, standard deviation σ = 0.5, 1, 2, 3 and 5 mm of the real scene (the simulator scales the scene by 5) |
| Kinds | Jitter: a new error at every step. Offset: one error for the whole episode. Same definitions as NeedleReach |
| Test episodes | 200 per setting, start seeds 40,000 to 40,199, the same episodes as the error-free test at the end of training. Error draws use seeds of their own (8,100,000 and 8,200,000 plus the episode number) |

The 8 mm level of NeedleReach is dropped and 0.5 mm is added, because a grasp is expected to fail at smaller errors than a reach with a 5 mm tolerance.

**Controllers**

| Controller | Detail |
| --- | --- |
| Trained policies | DDPG + HER + demonstrations, the authors’ settings, seeds 0 to 4, trained without errors |
| Trained policies + running mean | The NeedleReach filter, unchanged: the mean of all observed needle positions so far in the episode |
| Trained policies + exponential average | Short memory: new estimate = 0.5 × newest observation + 0.5 × previous estimate |
| Scripted controller | The task’s own four-waypoint rule, rebuilt to read the needle from the observation so that it sees the same errors. At σ = 0 it must give the same actions as the original |
| Random actions | At σ = 0 only |

**Hypotheses.** Each can be refuted. Drops are measured against the same policies at σ = 0. A hypothesis counts as supported when the mean meets its threshold and the 95% interval, with seeds and episodes resampled, excludes zero.

1. **N1, a grasp is more sensitive than a reach.** Under jitter of 2 mm, success of the trained policies is at least 20 percentage points below their success at σ = 0. In NeedleReach the same jitter cost about 1 point.
2. **N2, offset is again worse than jitter.** At σ = 2 mm and at σ = 3 mm, success under offset is at least 10 points lower than under jitter.
3. **N3, the NeedleReach filter does not transfer.** The running mean lowers success at σ = 0 by at least 20 points, because the needle moves once it is lifted and the mean lags behind it. The exponential average lowers success at σ = 0 by at most 5 points and gives at least 10 points more than no filter under jitter of 2 mm.

**Expectations without a threshold.** The scripted controller should fail in almost every episode under jitter of any tested size, because it moves on to its next waypoint only when it is within 0.1 mm of the current one. Under offset, success should lie below the NeedleReach bound (the share of offsets shorter than 5 mm) multiplied by success at σ = 0, because the grasp can fail before the lift tolerance matters. The exponential average should change success under offset by only a few points, since an offset cannot be averaged away.

**Follow-up, decided now.** If N1 is supported, five more seeds are trained with 2 mm jitter on the needle position, with every other setting unchanged. Two predictions for them:

1. **N4.** They keep at least 10 points more success than the clean-trained policies under jitter of 2 mm.
2. **N5, from the NeedleReach result.** Their gain is larger for errors on height only than for errors on the table plane only, because the needle starts at the same height in every episode, as the NeedleReach target did.

If N1 is not supported, no NeedlePick policy is trained with noise, and the paper says so.

**Exploratory, stated in advance:** errors on the table plane only and on height only, at 2 and 3 mm, 100 episodes, for the clean-trained policies.

**Statistics:** as for NeedleReach. If success at σ = 0 is well below the paper’s 81.3%, every NeedlePick comparison is still made against our own σ = 0 result, and the gap to the paper is reported with the differences in set-up.

## Evaluation protocol and statistics

Every number is a mean over 5 seeds with a 95% bootstrap confidence interval, computed the way Lab 8 does it, and every run is kept, including failed ones.

**During training:** at epochs 1–10, 15, 20 and 25 (every 2,000 steps, then every 10,000), 20 deterministic test episodes with exact positions, on their own start seeds (20,000–20,019), in a separate simulator. This gives the learning curves (success and mean final distance). These seeds never appear in the final evaluation, and nothing is tuned on either set.

**Final evaluation:** each trained policy is tested deterministically on the same 50 episodes (start positions fixed by test seeds 10,000–10,049) under each of the 11 noise settings; the noise itself is drawn from a fixed random seed per episode, so every policy faces exactly the same errors.

**Statistics:**

- Per condition: mean success across seeds with a 95% bootstrap confidence interval (percentile bootstrap, 10,000 resamples, as in Lab 8), resampling seeds and, from 26 December, test episodes as well; every seed shown as a dot.
- Comparisons (e.g. noise-trained minus clean-trained at σ = 5 mm): the difference in means with its own bootstrap interval; an interval excluding zero counts as evidence, one including zero is reported as “no detectable difference”, never as “no effect”.
- Learning curves: mean over seeds with a labelled 95% band and each seed as a faint line, the full vertical axis from 0 to 100%, the random and scripted baselines drawn, and environment steps on the horizontal axis (the six rules of Lecture 8).
- H2’s analytical prediction (the share of 3D Gaussian offsets smaller than 5 mm, at each σ) is computed in advance and drawn on the same plot as the measured offset results.

**Rules:** no hyperparameter is tuned on the final evaluation; the noise levels, budgets and hypotheses in this document are fixed before the main runs; every run, configuration file and raw result is saved and reported.

## Planned figures and tables

Five figures and three tables, each answering one part of the coursework task; every one is generated by script from the saved raw results and saved as PDF.

| # | Shows | Answers |
| --- | --- | --- |
| Fig. 1 | Learning curves on NeedleReach, TD3 vs DDPG, with the paper’s Figure 5 plateau marked; NeedlePick with demonstrations as a second panel | Reproduction; exploratory DDPG stability |
| Fig. 2 | Success vs σ under jitter and under offset: clean-trained TD3, scripted controller, random policy; offset panel overlays the analytical prediction | H1, H2 |
| Fig. 3 | Success vs σ (jitter): clean-trained vs noise-trained at 2 and 5 mm | H3 |
| Fig. 4 | Final error (mm) distributions at selected σ, per condition | How the failures happen: near misses or wild errors |
| Fig. 5 | Per-seed final success, TD3 vs DDPG (one dot per seed) | Exploratory stability |
| Table 1 | Final success ± 95% CI for every condition and noise setting | Exact values behind Figs. 2–3 |
| Table 2 | Hyperparameters and budgets | Reproducibility |
| Table 3 | Software versions, hardware, compute time per run | Reproducibility (as in Lab 8) |

## Compute plan

The main experiment needs about 5–6 hours of computer time: about 2 hours of real time for training and 1–1.5 hours for evaluation, with 3 runs at once on the MacBook Pro.

| Block | Runs | Budget per run | Time per run (measured) | Real time |
| --- | --- | --- | --- | --- |
| NeedleReach main training | 20 | 50,000 steps | \~16 min (3 in parallel) | \~2 h |
| NeedleReach evaluation | 20 policies + scripted + random | 11 settings × 50 episodes | to be measured | \~1–1.5 h (estimate) |
| NeedlePick with demonstrations | 3 | 100,000 steps | \~35 min (2 in parallel) | \~1 h 10 min |
| Pilots and test runs | – | – | 7 min to 2 h | \~8 h in total, reported as preparation |

- Budgets are identical across conditions and were fixed before the main runs.
- Each run saves its configuration, software versions and compute time (config.json, final.json).
- The software environment is saved as an environment file once the set-up is final, so a macOS update cannot silently change it.

## Risks, alternative explanations and fallbacks

The second-task risk has already happened and its fallback is in use; the main remaining risk is results that sit at a ceiling; each has a fallback that keeps the comparison intact.

**Risks and fallbacks**

| Risk | Sign | Fallback |
| --- | --- | --- |
| Second task does not learn | Happened: GauzeRetrieve 0% after 2 h | Applied: NeedleReach only for the main experiment; NeedlePick with the authors’ demonstration method kept as a reproduction result |
| Ceiling effect: success stays \~100% at every σ | Flat Fig. 2 | Extend σ beyond 8 mm; lean on final error (mm) and steps to success; report robustness as a result |
| Noise ruins every policy, even at 1 mm | Near-0% at the smallest σ | The noise-training comparison (H3) becomes the main result |
| Noise training does not help | H3 not supported | Report it; analyse why with Fig. 4 |
| DDPG collapse does not recur | Most DDPG seeds stable | Report the spread; drop the exploratory claim |
| Set-up breaks after a macOS or package update | Errors on start-up | Saved environment file; SurRoL also runs on Linux, so Colab is a backup |
| Marker cannot reproduce | README test fails | Setup script that downloads SurRoL at commit `10f7c8f` and applies all five patches; someone else follows the README before submission |

**Alternative explanations to test or discuss**

- **Normalisation, not the policy.** Observations are rescaled with statistics gathered from the exact, noise-free observations in every condition, so noise-trained and clean-trained runs use comparable statistics, and noise shifts the rescaled inputs in the same way for both. Check: compare the saved statistics across conditions.
- **Lucky success under jitter.** Success is measured at the last of 50 steps, so a single lucky step does not count. Minimum distance and the first step within 5 mm are also recorded, to show whether a policy reaches the target and then drifts.
- **Test-set size.** 50 episodes give a standard error of about 7 points per policy at 50% success; correction, 26 December: all seeds share the same 50 test episodes, so the choice of episodes carries most of the uncertainty. Intervals therefore resample seeds and episodes, and a larger confirmation test is added (see the change log).
- **Scripted controller vs learned policy.** The scripted controller is tuned by hand for exact positions; a gap between it and the learned policy under noise reflects that design, not only learning. Discussed, not claimed as a general result.

## Mapping to the marking criteria

Each criterion’s top-band requirement (14–20) is met by a specific part of this design; the weakest point is Criterion 1 if only NeedleReach is used.

| Criterion | Top-band requirement | Met by | Remaining risk |
| --- | --- | --- | --- |
| 1. Task and contribution | Falsifiable task, motivated by a documented limitation; contribution new and specific | H1–H3 with numeric thresholds; motivation from SurRoL’s ground-truth observations and the da Vinci’s estimation error; jitter vs offset, the analytical prediction and the scripted-controller comparison are new | Looks modest if only NeedleReach is used |
| 2. Method and literature | Formulation, update, assumptions, limitations; every equation in words; related work by theme | Goal-conditioned MDP, HER relabelling, DDPG and TD3 updates; related work grouped as surgical RL platforms, perception for surgical autonomy, robustness to observation noise | Lectures 6–9 still to read |
| 3. Baseline and design | Reproduction with differences explained; matched budgets; 5+ seeds or intervals; protocol and compute reported | Figure 5 reproduction at 5 seeds; identical budgets and seeds; bootstrap intervals; compute table | No exact published number to match: handled by matching the learning pattern |
| 4. Results and discussion | Uncertainty on every comparison; why results occurred; alternative explanations; literature comparison; specific limitations | Intervals everywhere; analytical prediction vs measurement; four alternative explanations planned; comparison with SurRoL Table III and the grasping-robustness work | Depends on results not being flat (fallbacks above) |
| 5. Writing and reproducibility | 15 elements in order, 6–12 pages; third party can reproduce every result | Support-page template; setup script applying all patches; configs and raw results for every run; figure scripts | README must be tested by someone else before 11 Jan |

## Notes for writing the paper (reminders)

Things decided along the way that must appear in the paper.

**1. Re-implemented training (Methodology + Experimental Design).** The authors’ training library (OpenAI Baselines, old TensorFlow) no longer installs, so training was re-implemented in Stable-Baselines3. Keep inherited and own work separate, as the brief asks. Draft wording: “We use the SurRoL simulator \[ref\] at commit 10f7c8f, with five small compatibility fixes. Because the authors’ training library no longer installs, we re-implemented training in Stable-Baselines3 \[ref\], following the authors’ settings; the remaining differences are listed in Table X.”

**2. Table of differences from the authors** (counts toward Criterion 3, “differences explained”): library (Stable-Baselines3/PyTorch vs Baselines/TensorFlow); 1 simulator process vs 2; TD3 used as main method (DDPG collapsed in the pilot); seeds 5 vs 3; hardware (MacBook Pro CPU); any setting that could not be matched.

**3. Share all code.** Every script goes in the GitHub repository and supplementary folder, with a README and a setup script that downloads SurRoL at commit 10f7c8f and applies the five fixes, so a marker can rerun everything. Record the commit of the submitted version.

**4. Generative-AI acknowledgement.** State that Claude (Anthropic) wrote the training and analysis scripts and ran commands on the laptop through the Claude desktop app; give model version, publisher, URL and what it did. Confirm every reported result comes from your own logged runs. Be able to explain every script in your own words.

**5. GauzeRetrieve and NeedlePick attempts (Results or Discussion, one short paragraph).** Learning from scratch (TD3 + HER, 2 seeds × 2 h) gave 0% on GauzeRetrieve, consistent with the authors’ statement that grasping tasks need demonstrations. A first demonstration attempt that did not follow the authors’ settings also gave 0%. A second attempt following the authors’ run script (NeedlePick, DDPG + HER + demonstrations, 100,000 steps) learned: 63%, 80% and 77% at the last check (seeds 0 to 2, 30 episodes each), to be compared with Table III (81.3 ± 1.5%) among the paper’s NeedlePick results. Report honestly whether it matched the paper.

**6. Probability of improvement.** Lecture 8 (Section 5.8 and Exercise 7) defines it as the share of pairs of runs, one from each method, that the first method wins; 0.5 means no difference. Our script counts a tie as half a win, and the paper must say so. The lecture’s further reading gives Agarwal et al. (2021) for it; open and check that paper before citing it.

**7. Value estimates.** Measured as Lecture 5 (Section 7) describes: the critic’s estimate against the discounted return the policy actually earns, on the 200-episode confirmation test without errors. DDPG’s estimate at the first step matched its return (difference +0.04). TD3’s was 3.39 too low. No overestimation was found for DDPG on this task. **Corrected 27 Dec after the one-critic ablation:** TD3 with one critic is still 3.06 too low, so the second critic explains only about 0.3 of the 3.4. Lecture 8 (Section 4.3) says the smaller of two critics “can make the target too low”, but here that is a small part. The rest must come from TD3’s other two changes, target noise and the delayed actor, which this experiment does not separate. A likely reason, to be stated as a hypothesis and not as a result: with target noise the critic learns the value of a policy whose actions are perturbed at every later step, and near a 5 mm tolerance such a policy earns less. Success was the same with one critic and with two (differences within 2.4 points at every error setting, all intervals including zero). Take the exact numbers from results/tables/value\_estimates\_confirm.csv and comparisons\_confirm.csv.

**8. Training budget.** In the paper’s Fig. 5 the NeedleReach curve is flat at 1.0 from about epoch 13 to 14 (read by eye). Our NeedleReach runs use 25 epochs and reached 100% by about epoch 7 to 8. State this when explaining why the budget is half the paper’s 50 epochs.

**9. Two reference points for NeedlePick.** Fig. 5 shows about 0.55 success after 50 epochs, still rising; Table III reports 81.3 ± 1.5% on 200 episodes per policy, with no training length given. Report our result against both, never against Table III alone.

**10. DDPG against TD3 is not a one-change comparison.** It changes three things at once (two critics, delayed actor, target noise), so call it a comparison of algorithms. The one-change ablation is TD3 with one critic, as Lecture 8 (Exercise 6d) suggests; five seeds are planned (agreed 27 Dec).

**11. What the paper should lead with.** The gain from training with noise in NeedleReach comes almost entirely from height errors, because the target height never changes: the policies learned to trust the observed height less. This goes beyond a plain noise study and should be in the abstract and the discussion.

**12. Figure rules from the brief (Section 7).** Text must stay legible at single-column width; axes carry units; captions are self-contained; the baseline sits in the same plot or table as the contribution; figures are vector files (PDF) made by script from the saved raw results; every figure and table is mentioned in the text. The figures from make\_figures.py are drawn for the full page width (7.2 in). When the paper template is chosen, either set them across both columns or redraw them at single-column width (3.5 in), so that no text shrinks below about 7 pt. Check this for every figure before submission.

**13. Keep extras short.** The brief says a figure the text does not mention should not be in the paper. TD3 with one critic, the performance profile and the value estimates get a table row or a sentence each, or go in the supplementary folder; the main comparison stays the focus.

---

*The sections below were added to this copy on 1 January 2027. They were written on the dates given in their headings; the runs they describe are recorded in `RUN_NOTES.md`.*

## Additions of 28 December (written before the runs)

### Version check on the IROS 2021 release of SurRoL

Found on 28 Dec: the clone used so far (commit `10f7c8f`) is the repository’s default branch `SR-VPPV` (2025). The repository README places the IROS 2021 code on branch `main` (commit `a903fa6`). Measured differences, same start seeds and same actions: the 2021 files run the simulator for 0.25 s after each reset before the needle position is read, so the needle, the NeedleReach target and the NeedlePick grasp point lie 2.27 mm lower (same position in the table plane; target height constant in both versions); the yaw change per step is limited to 30 degrees (default branch: 20); the default branch adds an endoscope arm to the scene; in NeedlePick the default branch attaches the needle to the gripper as soon as both jaws touch it, the 2021 files only after the needle has been lifted. Tool-tip positions under identical actions are identical in NeedleReach.

Check, not a new hypothesis: the same training code is run on the 2021 files (`SURROL_VERSION=2021`, results in `results_2021/`): NeedlePick with demonstrations (5 seeds, 200 test episodes each), NeedleReach `td3_clean` and `ddpg_clean` (5 seeds each) and the planned 50-episode NeedleReach test. What will be reported: both sets of numbers side by side. If a conclusion differs between the versions, the paper says so; no result is replaced.

### Three more ablations of the critic’s value estimate (exploratory)

Background: without position error, the critic’s first estimate minus the return obtained was +0.04 for DDPG, -3.39 for TD3 and -3.06 for TD3 with one critic (200 confirmation episodes, mean of 5 seeds). The second critic therefore explains about 0.3 of TD3’s gap. Three conditions, each one change from its parent, 5 seeds, NeedleReach, trained as before and tested without position error on the same 200 confirmation episodes:

- `td3_notargetnoise`: TD3 without noise on the target action. Prediction V1: the gap moves towards zero by at least 1.5 (difference from `td3_clean` of +1.5 or more, 95% interval excluding 0).
- `td3_delay1`: TD3 with the actor updated on every step. Prediction V2: little change (difference from `td3_clean` within 1.0 in either direction).
- `ddpg_nocap`: DDPG whose critic target is not capped at 0 (lower limit kept). Prediction V3: the estimate becomes more positive than DDPG’s (difference from `ddpg_clean` of +0.5 or more, 95% interval excluding 0).

The thresholds were chosen before the runs and are arbitrary. Intervals: bootstrap over the 5 seeds of each condition, resampled independently (different training runs). Success without error is reported for each condition as a check. All three are reported whatever the outcome; they are side results on the value estimate and do not bear on H1 to H3.

## Outcomes of the additions, recorded 29 December

All numbers below come from runs on the Mac and are in `RUN_NOTES.md` with their per-seed values. Nothing in the sections above was changed.

### Value-estimate predictions V1 to V3

- **V1 supported.** Removing the target-action noise from TD3 removes the low estimate: critic’s value minus return goes from -3.39 to -0.01 (difference +3.38, 95% interval 3.25 to 3.51).
- **V2 supported.** Using one critic or removing the delay changes the estimate little: +0.33 (0.16 to 0.51) and -0.15 (-0.33 to +0.02).
- **V3 not met at its threshold.** Removing the upper limit of 0 on DDPG’s target raises its estimate by +0.35 (0.21 to 0.54); the prediction asked for at least +0.5. The direction is as predicted. Reported as it is; nothing is rerun.

### Version check

- The code first cloned (commit 10f7c8f) is the repository’s default branch of 2025, not the IROS 2021 release (branch `main`, commit a903fa6). Found on 28 December.
- The whole NeedleReach study was repeated on the 2021 release (decided 29 Dec 02:25, before running). H1, H2 and H3 read the same on both versions. No comparison of 10 points or more changes sign or loses its interval; the comparisons that differ are all about 6 points or smaller.
- NeedlePick with our first code: 67% on the default-branch files, 33% on the 2021 files.

### Authors’ original code (run on the Mac, 2021 release, 5 seeds)

- NeedleReach: 100% test success within 3 to 8 epochs in every seed.
- NeedlePick: 63% as published and 70% with the batch size forced to 1024 (mean of the last 5 epochs). The authors’ script asks for a batch of 1024, but public Baselines uses 256.

### Defect in our NeedlePick code, found 29 December

- Our code normalised the lift target with its own statistics. Its height is the same in every episode, so the networks could not tell goal heights apart. NeedleReach never had this. The defect is in all NeedlePick runs of 25 to 28 December, including the tests N1 to N3.
- Correction: `NP_NORM=shared`, results in `needlepick_sharednorm/`. The first runs stay in the repository and are reported as such.
- Written before the corrected runs: (P1) on the 2021 files the corrected code reaches a mean success of at least 50%, at least 15 points above 33.0%; (P2) N1 to N3 are tested again on the corrected policies with unchanged thresholds. When P1 was written, one diagnostic run on Claude’s machine was at 10,000 steps (success 0.17); it later ended at 81.5% (seed 0, not a reported result).
- Outcome of P1 and P2: not yet known (runs not started at 10:40 on 29 December).

## Outcomes of 29 and 30 December

All numbers come from runs on the Mac; per-seed values and the expectations written before each run are in `RUN_NOTES.md`. Differences are in percentage points of success, mean of 5 seeds, with the 95% interval over seeds.

### Corrected NeedlePick (P1, P2)

- **P1 met.** Corrected code on the 2021 release: 66.3% (51.7 to 80.9), against 33.0% with the defect. On the default-branch files the correction changes nothing (66.4% against 67.3%).
- **P2.** N1 not met (jitter of 2 mm costs 15.8 points; threshold 20). N2 met at 2 mm, not at 3 mm. N3 met in two of three parts: the exponential average gains 5.5 points under 2 mm jitter, not the 10 required. With the defective code all three parts of N3 had been met.

### Reproduction

- GauzeRetrieve with demonstrations, corrected: 76.0% (2021 release) and 79.4% (default branch); paper about 78%. Without demonstrations: 0% for GauzeRetrieve and NeedlePick, as in the paper.
- Authors’ policies on our 200 fixed test episodes: NeedlePick 63.6% as published (batch 256 in effect) and 78.4% with batch 1024 forced; paper’s Table III 81.3%. Batch 1024 minus 256: +14.8 (7.1 to 22.4).
- Our corrected code against the authors’ code on the same episodes: +2.7 (-13.1 to 18.4) against batch 256; -12.1 (-27.4 to 3.4) against batch 1024. The second difference is not explained.

### Exploratory additions E1 to E5 (added after the main results were known)

- **E1.** TD3 without target noise behaves like DDPG under jitter on both versions. Under offset it explains about two thirds of the DDPG and TD3 difference on the default branch and under half on the 2021 release. Without the delay or with one critic: within 5 points of TD3. Supported for jitter, partly for offset.
- **E2 met.** DDPG trained with jitter gains 24 to 30 points under a 3 mm offset, with no loss without error.
- **E3 met.** TD3 trained with an offset gains 17 to 21 points under a 3 mm offset, the same as jitter training; success under a 5 mm offset stays below 50%.
- **E4 met.** Training twice as long changes success by less than 5 points at every setting.
- **E5 partly met.** Jitter-trained TD3 with the running mean: 99.6% under 5 mm jitter and about 20 points over filtered clean TD3 under a 3 mm offset. DDPG with the running mean: 90 to 94% under 5 mm jitter, below the 95% expected.
- V1 to V3 read the same on the 2021 release as on the default branch.

### NeedlePick trained with jitter (exploratory; not required by the rule of 27 December)

- Success without error: 19.3% with 2 mm training jitter and 22.4% with 1 mm, against 66.3% without. N4 not met (the jitter-trained policies are 27 points worse under 2 mm jitter). N5 not supported.
- Control of the code path: 0.01 mm of training jitter gives 63.7%, and 0.25 mm gives 63.0%. So the code that adds the jitter does not by itself lower success; the full control is in the last section below.

### Planned comparisons as one family

- The 28 comparisons of H1 to H3 with Bonferroni-adjusted intervals (99.82%): H1 and H2 keep their intervals on both versions; two or three small H3 gains lose theirs. All other comparisons are exploratory and unadjusted.

### Control for NeedlePick trained with jitter, completed 30 December 14:37

- Success without error by level of training jitter: 0 mm 66.3%, 0.01 mm 63.7%, 0.25 mm 63.0%, 0.5 mm 56.1%, 1 mm 22.4%, 2 mm 19.3% (5 seeds each).
- The expectation written before the run (0.01 mm within 15 points of 66.3%) is met. Up to 0.5 mm the intervals of the difference include 0; from 1 mm the loss is 44 to 47 points.
- The jitter code was read again after the run and no fault was found. A fault whose effect grows with the noise is not excluded by the control itself. The cause of the step between 0.5 and 1 mm was not tested.
