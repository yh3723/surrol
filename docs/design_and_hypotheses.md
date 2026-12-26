Exported on 26 December 2026 from the working design document (revision 46): the design sections only, without the planning notes on marking and writing. The "Change log" lists every change made after 23 December, with dates; revision 36 of this file is in the first commit.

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

*To do while reading the paper: write down the epochs at which each Figure 5 curve reaches its plateau, and the plateau values.*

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

