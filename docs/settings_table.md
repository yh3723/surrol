# Settings table: paper, authors' code, our re-implementation

Written 29 Dec 2026. Sources: the paper's text (Xu et al., IROS 2021), the authors' repository at the IROS 2021
release (branch `main`, commit a903fa6: `run/*.sh`, `surrol/tasks/`), public OpenAI Baselines (commit ea25b9e:
`baselines/her/experiment/config.py`, `baselines/her/her.py`), and our own scripts (`experiment/experiment.py`,
`experiment/needlepick.py`). "Not stated" means the paper's text does not give the value.
For the paper this becomes one table in the reproduction part (brief section 7: "explain any difference",
"a detail the paper did not document").

## 1. Training settings

| Setting | Paper states | Authors' code as it runs with public packages | Our re-implementation |
|---|---|---|---|
| Method | DDPG with hindsight experience replay (HER); for grasping tasks, HER plus demonstrations with Q-filtered behaviour cloning | Baselines `--alg=her` (DDPG + HER); NeedlePick adds `--bc_loss=1 --q_filter=1` | Stable-Baselines3 TD3 class set to DDPG (one critic, no target-action noise, no delayed actor update) + `HerReplayBuffer`; demonstration loss written by us to follow Baselines |
| Library | Not stated in the paper. README: OpenAI Baselines, TensorFlow 1.14, Python 3.7, with a "modified" Baselines and gym that are not published | Public Baselines ea25b9e, TensorFlow 1.14.0, gym 0.15.6, Python 3.7.12 (Intel build under Rosetta on the Mac) | PyTorch 2.14.1, Stable-Baselines3 2.9.2, Gymnasium 1.4.0, Python 3.10.15 (native arm64) |
| Episode length | 50 steps | 50 | 50 |
| One epoch | 40 episodes | 20 cycles x 2 environments x 50 steps = 2,000 steps | 20 cycles x 100 steps = 2,000 steps |
| Training length | 50 epochs (Fig. 5) | `--num_timesteps=1e5` = 50 epochs | NeedleReach 50,000 steps (25 epochs); NeedlePick 100,000 steps (50 epochs) |
| Environments in parallel | "multiple separate environments" with a shared replay buffer | `--num_env=2` | 1 (two episodes one after the other per cycle) |
| Gradient steps per cycle | Not stated | 40 (Baselines default) | 40 |
| Batch size, NeedleReach-type tasks | Not stated | 256 (Baselines default) | 256 |
| Batch size, NeedlePick | Not stated | Script asks for `--batch_size=1024`; public Baselines ignores it and uses 256 (the log prints `_batch_size: 256`). We ran both: 256 as published, and 1024 forced | 1024, of which 128 from demonstrations |
| Demonstrations | "a small amount", from scripted policies | 100 episodes, 128 demonstration samples per batch, loss weights 0.001 (main) and 0.0078 (cloning) | Same numbers; 100 episodes from our rebuilt scripted controller |
| Learning rate (actor, critic) | Not stated | 0.001, 0.001 | 0.001, 0.001 |
| Discount gamma | Symbol only | 1 - 1/T = 0.98 | 0.98 |
| Target networks | Not stated | Soft update, polyak 0.95 (tau = 0.05), once per cycle | tau = 0.05, once per cycle |
| Networks | Not stated | 3 hidden layers of 256 units | 3 x 256 |
| Exploration, NeedleReach | Not stated | Gaussian noise 0.2 of the action range; random action with probability 0.3 | Same |
| Exploration, NeedlePick | Not stated | 0.1 and 0.1 (`--noise_eps`, `--random_eps`) | Same |
| HER | HER [Andrychowicz et al.] | "future" strategy, k = 4 | "future", k = 4 |
| Target value limits | Not stated | Clipped to [-1/(1-gamma), 0] = [-50, 0] | Same |
| Action penalty in actor loss | Not stated | 1.0 x mean squared action | Same |
| Input normalisation | Not stated | Running mean and standard deviation, clip at 5; one normaliser for the observation and one for all goals (also fed with hindsight goals); lower limit 0.01 on the standard deviation | NeedleReach: same idea (desired goal uses the achieved goal's statistics, limit 0.01). NeedlePick, runs of 25 to 28 Dec: separate statistics for the desired goal, limit 1e-4. This was a defect in our code (see RUN_NOTES, 29 Dec). Corrected version: as NeedleReach |
| Random seeds | 3 | We ran 5 (0 to 4) | 5 (0 to 4) |
| Success measured on | Fig. 5: success per epoch; Table III: 200 episodes per model | 20 test episodes per epoch (10 rollouts x 2 environments), no exploration noise | Curve: 20 (NeedleReach) or 30 (NeedlePick) fixed-seed episodes; final test: 50 (NeedleReach) or 200 (NeedlePick) fixed-seed episodes |
| Computer | Ubuntu 18.04, 3.6 GHz Intel CPU, 32 GB, Nvidia TITAN RTX | MacBook Pro, Apple M5, 16 GB, CPU only (Rosetta) | Same Mac, CPU only |

Needed to run the authors' code with public packages (no SurRoL or Baselines file changed; all in
`feasibility_test/original_code/run_baselines.py`): (1) register the SurRoL environments with gym and add them to
Baselines' list of robotics environments; (2) let `numpy.load` read the demonstration file (`allow_pickle=True`);
(3) skip the Linux-only EGL renderer on macOS. The demonstration script was run without its window and sets no
random seed.

## 2. The two versions of the simulator files

| | IROS 2021 release (branch `main`, a903fa6, 28 Jun 2023) | Default branch `SR-VPPV` (10f7c8f, 11 Aug 2025) |
|---|---|---|
| Used by | Authors' code runs; our version check; repeat of the whole study (running 29 Dec) | All our results up to 28 Dec |
| After reset | Simulation advanced 0.25 s before the needle is read | Not advanced |
| Needle, NeedleReach target, NeedlePick grasp point | 2.27 mm lower (measured) | Reference |
| Lift target height | Constant | Constant (same) |
| Yaw action step | 30 degrees | 20 degrees |
| Endoscope arm in the scene | No | Yes |
| NeedlePick: when the needle is fixed to the jaws | Only after it has been lifted 5 mm (scaled) with both jaws in contact | As soon as both jaws touch it (`haptic=True`) |
| Tool-tip position under the same actions (NeedleReach) | Identical | Identical |
| Scripted controller, no error | 30/30 | 30/30 |

## 3. What the comparison showed (5 seeds each; details and per-seed numbers in RUN_NOTES.md)

- NeedleReach: authors' code reaches 100% test success within 2 to 7 epochs in every seed; our code reaches 100% in
  every seed on both versions of the files.
- NeedlePick, 2021 files: authors' code 63% (batch 256, as published; mean of the last 5 epochs) and 70% (batch
  1024 forced); our code 33% before the normalisation correction. Paper: about 0.55 at epoch 50 in Fig. 5 (read by
  eye) and 81.3 +/- 1.5% in Table III (training length not given).
- NeedlePick, default-branch files: our code 67%.
