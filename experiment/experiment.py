"""Main experiment: how does error in the estimated target position affect SurRoL NeedleReach policies?

Usage (from the RL-coursework/experiment folder, with the rlcw environment active):
    python experiment.py train      # trains every condition x seed that is not finished yet (resumable)
    python experiment.py evaluate   # tests every trained policy + scripted + random under all noise settings
    python experiment.py status     # shows what is finished
    python experiment.py confirm    # added 26 Dec: the same test on 200 new episodes per setting, with extra columns
    python experiment.py axes       # added 26 Dec: errors on the table plane only (_xy) or on height only (_z)
    python experiment.py trace      # added 26 Dec: step-by-step tip positions for a few example episodes
Options: --parallel N (runs at once, default 3).

----------------------------------------------------------------------------------------------------
SETTINGS (fixed before the main runs; see the design doc)
  Task          SurRoL NeedleReach (simulation-only file needle_reach_org.py), 50-step episodes that always
                run to the end; success = tip within 5 mm of the true target at the last step (as in the
                authors' baselines code, which reports is_success at the final step).
  Training      HER ("future", 4 relabelled goals) with the authors' baselines-HER schedule:
                cycles of 100 environment steps, then 40 gradient steps of batch 256, then one soft
                target-network update (tau 0.05, i.e. polyak 0.95); lr 1e-3; gamma 0.98 (= 1 - 1/50);
                target values clipped to [-50, 0]; actor loss adds action_l2 = 1.0 * mean(action^2);
                exploration: Gaussian noise 0.2 and, with probability 0.3, a uniformly random action;
                observations normalised with running mean/std (min std 0.01, clip 5; achieved and desired goals
                share one set of statistics, as in baselines); networks 3 x 256.
  Algorithms    DDPG (1 critic) as in the paper; TD3 (2 critics, target smoothing 0.2/0.5, actor updated
                every 2nd gradient step) as the main method. Everything else identical.
  Budget        50,000 environment steps = 25 of the paper's epochs (1 epoch = 40 episodes x 50 steps).
  Conditions    td3_clean, ddpg_clean, td3_jit2 (trained with 2 mm jitter), td3_jit5 (5 mm jitter).
  Seeds         0, 1, 2, 3, 4 for every condition.
  Noise         Added only to the target position the controller sees (obs['desired_goal']); rewards and
                success always use the true target. Gaussian, independent per axis, standard deviation
                sigma in mm of the real scene (SurRoL scales the scene x5, so 1 mm = 0.005 sim units).
                jitter = new error every step; offset = one error per episode, held fixed.
  Test          Every policy, the scripted controller and a random policy: 50 episodes (start seeds
                10000-10049) at sigma = 0, and at sigma = 1, 2, 3, 5, 8 mm for jitter and for offset.
                The errors are drawn from fixed seeds, so every controller faces exactly the same errors.
                Learning-curve tests during training use different start seeds (20000-20019).
                Extra comparison (added 25 Dec, before any test with position errors): the clean-trained TD3
                policies with a running-mean filter on the observed target (td3_clean_avg).
  Added 26 Dec  After the planned results had been seen, and reported as such: "confirm" repeats the test on
                200 new episodes per setting (start seeds 30000-30199, error draws of their own) and records the
                tip error per axis, the discounted return and the critic's first estimate; "axes" restricts the
                error to the table plane or to height (sigma 3 and 5 mm, 100 episodes); "trace" saves tip paths.
                Training and the planned test are unchanged.
  Added 27 Dec  Ablation condition td3_1critic: TD3 with one critic instead of two, every other setting as
                td3_clean (Lecture 8: a controlled comparison changes one thing). Trained with the same
                command (train) and tested on the confirmation episodes (confirm). Exploratory.
  Added 28 Dec  (a) Version check: with SURROL_VERSION=2021 the same code runs on the IROS 2021 release of SurRoL
                (SurRoL_2021/, branch main) and writes to results_2021/; conditions td3_clean and ddpg_clean.
                (b) Three more ablations of the critic's value estimate, each one change from its parent:
                td3_notargetnoise (TD3 without noise on the target action), td3_delay1 (TD3 with the actor updated
                on every step), ddpg_nocap (DDPG whose critic target is not capped at 0). Trained with "train",
                tested without position error only on the 200 confirmation episodes ("values"). Exploratory;
                predictions written in the design document before the runs.
----------------------------------------------------------------------------------------------------
"""
import os, sys, time, json, csv, argparse, pickle, subprocess, platform, types

HERE = os.path.dirname(os.path.abspath(__file__))
# Added 28 Dec (version check): SURROL_VERSION=2021 runs the same code on the IROS 2021 release of SurRoL (branch
# "main", cloned into SurRoL_2021/) instead of the repository's default branch (SurRoL/, commit 10f7c8f), and writes
# to results_2021/. Nothing in results/ is read or changed in that mode.
V2021 = os.environ.get("SURROL_VERSION", "") == "2021"
SURROL = os.path.join(os.path.dirname(HERE), "SurRoL_2021") if V2021 else os.path.join(os.path.dirname(HERE), "SurRoL", "Benchmark", "state_based")
SURROL_REPO = SURROL if V2021 else os.path.dirname(os.path.dirname(SURROL))
RESULTS = os.path.join(HERE, "results_2021" if V2021 else "results")

# --- fixed experiment settings -------------------------------------------------------------------
MAX_T = 50
MM = 0.005                      # 1 mm of the real scene in simulator units (SCALING = 5)
CONDITIONS = {                  # name: (algorithm, training jitter in mm)
    "td3_clean": ("td3", 0.0),
    "ddpg_clean": ("ddpg", 0.0),
    "td3_jit2": ("td3", 2.0),
    "td3_jit5": ("td3", 5.0),
    "td3_1critic": ("td3_1critic", 0.0),   # added 27 Dec (ablation): TD3 with one critic instead of two, nothing else changed
    # added 28 Dec (ablations of the value estimates, exploratory): each differs from its parent in one setting only
    "td3_notargetnoise": ("td3_notargetnoise", 0.0),   # TD3 without noise on the target action (TD3's third change removed)
    "td3_delay1": ("td3_delay1", 0.0),                 # TD3 with the actor updated on every step (TD3's second change removed)
    "ddpg_nocap": ("ddpg_nocap", 0.0),                 # DDPG whose critic target is not capped at 0 (lower limit kept)
    # added 29 Dec (exploratory, written down in RUN_NOTES.md before running): questions an outside reader would ask
    "ddpg_jit2": ("ddpg", 2.0),                        # training with jitter for DDPG as well (H3 used TD3 only)
    "ddpg_jit5": ("ddpg", 5.0),
    "td3_off2": ("td3", 2.0),                          # training with an OFFSET (one error for the whole episode) of SD 2 mm
    "td3_off5": ("td3", 5.0),                          #   and 5 mm per axis, instead of jitter
    "td3_clean_100k": ("td3", 0.0),                    # td3_clean trained twice as long: 100,000 steps = 50 epochs, as in the paper's Fig. 5
}
TRAIN_OFFSET = ("td3_off2", "td3_off5")                # conditions whose training error is an offset; all others: jitter
BUDGET_OF = {"td3_clean_100k": 100_000}                # training steps where they differ from BUDGET
VALUE_ONLY = ("td3_notargetnoise", "td3_delay1", "ddpg_nocap")   # tested without position error only (command "values")
ADDED_LATER = ("td3_1critic",) + VALUE_ONLY  # not part of the planned 50-episode test
EXPLORATORY = ("ddpg_jit2", "ddpg_jit5", "td3_off2", "td3_off5", "td3_clean_100k")   # added 29 Dec
NOT_STANDARD = VALUE_ONLY + EXPLORATORY          # not in the planned, confirmation, plane/height or trace tests
# Tested with position errors by the command "additions" (confirmation test set, folder eval_additions/):
# name of the result file -> (condition, filter). The first two complete the TD3 ablation (each change removed alone).
ADDITIONS = {c: (c, "none") for c in ("td3_notargetnoise", "td3_delay1") + EXPLORATORY}
ADDITIONS.update({"td3_jit5_avg": ("td3_jit5", "mean"), "ddpg_clean_avg": ("ddpg_clean", "mean")})   # the filter on other policies
if V2021:                       # version check: the two conditions trained without noise, unless ONLY_CONDS names others
    _only = os.environ.get("ONLY_CONDS", "td3_clean,ddpg_clean").split(",")
    CONDITIONS = {k: v for k, v in CONDITIONS.items() if k in _only}
elif os.environ.get("ONLY_CONDS"):
    CONDITIONS = {k: v for k, v in CONDITIONS.items() if k in os.environ["ONLY_CONDS"].split(",")}
else:                           # default-branch files: the conditions of 29 Dec are run on the 2021 release only
    CONDITIONS = {k: v for k, v in CONDITIONS.items() if k not in EXPLORATORY}
SEEDS = [0, 1, 2, 3, 4]
BUDGET = 50_000
EVAL_AT = sorted(set(list(range(2000, 20001, 2000)) + list(range(30000, BUDGET + 1, 10000))))  # epochs 1-10, 15, 20, 25
EVAL_AT_LONG = EVAL_AT + list(range(BUDGET + 10000, 100_001, 10000))                             # and 30, 35, ..., 50
CURVE_EPISODES, CURVE_SEED0 = 20, 20_000
TEST_EPISODES, TEST_SEED0 = 50, 10_000
TEST_SIGMAS = [1.0, 2.0, 3.0, 5.0, 8.0]
NOISE_SEED0 = {"jitter": 7_100_000, "offset": 7_200_000}
HP = dict(lr=1e-3, gamma=0.98, tau=0.05, batch=256, buffer=1_000_000, cycle_steps=100, n_batches=40,
          noise_eps=0.2, random_eps=0.3, action_l2=1.0, net=[256, 256, 256], her_k=4,
          norm_clip=5.0, norm_eps=1e-4, td3_target_noise=0.2, td3_noise_clip=0.5, td3_policy_delay=2)

# --- SurRoL set-up (the five compatibility fixes; the EGL fix is in surrol_env.py itself) ----------
sys.path.insert(0, SURROL)
import numpy as np
import pybullet as p
_load_texture, _textures = p.loadTexture, {}
def _cached_texture(path, *a, **k):          # fix: SurRoL reloads textures on every reset (memory leak)
    if path not in _textures:
        _textures[path] = _load_texture(path, *a, **k)
    return _textures[path]
p.loadTexture = _cached_texture
if V2021:   # the 2021 files load the Linux-only EGL renderer without checking that it exists; skip it where it is missing (macOS)
    import pkgutil
    _get_loader, _load_plugin = pkgutil.get_loader, p.loadPlugin
    class _NoEGL:
        def get_filename(self):
            return ""
    pkgutil.get_loader = lambda name: (_get_loader(name) or _NoEGL()) if name == "eglRenderer" else _get_loader(name)
    p.loadPlugin = lambda path, *a, **k: -1 if path == "" else _load_plugin(path, *a, **k)
_mpm = types.ModuleType("MPM"); _mpm.mpm3d = types.ModuleType("MPM.mpm3d")   # fix: soft-body module not needed;
sys.modules.setdefault("MPM", _mpm); sys.modules.setdefault("MPM.mpm3d", _mpm.mpm3d)  # it crashes in background processes on macOS
import gymnasium as gym
from gymnasium import spaces


class NeedleReachEnv(gym.Env):
    """SurRoL NeedleReach (old gym API) -> Gymnasium API; fixed 50-step episodes."""
    def __init__(self):
        if V2021:
            from surrol.tasks.needle_reach import NeedleReach        # the 2021 release has one file per task
        else:
            from surrol.tasks.needle_reach_org import NeedleReach
        self.env = NeedleReach()
        o = self.env.reset()
        self.observation_space = spaces.Dict({k: spaces.Box(-np.inf, np.inf, np.shape(v), np.float32) for k, v in o.items()})
        a = self.env.action_space
        assert np.all(a.low == -1) and np.all(a.high == 1)
        self.action_space = spaces.Box(-1.0, 1.0, a.shape, dtype=np.float32)
        self.t = 0
    @staticmethod
    def _o(o):
        return {k: np.asarray(v, np.float32) for k, v in o.items()}
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)          # SurRoL places the needle with numpy's global random generator
        self.t = 0
        return self._o(self.env.reset()), {}
    def step(self, a):
        o, r, _, info = self.env.step(np.array(a, dtype=np.float64))
        self.t += 1
        return self._o(o), float(r), False, self.t >= MAX_T, info
    def compute_reward(self, achieved_goal, desired_goal, info):
        return self.env.compute_reward(achieved_goal, desired_goal, info)
    def true_goal(self):
        return np.asarray(self.env.goal, np.float64)


def make_env():
    return NeedleReachEnv()


# Achieved and desired goals are normalised with the SAME statistics (those of the tip positions), as in the
# authors' baselines code (one goal normaliser). Per-key statistics would squash HER's relabelled goals: the true
# targets lie in a ~2 cm patch, so goals elsewhere in the workspace would be many standard deviations away and clipped.
STAT_KEY = {"observation": "observation", "achieved_goal": "achieved_goal", "desired_goal": "achieved_goal"}


def normalize(obs, stats):
    """VecNormalize's formula, clip((x - mean) / sqrt(var + eps), -clip, clip), with shared goal statistics."""
    return {k: np.clip((obs[k] - stats["mean"][STAT_KEY[k]]) / np.sqrt(stats["var"][STAT_KEY[k]] + HP["norm_eps"]),
                       -HP["norm_clip"], HP["norm_clip"]).astype(np.float32) for k in obs}


def live_stats(venv):
    return {"mean": {k: venv.obs_rms[k].mean.copy() for k in venv.obs_rms},
            "var": {k: venv.obs_rms[k].var.copy() for k in venv.obs_rms},
            "count": {k: venv.obs_rms[k].count for k in venv.obs_rms}}


def set_results(path):
    global RESULTS
    RESULTS = os.path.abspath(path)


def load_stats(folder):
    """Normalisation statistics of a run. obs_stats.json (plain text, added 26 Dec) is preferred: the pickle file
    written at training time can only be read by a similar NumPy version."""
    js = os.path.join(folder, "obs_stats.json")
    if os.path.exists(js):
        with open(js) as f:
            d = json.load(f)
        return {"mean": {k: np.array(v) for k, v in d["mean"].items()}, "var": {k: np.array(v) for k, v in d["var"].items()},
                "count": d.get("count", {})}
    with open(os.path.join(folder, "obs_stats.pkl"), "rb") as f:
        return pickle.load(f)


def export_stats(root=None):
    """Write obs_stats.json beside every obs_stats.pkl that has none (same numbers, portable format)."""
    n = 0
    for folder, _, files in os.walk(root or RESULTS):
        if "obs_stats.pkl" in files and "obs_stats.json" not in files:
            with open(os.path.join(folder, "obs_stats.pkl"), "rb") as f:
                st = pickle.load(f)
            with open(os.path.join(folder, "obs_stats.json"), "w") as f:
                json.dump({"mean": {k: np.asarray(v).tolist() for k, v in st["mean"].items()},
                           "var": {k: np.asarray(v).tolist() for k, v in st["var"].items()},
                           "count": {k: float(v) for k, v in st.get("count", {}).items()}}, f, indent=1)
            n += 1
    return n


def run_dir(cond, seed):
    return os.path.join(RESULTS, "train", cond, f"seed{seed}")


def versions():
    v = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__}
    for m in ["torch", "stable_baselines3", "gymnasium", "pybullet"]:
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = "?"
    try:
        v["surrol_commit"] = subprocess.check_output(["git", "-C", SURROL_REPO, "rev-parse", "HEAD"],
                                                     stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        v["surrol_commit"] = "?"
    v["surrol_files"] = "IROS 2021 release (branch main, SurRoL_2021/)" if V2021 else "default branch (SurRoL/Benchmark/state_based, *_org.py task files)"
    return v


# =================================================================================================
# training
# =================================================================================================
def train_one(cond, seed, budget=BUDGET, eval_at=None, curve_episodes=CURVE_EPISODES):
    import torch as th
    import torch.nn.functional as F
    from stable_baselines3 import TD3, HerReplayBuffer
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.utils import polyak_update
    th.set_num_threads(2)
    algo, train_sigma_mm = CONDITIONS[cond]
    train_offset = cond in TRAIN_OFFSET and train_sigma_mm > 0
    if budget == BUDGET and eval_at is None and cond in BUDGET_OF:      # a condition with its own training length
        budget, eval_at = BUDGET_OF[cond], [x for x in EVAL_AT_LONG if x <= BUDGET_OF[cond]]
    eval_at = EVAL_AT if eval_at is None else eval_at
    out = run_dir(cond, seed); os.makedirs(out, exist_ok=True)
    clip_return = 1.0 / (1.0 - HP["gamma"])
    # what each algorithm name means (the three TD3 changes and the cap on the critic's target)
    family_td3 = algo.startswith("td3")
    n_critics = 1 if algo in ("ddpg", "ddpg_nocap", "td3_1critic") else 2
    policy_delay = HP["td3_policy_delay"] if family_td3 and algo != "td3_delay1" else 1
    target_noise = HP["td3_target_noise"] if family_td3 and algo != "td3_notargetnoise" else 0.0
    target_cap = float("inf") if algo == "ddpg_nocap" else 0.0     # returns cannot be positive (rewards are -1 or 0)
    noise_rng = np.random.default_rng(1_000_003 * (seed + 1) + 17)   # training-noise generator, separate from everything else

    class HerAgent(TD3):
        """TD3/DDPG with the baselines-HER update schedule and optional observation noise on the target."""
        _ep_offset = None        # offset training: the error of the current training episode

        def _noisy(self, obs):   # obs: dict of raw numpy arrays (batch first) -> noisy copy
            if train_sigma_mm <= 0 or train_offset:
                return obs
            obs = {k: v.copy() for k, v in obs.items()}
            obs["desired_goal"] = obs["desired_goal"] + noise_rng.normal(0.0, train_sigma_mm * MM, obs["desired_goal"].shape)
            return obs

        def _prep(self, obs_t, add=None):  # raw torch dict from the buffer -> noisy (if training with noise), normalised torch dict
            obs = self._noisy({k: v.cpu().numpy() for k, v in obs_t.items()})
            if add is not None:  # offset training: the same error on the state and on the next state of a transition
                obs = {k: v.copy() for k, v in obs.items()}
                obs["desired_goal"] = obs["desired_goal"] + add
            obs = normalize(obs, live_stats(self._vec_normalize_env))
            return {k: th.as_tensor(v, dtype=th.float32, device=self.device) for k, v in obs.items()}

        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            if self.num_timesteps < learning_starts:
                a = np.array([self.action_space.sample() for _ in range(n_envs)], dtype=np.float32)
                return a, a
            raw = self._noisy(self._last_original_obs)
            if train_offset:     # one error per training episode; episodes are exactly MAX_T steps long (one environment)
                if self._ep_offset is None or self.num_timesteps % MAX_T == 0:
                    self._ep_offset = noise_rng.normal(0.0, train_sigma_mm * MM, raw["desired_goal"].shape)
                raw = {k: v.copy() for k, v in raw.items()}
                raw["desired_goal"] = raw["desired_goal"] + self._ep_offset
            obs = normalize(raw, live_stats(self._vec_normalize_env))
            a, _ = self.predict(obs, deterministic=True)
            a = np.clip(a + action_noise(), -1, 1)
            rand = np.random.rand(n_envs) < HP["random_eps"]
            a[rand] = np.random.uniform(-1, 1, (int(rand.sum()), a.shape[1]))
            a = a.astype(np.float32)
            return a, a

        def train(self, gradient_steps, batch_size=100):
            self.policy.set_training_mode(True)
            for _ in range(gradient_steps):
                self._n_updates += 1
                d = self.replay_buffer.sample(batch_size, env=None)   # raw observations; normalised below
                add = noise_rng.normal(0.0, train_sigma_mm * MM, tuple(d.observations["desired_goal"].shape)) if train_offset else None
                obs, nobs = self._prep(d.observations, add), self._prep(d.next_observations, add)
                with th.no_grad():
                    na = self.actor_target(nobs)
                    if self.target_policy_noise > 0:
                        na = (na + (th.randn_like(na) * self.target_policy_noise).clamp(-self.target_noise_clip, self.target_noise_clip)).clamp(-1, 1)
                    nq, _ = th.min(th.cat(self.critic_target(nobs, na), dim=1), dim=1, keepdim=True)
                    target = (d.rewards + (1 - d.dones) * self.gamma * nq).clamp(-clip_return, target_cap)
                critic_loss = sum(F.mse_loss(q, target) for q in self.critic(obs, d.actions))
                self.critic.optimizer.zero_grad(); critic_loss.backward(); self.critic.optimizer.step()
                if self._n_updates % self.policy_delay == 0:
                    pi = self.actor(obs)
                    actor_loss = -self.critic.q1_forward(obs, pi).mean() + HP["action_l2"] * (pi ** 2).mean()
                    self.actor.optimizer.zero_grad(); actor_loss.backward(); self.actor.optimizer.step()
            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)   # once per cycle, as baselines
            polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)

    venv = VecNormalize(SubprocVecEnv([make_env], start_method="spawn"), norm_obs=True, norm_reward=False,
                        clip_obs=HP["norm_clip"], epsilon=HP["norm_eps"], gamma=HP["gamma"])
    venv.seed(seed)
    eval_env = NeedleReachEnv()
    n = venv.action_space.shape[0]
    model = HerAgent("MultiInputPolicy", venv, replay_buffer_class=HerReplayBuffer,
                     replay_buffer_kwargs=dict(n_sampled_goal=HP["her_k"], goal_selection_strategy="future"),
                     action_noise=NormalActionNoise(np.zeros(n), HP["noise_eps"] * np.ones(n)),
                     learning_rate=HP["lr"], buffer_size=HP["buffer"], batch_size=HP["batch"], gamma=HP["gamma"], tau=HP["tau"],
                     learning_starts=HP["cycle_steps"], train_freq=(HP["cycle_steps"], "step"), gradient_steps=HP["n_batches"],
                     policy_delay=policy_delay,
                     target_policy_noise=target_noise, target_noise_clip=HP["td3_noise_clip"],
                     policy_kwargs=dict(net_arch=HP["net"], n_critics=n_critics), seed=seed, verbose=0)

    def curve_eval():
        state = np.random.get_state()             # evaluation re-seeds numpy; keep training randomness untouched
        s, dist, st = 0.0, 0.0, live_stats(venv)
        for ep in range(curve_episodes):
            obs, _ = eval_env.reset(seed=CURVE_SEED0 + ep)
            for _ in range(MAX_T):
                a, _ = model.predict(normalize(obs, st), deterministic=True)
                obs, r, term, trunc, info = eval_env.step(a)
            s += float(info["is_success"])
            dist += float(np.linalg.norm(obs["achieved_goal"] - eval_env.true_goal())) / MM
        np.random.set_state(state)
        return s / curve_episodes, dist / curve_episodes

    curve_path = os.path.join(out, "learning_curve.csv")
    with open(curve_path, "w") as f:
        csv.writer(f).writerow(["env_steps", "epoch", "minutes", "success_rate", "mean_final_dist_mm"])
    t0 = time.time()

    class Curve(BaseCallback):
        def _on_step(self):
            if self.num_timesteps in eval_at:
                sr, dist = curve_eval(); mins = (time.time() - t0) / 60
                with open(curve_path, "a") as f:
                    csv.writer(f).writerow([self.num_timesteps, self.num_timesteps / 2000, f"{mins:.2f}", sr, round(dist, 3)])
                print(f"[{cond} seed{seed}] {self.num_timesteps} steps (epoch {self.num_timesteps/2000:g}) | {mins:.1f} min | success {sr:.2f} | final distance {dist:.1f} mm", flush=True)
            return True

    config = dict(condition=cond, algorithm=algo, train_jitter_mm=0.0 if train_offset else train_sigma_mm,
                  train_offset_mm=train_sigma_mm if train_offset else 0.0, seed=seed, budget_steps=budget,
                  algorithm_settings=dict(n_critics=n_critics, policy_delay=policy_delay, target_noise=target_noise,
                                          target_cap=None if target_cap == float("inf") else target_cap, target_floor=-clip_return),
                  eval_at=eval_at, curve_episodes=curve_episodes, hyperparameters=HP, versions=versions(),
                  started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    model.learn(budget, callback=Curve())
    minutes = (time.time() - t0) / 60

    model.policy.save(os.path.join(out, "policy.zip"))
    stats = live_stats(venv)
    with open(os.path.join(out, "obs_stats.pkl"), "wb") as f:
        pickle.dump(stats, f)
    export_stats(out)                                        # same numbers as plain text (added 26 Dec)
    final_curve, final_dist = curve_eval()
    with open(os.path.join(out, "final.json"), "w") as f:   # written last: marks the run as finished
        json.dump(dict(condition=cond, seed=seed, steps=int(model.num_timesteps), train_minutes=round(minutes, 2),
                       final_curve_success=final_curve, final_curve_dist_mm=round(final_dist, 4), finished=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
    print(f"[{cond} seed{seed}] finished: {model.num_timesteps} steps in {minutes:.1f} min, success {final_curve:.2f}", flush=True)
    venv.close()


# =================================================================================================
# evaluation
# =================================================================================================
AXES = {"": (1, 1, 1), "_xy": (1, 1, 0), "_z": (0, 0, 1)}   # which coordinates of the target carry the error


def noise_for(noise_type, sigma_mm, ep, noise_set=0):
    """Error added to the target position at each of the 50 steps of test episode ep (same for every controller).
    noise_type: none | jitter | offset, optionally with _xy (table plane only) or _z (height only).
    noise_set shifts the random seeds, so the confirmation test (added 26 Dec) uses error draws of its own."""
    if noise_type == "none" or sigma_mm == 0:
        return np.zeros((MAX_T, 3))
    base, _, axis = noise_type.partition("_")
    z = np.random.default_rng(NOISE_SEED0[base] + noise_set + ep)
    if base == "jitter":
        e = z.standard_normal((MAX_T, 3))
    else:
        e = np.repeat(z.standard_normal((1, 3)), MAX_T, axis=0)
    e = e * np.array(AXES["_" + axis if axis else ""], dtype=float)
    return sigma_mm * MM * e       # the same unit errors are scaled by sigma, so levels differ only in size


def test_settings():
    return [("none", 0.0)] + [(t, s) for t in ("jitter", "offset") for s in TEST_SIGMAS]


# Test sets. "planned" is the test fixed before the main runs (50 episodes). "confirm" and "axes" were added on
# 26 Dec, after the planned results had been seen: new start positions, new error draws, extra columns.
TEST_SETS = {
    "planned": dict(seed0=TEST_SEED0, noise_set=0, episodes=TEST_EPISODES, extra=False),
    "confirm": dict(seed0=30_000, noise_set=500_000, episodes=200, extra=True),
    "axes": dict(seed0=30_000, noise_set=500_000, episodes=100, extra=True),
}
AXES_SETTINGS = [(t + a, s) for t in ("jitter", "offset") for a in ("_xy", "_z") for s in (3.0, 5.0)]
BASE_COLS = ["noise_type", "sigma_mm", "episode", "success", "final_dist_mm", "min_dist_mm", "first_step_within_5mm"]
EXTRA_COLS = ["err_x_mm", "err_y_mm", "err_z_mm", "obs_err_x_mm", "obs_err_y_mm", "obs_err_z_mm", "disc_return", "q_start"]


def eval_one(controller, out_csv, n_episodes=TEST_EPISODES, settings=None, filt="none", test_set="planned", trace_dir=None):
    """controller: 'scripted', 'random', or a training run folder.
    filt='mean': the controller sees the running mean of the target positions observed so far in the episode
    (a simple engineering fix for jitter on a still target; added 25 Dec, before any test with position errors).
    Extra columns (test sets added 26 Dec): final tip error per axis (tip - true target), mean observed target error
    per axis, discounted return of the episode (gamma 0.98, rewards on true positions), and for learned controllers
    the critic's estimate Q1(s0, mu(s0)) at the first step."""
    ts = TEST_SETS[test_set]
    extra = ts["extra"]
    settings = test_settings() if settings is None else settings
    env = NeedleReachEnv()
    q_of = None
    if controller == "random":
        settings = [("none", 0.0)]                # a random policy ignores observations
        rng = np.random.default_rng(424242)
        act = lambda o: rng.uniform(-1, 1, 5).astype(np.float32)
    elif controller == "scripted":
        act = lambda o: np.clip(env.env.get_oracle_action(o), -1, 1).astype(np.float32)
    else:
        import torch as th
        from stable_baselines3.td3.policies import MultiInputPolicy
        policy = MultiInputPolicy.load(os.path.join(controller, "policy.zip"), device="cpu")
        policy.set_training_mode(False)
        stats = load_stats(controller)
        act = lambda o: policy.predict(normalize(o, stats), deterministic=True)[0]

        def q_of(o):                              # critic 1's score of the actor's own action in this state
            with th.no_grad():
                ot, _ = policy.obs_to_tensor(normalize(o, stats))
                return float(policy.critic(ot, policy.actor(ot))[0].item())
    rows, traces = [], []
    for noise_type, sigma in settings:
        for ep in range(n_episodes):
            noise = noise_for(noise_type, sigma, ep, ts["noise_set"])
            obs, _ = env.reset(seed=ts["seed0"] + ep)
            goal = env.true_goal()
            first, dmin, goal_sum, ret, q0 = None, np.inf, np.zeros(3), 0.0, ""
            for t in range(MAX_T):
                observed_goal = obs["desired_goal"] + noise[t]
                goal_sum += observed_goal
                seen = dict(obs)
                seen["desired_goal"] = (goal_sum / (t + 1) if filt == "mean" else observed_goal).astype(np.float32)
                if t == 0 and extra and q_of is not None:
                    q0 = round(q_of(seen), 4)
                obs, r, term, trunc, info = env.step(act(seen))
                ret += HP["gamma"] ** t * r
                d = float(np.linalg.norm(obs["achieved_goal"] - goal)) / MM
                dmin = min(dmin, d)
                if first is None and d < 5.0:
                    first = t + 1
                if trace_dir is not None:
                    traces.append([noise_type, sigma, ep, t + 1] + list(np.round(obs["achieved_goal"] / MM, 3))
                                  + list(np.round(goal / MM, 3)) + list(np.round(seen["desired_goal"] / MM, 3)))
            row = [noise_type, sigma, ep, int(info["is_success"]), round(d, 3), round(dmin, 3), first if first else ""]
            if extra:
                err = (obs["achieved_goal"] - goal) / MM
                row += list(np.round(err, 3)) + list(np.round(noise.mean(0) / MM, 3)) + [round(ret, 4), q0]
            rows.append(row)
    tmp = out_csv + ".tmp"
    with open(tmp, "w") as f:
        w = csv.writer(f); w.writerow(BASE_COLS + (EXTRA_COLS if extra else []))
        w.writerows(rows)
    os.replace(tmp, out_csv)                       # appears only when complete
    if trace_dir is not None:
        os.makedirs(trace_dir, exist_ok=True)
        with open(os.path.join(trace_dir, os.path.basename(out_csv)), "w") as f:
            w = csv.writer(f)
            w.writerow(["noise_type", "sigma_mm", "episode", "step", "tip_x_mm", "tip_y_mm", "tip_z_mm",
                        "goal_x_mm", "goal_y_mm", "goal_z_mm", "seen_x_mm", "seen_y_mm", "seen_z_mm"])
            w.writerows(traces)
    print(f"evaluated {os.path.basename(out_csv)}: {len(rows)} episodes", flush=True)


# =================================================================================================
# orchestration
# =================================================================================================
def run_jobs(jobs, parallel, logdir):
    os.makedirs(logdir, exist_ok=True)
    running, done, t0 = [], 0, time.time()
    total = len(jobs)
    while jobs or running:
        while jobs and len(running) < parallel:
            name, args = jobs.pop(0)
            log = open(os.path.join(logdir, name + ".log"), "w")
            running.append((name, subprocess.Popen([sys.executable, os.path.abspath(__file__)] + args + ["--results", RESULTS], stdout=log, stderr=subprocess.STDOUT), log))
            print(f"started {name}", flush=True)
        time.sleep(5)
        for item in running[:]:
            name, proc, log = item
            if proc.poll() is not None:
                log.close(); running.remove(item); done += 1
                status = "ok" if proc.returncode == 0 else f"FAILED (exit {proc.returncode}) - see {os.path.join(logdir, name + '.log')}"
                print(f"[{done}/{total}] {name}: {status}  ({(time.time()-t0)/60:.0f} min elapsed)", flush=True)


def pending_training():
    return [(c, s) for c in CONDITIONS for s in SEEDS if not os.path.exists(os.path.join(run_dir(c, s), "final.json"))]


def eval_targets():
    """(name, controller, filter). td3_clean_avg = the clean-trained TD3 policies with running-mean filtering."""
    t = [("scripted", "scripted", "none"), ("random", "random", "none")]
    t += [(f"{c}_seed{s}", run_dir(c, s), "none") for c in CONDITIONS if c not in NOT_STANDARD for s in SEEDS]
    t += [(f"td3_clean_avg_seed{s}", run_dir("td3_clean", s), "mean") for s in SEEDS]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["train", "evaluate", "confirm", "axes", "trace", "values", "additions", "status", "train-one", "eval-one"])
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--cond"); ap.add_argument("--seed", type=int)
    ap.add_argument("--controller"); ap.add_argument("--out")
    ap.add_argument("--filter", default="none", choices=["none", "mean"])
    ap.add_argument("--budget", type=int, default=BUDGET)            # for testing only
    ap.add_argument("--episodes", type=int, default=None)            # default: the size of the test set
    ap.add_argument("--test_set", default="planned", choices=list(TEST_SETS))
    ap.add_argument("--settings", default="all", choices=["all", "axes", "trace", "none"])
    ap.add_argument("--trace_dir", default=None)
    ap.add_argument("--results", default=RESULTS)                    # for testing only: write somewhere else
    a = ap.parse_args()
    set_results(a.results)

    if a.command == "train-one":
        train_one(a.cond, a.seed, budget=a.budget, eval_at=None if a.budget == BUDGET else [x for x in EVAL_AT if x <= a.budget] or [a.budget])
    elif a.command == "eval-one":
        kinds = {"all": None, "axes": AXES_SETTINGS, "trace": [("none", 0.0), ("jitter", 5.0), ("offset", 5.0)], "none": [("none", 0.0)]}
        eval_one(a.controller, a.out, n_episodes=a.episodes or TEST_SETS[a.test_set]["episodes"], settings=kinds[a.settings],
                 filt=a.filter, test_set=a.test_set, trace_dir=a.trace_dir)
    elif a.command == "train":
        todo = pending_training()
        print(f"{len(todo)} training runs to do, {a.parallel} at a time", flush=True)
        run_jobs([(f"{c}_seed{s}", ["train-one", "--cond", c, "--seed", str(s)]) for c, s in todo], a.parallel,
                 os.path.join(RESULTS, "logs", "train"))
        left = pending_training()
        print("all training runs finished" if not left else f"{len(left)} runs not finished: {left}", flush=True)
    elif a.command == "evaluate":
        missing = [m for m in pending_training() if m[0] not in NOT_STANDARD]
        if missing:
            sys.exit(f"train first: {len(missing)} runs not finished, e.g. {missing[:3]}")
        os.makedirs(os.path.join(RESULTS, "eval"), exist_ok=True)
        jobs = []
        for name, ctrl, filt in eval_targets():
            out = os.path.join(RESULTS, "eval", name + ".csv")
            if not os.path.exists(out) and not name.startswith(ADDED_LATER):
                jobs.append((name, ["eval-one", "--controller", ctrl, "--out", out, "--filter", filt]))
        print(f"{len(jobs)} evaluations to do, {a.parallel} at a time", flush=True)
        run_jobs(jobs, a.parallel, os.path.join(RESULTS, "logs", "eval"))
        print("evaluation finished", flush=True)
    elif a.command in ("confirm", "axes", "trace"):
        # Added 26 Dec, after the planned results had been seen (see the design document's change log).
        missing = [m for m in pending_training() if m[0] not in NOT_STANDARD]
        if missing:
            sys.exit(f"train first: {len(missing)} runs not finished, e.g. {missing[:3]}")
        export_stats()
        folder = {"confirm": "eval_confirm", "axes": "eval_axes", "trace": "traces"}[a.command]
        os.makedirs(os.path.join(RESULTS, folder), exist_ok=True)
        targets = eval_targets()
        if a.command == "axes":       # the conditions that the height explanation is about
            targets = [t for t in targets if t[0] == "scripted" or t[0].startswith(("td3_clean_seed", "td3_jit2_seed", "td3_jit5_seed"))]
        if a.command == "trace":      # a few example episodes, one policy per kind of controller
            targets = [t for t in targets if t[0] in ("scripted", "td3_clean_seed0", "td3_clean_avg_seed0", "td3_jit5_seed0")]
        jobs = []
        for name, ctrl, filt in targets:
            out = os.path.join(RESULTS, folder, name + ".csv")
            if os.path.exists(out):
                continue
            args_ = ["eval-one", "--controller", ctrl, "--out", out, "--filter", filt]
            if a.command == "confirm":
                args_ += ["--test_set", "confirm"]
            elif a.command == "axes":
                args_ += ["--test_set", "axes", "--settings", "axes"]
            else:
                args_ += ["--test_set", "confirm", "--settings", "trace", "--episodes", "3",
                          "--trace_dir", os.path.join(RESULTS, folder, "steps")]
            jobs.append((name, args_))
        print(f"{a.command}: {len(jobs)} evaluations to do, {a.parallel} at a time", flush=True)
        run_jobs(jobs, a.parallel, os.path.join(RESULTS, "logs", folder))
        print(f"{a.command} finished", flush=True)
    elif a.command == "values":
        # Added 28 Dec (exploratory): the value-estimate ablations, tested without position error only, on the 200
        # confirmation episodes. The files have the columns of eval_confirm (disc_return, q_start).
        conds = [c for c in VALUE_ONLY if c in CONDITIONS]
        missing = [m for m in pending_training() if m[0] in conds]
        if missing:
            sys.exit(f"train first: {len(missing)} runs not finished, e.g. {missing[:3]}")
        export_stats()
        os.makedirs(os.path.join(RESULTS, "eval_values"), exist_ok=True)
        jobs = []
        for c in conds:
            for sd in SEEDS:
                out = os.path.join(RESULTS, "eval_values", f"{c}_seed{sd}.csv")
                if not os.path.exists(out):
                    jobs.append((f"{c}_seed{sd}", ["eval-one", "--controller", run_dir(c, sd), "--out", out, "--filter", "none",
                                                   "--test_set", "confirm", "--settings", "none"]))
        print(f"values: {len(jobs)} evaluations to do, {a.parallel} at a time", flush=True)
        run_jobs(jobs, a.parallel, os.path.join(RESULTS, "logs", "eval_values"))
        print("values finished", flush=True)
    elif a.command == "additions":
        # Added 29 Dec (exploratory, written down in RUN_NOTES.md before running). The confirmation test (200 episodes
        # per setting, same start seeds and error draws as eval_confirm) for the policies in ADDITIONS:
        # the two TD3 ablations that had only been tested without error, the conditions added on 29 Dec, and the
        # running-mean filter on two more kinds of policy. Entries whose 5 training runs are not all finished are left out.
        untrained = {c for c, _ in pending_training()}
        todo = {n: v for n, v in ADDITIONS.items() if v[0] in CONDITIONS and v[0] not in untrained}
        print("additions: testing", ", ".join(todo) or "nothing", "| left out (not trained here):",
              ", ".join(n for n in ADDITIONS if n not in todo) or "none", flush=True)
        export_stats()
        os.makedirs(os.path.join(RESULTS, "eval_additions"), exist_ok=True)
        jobs = []
        for name, (c, filt) in todo.items():
            for sd in SEEDS:
                out = os.path.join(RESULTS, "eval_additions", f"{name}_seed{sd}.csv")
                if not os.path.exists(out):
                    jobs.append((f"{name}_seed{sd}", ["eval-one", "--controller", run_dir(c, sd), "--out", out, "--filter", filt,
                                                      "--test_set", "confirm"]))
        print(f"additions: {len(jobs)} evaluations to do, {a.parallel} at a time", flush=True)
        run_jobs(jobs, a.parallel, os.path.join(RESULTS, "logs", "eval_additions"))
        print("additions finished", flush=True)
    elif a.command == "status":
        for c in CONDITIONS:
            line = []
            for s in SEEDS:
                fj = os.path.join(run_dir(c, s), "final.json")
                if os.path.exists(fj):
                    line.append(f"seed{s}: done ({json.load(open(fj))['final_curve_success']:.2f})")
                elif os.path.exists(os.path.join(run_dir(c, s), "config.json")):
                    line.append(f"seed{s}: started")
                else:
                    line.append(f"seed{s}: -")
            print(f"{c:11s} " + " | ".join(line))
        planned = [n for n, _, _ in eval_targets() if not n.startswith(ADDED_LATER)]
        ev = [n for n in planned if os.path.exists(os.path.join(RESULTS, "eval", n + ".csv"))]
        print(f"evaluations done: {len(ev)}/{len(planned)}")
        for folder, n in (("eval_confirm", len(eval_targets())), ("eval_axes", 16), ("traces", 4), ("eval_values", 5 * len([c for c in VALUE_ONLY if c in CONDITIONS])),
                          ("eval_additions", 5 * len([n for n, v in ADDITIONS.items() if v[0] in CONDITIONS]))):
            d = os.path.join(RESULTS, folder)
            k = len([f for f in os.listdir(d) if f.endswith(".csv")]) if os.path.isdir(d) else 0
            print(f"{folder}: {k}/{n}")


if __name__ == "__main__":
    main()
