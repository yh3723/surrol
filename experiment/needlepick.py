"""
needlepick.py - second task of the coursework: SurRoL NeedlePick trained with HER + demonstrations.

Part 1 (27 Dec, morning): reproduce the paper's NeedlePick result with saved policies, so that it can be compared
with Xu et al. (IROS 2021) on 200 test episodes per policy: Fig. 5 (about 0.55 success after 50 epochs, read by
eye) and Table III (81.3 +/- 1.5%, training length not given).
Part 2 (27 Dec, afternoon): tests with errors on the observed needle position. Their design and hypotheses
N1-N5 were written in docs/design_and_hypotheses.md and pushed to the repository (commit a8aaee3) BEFORE this
test code was written or run.

Commands
    python needlepick.py train --parallel 3     train seeds 0-4, then test each policy on 200 episodes
    python needlepick.py status                 what has finished
    python needlepick.py test-one --seed 0      reload a saved policy and repeat its 200-episode test (check)
    python needlepick.py evaluate --parallel 3  tests with errors: every controller, 11 settings, 200 episodes
    python needlepick.py axes --parallel 3      exploratory: errors on the table plane only / on height only

Tests with errors (part 2)
    Error       Gaussian, independent per axis, standard deviation sigma in mm of the real scene (1 mm = 0.005
                simulator units). It is added to every observed quantity that comes from the needle position:
                needle position (observation 7-9), needle minus tool tip (10-12), grasp-point position (13-15)
                and achieved_goal. One error vector per step, the same on all four. Tip state, needle angles
                and the lift target stay exact; physics, reward and success use the true positions.
                jitter = a new error at every step; offset = one error for the whole episode.
    Settings    no error, and sigma = 0.5, 1, 2, 3, 5 mm for jitter and for offset; 200 episodes each, start
                seeds 40000-40199 (the same episodes as the error-free test at the end of training).
    Controllers trained policies (seeds 0-4) with no filter, with a running mean of the observed needle
                positions ("mean", the NeedleReach filter) and with an exponential average ("ema", new estimate
                = 0.5 x newest + 0.5 x previous); the scripted controller rebuilt to read the needle from the
                observation; random actions (no error only).

Method: the authors' own settings (SurRoL repo, Benchmark/state_based/run/herdemo_needlepick.sh):
    OpenAI-baselines HER (DDPG) with --num_env=2 --num_timesteps=1e5 --bc_loss=1 --q_filter=1 --num_demo=100
    --demo_batch_size=128 --prm_loss_weight=0.001 --aux_loss_weight=0.0078 --n_cycles=20 --batch_size=1024
    --random_eps=0.1 --noise_eps=0.1, plus the baselines-HER defaults (3x256 networks, lr 1e-3, polyak 0.95,
    gamma 0.98, action_l2 1.0, returns clipped to [-1/(1-gamma), 0], 40 gradient steps per cycle, target networks
    updated once per cycle, observations normalised and clipped at 5, 50-step episodes, success read at the last step).
Re-implemented in Stable-Baselines3 (PyTorch), because Baselines/TensorFlow 1.14 does not install on this machine:
    * demonstrations: 100 successful episodes of the task's scripted controller, in their own HER buffer;
      every update uses 1024 samples = 896 from the agent's buffer + 128 from the demonstration buffer;
    * actor loss = 0.001 * ( -mean Q(s, mu(s)) + mean mu(s)^2 )
                 + 0.0078 * SUM over demonstration samples of 1[Q(s, a_demo) > Q(s, mu(s))] * ||mu(s) - a_demo||^2
      (behaviour cloning with a Q-filter, Nair et al. 2018);
    * exploration: Gaussian noise 0.1 and, with probability 0.1, a uniformly random action;
    * one cycle = 100 environment steps, then 40 gradient steps, then one soft target update (tau 0.05).
Differences that remain: one environment process instead of two; PyTorch instead of TensorFlow.
Same training code as feasibility_test/train_surrol_herdemo.py (25 Dec), with three changes: the policy and the
normalisation numbers are saved; check episodes no longer disturb the training random numbers; a 200-episode
test is run at the end.

Random seeds: demonstrations use start seeds 50000+ (the same demonstrations for every training seed, as the
authors use one demonstration file); learning-curve checks 20000-20029; final test 40000-40199.
"""
import os, sys, time, json, csv, argparse, subprocess, platform, types

HERE = os.path.dirname(os.path.abspath(__file__))
# Added 28 Dec (version check): SURROL_VERSION=2021 runs the same code on the IROS 2021 release of SurRoL (branch
# "main", cloned into SurRoL_2021/) and writes to results_2021/needlepick/. Nothing in results/ is read or changed.
V2021 = os.environ.get("SURROL_VERSION", "") == "2021"
SURROL = os.path.join(os.path.dirname(HERE), "SurRoL_2021") if V2021 else os.path.join(os.path.dirname(HERE), "SurRoL", "Benchmark", "state_based")
SURROL_REPO = SURROL if V2021 else os.path.dirname(os.path.dirname(SURROL))
# Added 29 Dec (correction): NP_NORM=shared normalises the desired goal with the statistics of the achieved goal
# (and a variance floor of 1e-4), as experiment.py does for NeedleReach and as the authors' Baselines code does with
# its single goal normaliser. Without it (the version of 25 to 28 Dec) the desired goal has its own statistics; the
# lift target's height is the same in every episode, so its standard deviation is about 0.03 mm and every hindsight
# goal more than about 0.16 mm from that height is clipped to the same value. Results of the corrected version go to
# needlepick_sharednorm/. Nothing in needlepick/ is read or changed in that mode.
SHARED = os.environ.get("NP_NORM", "") == "shared"
# Added 29 Dec (reproduction table with the corrected normalisation): NP_TASK=gauzeretrieve trains on GauzeRetrieve
# instead of NeedlePick, and NP_DEMOS=0 trains without demonstrations (plain HER with the Baselines defaults:
# batch 256, exploration 0.2 / 0.3, actor loss not scaled). Only the commands train, train-one, test-one and status
# work in these modes; the tests with position errors exist for NeedlePick with demonstrations only.
# Results: <task>[_sharednorm]/train/ddpg_herdemo or ddpg_her. The default (NeedlePick with demonstrations) is unchanged.
TASK = os.environ.get("NP_TASK", "needlepick")
DEMOS = os.environ.get("NP_DEMOS", "1") != "0"
if TASK not in ("needlepick", "gauzeretrieve"):
    sys.exit("NP_TASK must be needlepick or gauzeretrieve")
# Added 30 Dec (exploratory; the rule of 27 Dec did not call for it, see RUN_NOTES.md): NP_TRAIN_JIT=2 trains with
# jitter of that standard deviation (mm per axis) on the needle position, applied as in the tests (with_error): a new
# error for every observation the actor acts on and for every state and next state of a training batch.
# Checks during training and the final test stay without error. Results go to <task>_sharednorm_jit2/.
TRAIN_JIT = float(os.environ.get("NP_TRAIN_JIT", "0"))
if TRAIN_JIT > 0 and not (SHARED and TASK == "needlepick" and DEMOS):
    sys.exit("NP_TRAIN_JIT needs NP_NORM=shared and the default task (NeedlePick with demonstrations)")
RESULTS = os.path.join(HERE, "results_2021" if V2021 else "results",
                       TASK + ("_sharednorm" if SHARED else "") + (f"_jit{TRAIN_JIT:g}" if TRAIN_JIT > 0 else ""))

MAX_T = 50
MM = 0.005                       # 1 mm of the real scene in simulator units (SCALING = 5)
CONDITION = "ddpg_herdemo" if DEMOS else "ddpg_her"
SEEDS = [0, 1, 2, 3, 4]
BUDGET = 100_000                 # authors: --num_timesteps=1e5 (50 epochs of 2000 steps)
EVAL_EVERY, CURVE_EPISODES, CURVE_SEED0 = 5000, 30, 20_000
TEST_EPISODES, TEST_SEED0 = 200, 40_000      # the paper's Table III uses 200 episodes per model
DEMO_SEED0 = 50_000
TEST_SIGMAS = [0.5, 1.0, 2.0, 3.0, 5.0]
NOISE_SEED0 = {"jitter": 8_100_000, "offset": 8_200_000}       # error draws: seeds of their own, per episode
AXES = {"": (1, 1, 1), "_xy": (1, 1, 0), "_z": (0, 0, 1)}        # which coordinates of the needle position carry the error
AXES_SETTINGS = [(t + a, s) for t in ("jitter", "offset") for a in ("_xy", "_z") for s in (2.0, 3.0)]
AXES_EPISODES = 100
EMA_WEIGHT = 0.5
I_TIP, I_YAW, I_OBJ, I_REL, I_WP, I_WPROT = slice(0, 3), 5, slice(7, 10), slice(10, 13), slice(13, 16), slice(16, 19)
HP = dict(lr=1e-3, gamma=0.98, tau=0.05, batch=1024, demo_batch=128, n_demos=100, prm_w=0.001, aux_w=0.0078,
          buffer=1_000_000, cycle_steps=100, n_batches=40, noise_eps=0.1, random_eps=0.1, action_l2=1.0,
          net=[256, 256, 256], her_k=4, norm_clip=5.0, norm_eps=1e-8)

# --- SurRoL set-up (same compatibility fixes as experiment.py) ---------------------------------------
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


class NeedlePickEnv(gym.Env):
    """SurRoL NeedlePick (old gym API) -> Gymnasium API; fixed 50-step episodes.
    observation (19 numbers): tip position 3, tip angles 3, jaw 1, needle position 3, needle minus tip 3,
    grasp-point position 3, grasp-point angles 3.  achieved_goal = grasp point of the needle; desired_goal = lift target."""
    def __init__(self):
        if TASK == "gauzeretrieve":                                  # added 29 Dec, for the reproduction table only
            if V2021:
                from surrol.tasks.gauze_retrieve import GauzeRetrieve as NeedlePick
            else:
                from surrol.tasks.gauze_retrieve_org import GauzeRetrieve as NeedlePick
        elif V2021:
            from surrol.tasks.needle_pick import NeedlePick          # the 2021 release has one file per task
        else:
            from surrol.tasks.needle_pick_org import NeedlePick
        self.env = NeedlePick()
        o = self.env.reset()
        self.observation_space = spaces.Dict({k: spaces.Box(-np.inf, np.inf, np.shape(v), np.float32) for k, v in o.items()})
        a = self.env.action_space
        self.action_space = spaces.Box(a.low, a.high, dtype=np.float32)
        self.t = 0
    @staticmethod
    def _o(o):
        return {k: np.asarray(v, np.float32) for k, v in o.items()}
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)          # SurRoL places the needle and the target with numpy's global random generator
        self.t = 0
        return self._o(self.env.reset()), {}
    def step(self, a):
        o, r, _, info = self.env.step(np.asarray(a))
        self.t += 1
        return self._o(o), float(r), False, self.t >= MAX_T, info     # never stops early, as in baselines HER
    def compute_reward(self, achieved_goal, desired_goal, info):
        return self.env.compute_reward(achieved_goal, desired_goal, info)


def make_env():
    return NeedlePickEnv()


# which statistics normalise which part of the observation, and the variance floor
if not DEMOS:      # plain HER: the Baselines defaults, as in feasibility_test/run_reproduction.sh (there prm_w stayed 0.001)
    HP.update(n_demos=0, batch=256, noise_eps=0.2, random_eps=0.3, prm_w=1.0)

STAT_KEY = {"observation": "observation", "achieved_goal": "achieved_goal", "desired_goal": "achieved_goal" if SHARED else "desired_goal"}
NORM_EPS = 1e-4 if SHARED else HP["norm_eps"]


def normalize(obs, stats):
    """VecNormalize's formula: clip((x - mean) / sqrt(var + eps), -clip, clip). Default: separately for each part.
    With NP_NORM=shared the desired goal uses the statistics of the achieved goal."""
    return {k: np.clip((obs[k] - stats["mean"][STAT_KEY[k]]) / np.sqrt(stats["var"][STAT_KEY[k]] + NORM_EPS),
                       -HP["norm_clip"], HP["norm_clip"]).astype(np.float32) for k in obs}


def live_stats(venv):
    return {"mean": {k: venv.obs_rms[k].mean.copy() for k in venv.obs_rms},
            "var": {k: venv.obs_rms[k].var.copy() for k in venv.obs_rms},
            "count": {k: float(venv.obs_rms[k].count) for k in venv.obs_rms}}


def save_stats(stats, folder):
    with open(os.path.join(folder, "obs_stats.json"), "w") as f:
        json.dump({a: {k: np.asarray(v).tolist() for k, v in stats[a].items()} for a in ("mean", "var", "count")}, f, indent=1)


def load_stats(folder):
    with open(os.path.join(folder, "obs_stats.json")) as f:
        d = json.load(f)
    return {"mean": {k: np.array(v) for k, v in d["mean"].items()}, "var": {k: np.array(v) for k, v in d["var"].items()}}


def run_dir(seed):
    return os.path.join(RESULTS, "train", CONDITION, f"seed{seed}")


def versions():
    v = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__}
    for m in ["torch", "stable_baselines3", "gymnasium"]:
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = "?"
    try:
        v["pybullet_api"] = p.getAPIVersion()
        from importlib.metadata import version
        v["pybullet"] = version("pybullet")
    except Exception:
        pass
    try:
        v["surrol_commit"] = subprocess.check_output(["git", "-C", SURROL_REPO, "rev-parse", "HEAD"],
                                                     stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        v["surrol_commit"] = "?"
    v["surrol_files"] = "IROS 2021 release (branch main, SurRoL_2021/)" if V2021 else "default branch (SurRoL/Benchmark/state_based, *_org.py task files)"
    return v


def collect_demos(env, n):
    """n successful 50-step episodes of the scripted controller (start seeds 50000, 50001, ...)."""
    episodes, tries = [], 0
    while len(episodes) < n and tries < 3 * n:
        obs, _ = env.reset(seed=DEMO_SEED0 + tries); tries += 1
        ep = []
        for _ in range(MAX_T):
            a = np.clip(env.env.get_oracle_action(obs), -1, 1).astype(np.float32)
            nxt, r, term, trunc, info = env.step(a)
            ep.append((obs, a, r, nxt, trunc))
            obs = nxt
        if info["is_success"]:
            episodes.append(ep)
    return episodes, tries


def run_test(env, act, out_csv, n_episodes=TEST_EPISODES):
    """Test on fixed start seeds without any error; one line per episode. act: raw observation -> action."""
    state = np.random.get_state()
    rows = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=TEST_SEED0 + ep)
        z0, dmin = float(obs["achieved_goal"][2]), np.inf
        for _ in range(MAX_T):
            obs, r, term, trunc, info = env.step(act(obs))
            d = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])) / MM
            dmin = min(dmin, d)
        rows.append([ep, int(info["is_success"]), round(d, 3), round(dmin, 3), round((float(obs["achieved_goal"][2]) - z0) / MM, 3)])
    np.random.set_state(state)
    with open(out_csv, "w") as f:
        w = csv.writer(f); w.writerow(["episode", "success", "final_dist_mm", "min_dist_mm", "needle_lift_mm"]); w.writerows(rows)
    return float(np.mean([r[1] for r in rows]))


def policy_kwargs():
    return dict(net_arch=HP["net"], n_critics=1)          # DDPG: one critic


# =================================================================================================
def train_one(seed, budget=BUDGET, n_demos=None, eval_every=EVAL_EVERY, curve_episodes=CURVE_EPISODES, test_episodes=TEST_EPISODES):
    import torch as th
    import torch.nn.functional as F
    from stable_baselines3 import TD3, HerReplayBuffer
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.utils import polyak_update
    th.set_num_threads(2)
    n_demos = HP["n_demos"] if n_demos is None else n_demos
    gamma = HP["gamma"]; clip_return = 1.0 / (1.0 - gamma)
    out = run_dir(seed); os.makedirs(out, exist_ok=True)

    noise_rng = np.random.default_rng(700_000 + seed)     # training jitter only; not used when TRAIN_JIT is 0

    def jitter(obs):             # dict of raw numpy arrays (batch first) -> copy with jitter on the needle position
        if TRAIN_JIT <= 0:
            return obs
        o = {k: np.array(v, copy=True) for k, v in obs.items()}
        e = noise_rng.normal(0.0, TRAIN_JIT * MM, (o["observation"].shape[0], 3)).astype(o["observation"].dtype)
        o["observation"][:, I_OBJ] += e; o["observation"][:, I_REL] += e; o["observation"][:, I_WP] += e
        o["achieved_goal"] = o["achieved_goal"] + e
        return o

    class HerDemo(TD3):          # SB3's TD3 class with one critic, no target noise and no delay is DDPG
        demo_buffer = None

        def _prep(self, obs_t):  # raw torch dict from a buffer -> normalised torch dict (shared goal statistics)
            obs = normalize(jitter({k: v.cpu().numpy() for k, v in obs_t.items()}), live_stats(self._vec_normalize_env))
            return {k: th.as_tensor(v, dtype=th.float32, device=self.device) for k, v in obs.items()}

        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            if SHARED and self.num_timesteps >= learning_starts:
                # the actor must see observations normalised as in training, so SB3's own (per-part) normalisation is bypassed
                a, _ = self.predict(normalize(jitter(self._last_original_obs), live_stats(self._vec_normalize_env)), deterministic=True)
                a = np.clip(a + action_noise(), -1, 1)
                m = np.random.rand(n_envs) < HP["random_eps"]
                r = np.random.uniform(-1, 1, a.shape)
                a = np.where(m[:, None], r, a).astype(np.float32)
                return a, a
            a, ba = super()._sample_action(learning_starts, action_noise, n_envs)
            if self.num_timesteps >= learning_starts and HP["random_eps"] > 0:
                m = np.random.rand(n_envs) < HP["random_eps"]
                r = np.random.uniform(-1, 1, a.shape).astype(a.dtype)
                a = np.where(m[:, None], r, a); ba = np.where(m[:, None], r, ba)
            return a, ba

        def train(self, gradient_steps, batch_size=100):
            self.policy.set_training_mode(True)
            nd = HP["demo_batch"] if self.demo_buffer is not None else 0
            for _ in range(gradient_steps):
                self._n_updates += 1
                norm_env = None if SHARED else self._vec_normalize_env      # shared: raw samples, normalised below
                d = self.replay_buffer.sample(batch_size - nd, env=norm_env)
                if nd:
                    e = self.demo_buffer.sample(nd, env=norm_env)
                    obs = {k: th.cat([d.observations[k], e.observations[k]]) for k in d.observations}
                    nobs = {k: th.cat([d.next_observations[k], e.next_observations[k]]) for k in d.observations}
                    act = th.cat([d.actions, e.actions]); rew = th.cat([d.rewards, e.rewards])
                else:
                    obs, nobs, act, rew = d.observations, d.next_observations, d.actions, d.rewards
                if SHARED:
                    obs, nobs = self._prep(obs), self._prep(nobs)
                with th.no_grad():
                    na = self.actor_target(nobs)
                    nq, _ = th.min(th.cat(self.critic_target(nobs, na), dim=1), dim=1, keepdim=True)
                    target = (rew + gamma * nq).clamp(-clip_return, 0.0)     # fixed-length episodes: no terminal states
                critic_loss = sum(F.mse_loss(q, target) for q in self.critic(obs, act))
                self.critic.optimizer.zero_grad(); critic_loss.backward(); self.critic.optimizer.step()

                pi = self.actor(obs)
                q_pi = self.critic.q1_forward(obs, pi)
                actor_loss = HP["prm_w"] * (-q_pi.mean() + HP["action_l2"] * (pi ** 2).mean())
                if nd:
                    pi_d, a_d = pi[-nd:], act[-nd:]
                    with th.no_grad():
                        keep = (self.critic.q1_forward({k: v[-nd:] for k, v in obs.items()}, a_d) > q_pi[-nd:]).float()
                    actor_loss = actor_loss + HP["aux_w"] * (keep * (pi_d - a_d) ** 2).sum()
                self.actor.optimizer.zero_grad(); actor_loss.backward(); self.actor.optimizer.step()
            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)   # once per cycle, as baselines
            polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)

    venv = VecNormalize(SubprocVecEnv([make_env], start_method="spawn"), norm_obs=True, norm_reward=False,
                        clip_obs=HP["norm_clip"], epsilon=HP["norm_eps"], gamma=gamma)
    venv.seed(seed)
    eval_env = NeedlePickEnv()
    np.random.seed(seed)

    t0 = time.time()
    episodes, tries = collect_demos(eval_env, n_demos) if n_demos > 0 else ([], 0)
    print(f"[seed{seed}] demonstrations: {len(episodes)} successful of {tries} scripted episodes ({(time.time()-t0)/60:.1f} min)", flush=True)
    if n_demos > 0 and not episodes:
        sys.exit("the scripted controller produced no successful episode")

    n = venv.action_space.shape[0]
    model = HerDemo("MultiInputPolicy", venv, replay_buffer_class=HerReplayBuffer,
                    replay_buffer_kwargs=dict(n_sampled_goal=HP["her_k"], goal_selection_strategy="future"),
                    action_noise=NormalActionNoise(np.zeros(n), HP["noise_eps"] * np.ones(n)),
                    learning_rate=HP["lr"], buffer_size=HP["buffer"], batch_size=HP["batch"], gamma=gamma, tau=HP["tau"],
                    learning_starts=HP["cycle_steps"], train_freq=(HP["cycle_steps"], "step"), gradient_steps=HP["n_batches"],
                    policy_delay=1, target_policy_noise=0.0, policy_kwargs=policy_kwargs(), seed=seed, verbose=0)

    if episodes:
        for k in episodes[0][0][0].keys():       # the demonstrations also feed the normalisation statistics
            venv.obs_rms[k].update(np.stack([t[0][k] for e in episodes for t in e]))
        n_tr = sum(len(e) for e in episodes)
        model.demo_buffer = HerReplayBuffer(n_tr + 10 * MAX_T, venv.observation_space, venv.action_space, env=venv,
                                            device=model.device, n_envs=1, n_sampled_goal=HP["her_k"], goal_selection_strategy="future")
        for e in episodes:
            for (o, a, r, o2, trunc) in e:
                model.demo_buffer.add({k: v[None] for k, v in o.items()}, {k: v[None] for k, v in o2.items()},
                                      a[None], np.array([r], np.float32), np.array([trunc]), [{"TimeLimit.truncated": bool(trunc)}])

    def curve_eval():
        state = np.random.get_state()             # check episodes re-seed numpy; keep the training randomness untouched
        s, st = 0.0, live_stats(venv)
        for ep in range(curve_episodes):
            obs, _ = eval_env.reset(seed=CURVE_SEED0 + ep)
            for _ in range(MAX_T):
                a, _ = model.predict(normalize(obs, st), deterministic=True)
                obs, r, term, trunc, info = eval_env.step(a)
            s += float(info["is_success"])        # success at the last step, as baselines reports it
        np.random.set_state(state)
        return s / curve_episodes

    state = np.random.get_state()                 # check: our normalisation formula must equal VecNormalize's own
    o0, _ = eval_env.reset(seed=CURVE_SEED0)
    np.random.set_state(state)
    if not SHARED:
        mine, theirs = normalize(o0, live_stats(venv)), venv.normalize_obs(o0)
        assert all(np.allclose(mine[k], theirs[k], atol=1e-6) for k in mine), "normalisation mismatch"

    curve_path = os.path.join(out, "learning_curve.csv")
    with open(curve_path, "w") as f:
        csv.writer(f).writerow(["env_steps", "epoch", "minutes", "success_rate"])
    config = dict(task={"needlepick": "NeedlePick", "gauzeretrieve": "GauzeRetrieve"}[TASK], condition=CONDITION,
                  algorithm="DDPG + HER + demonstrations (Q-filtered behaviour cloning)" if DEMOS else "DDPG + HER (no demonstrations)",
                  seed=seed, budget_steps=budget, eval_every=eval_every, curve_episodes=curve_episodes, test_episodes=test_episodes,
                  demos_collected=len(episodes), scripted_episodes_tried=tries, hyperparameters=HP, versions=versions(),
                  train_jitter_mm=TRAIN_JIT,
                  goal_normalisation=("shared: desired goal uses the achieved goal's statistics, variance floor 1e-4" if SHARED
                                      else "separate statistics for each part, variance floor 1e-8"),
                  started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    t0 = time.time()

    class Curve(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % eval_every == 0:
                sr = curve_eval(); mins = (time.time() - t0) / 60
                with open(curve_path, "a") as f:
                    csv.writer(f).writerow([self.num_timesteps, self.num_timesteps / 2000, f"{mins:.2f}", sr])
                print(f"[seed{seed}] {self.num_timesteps} steps (epoch {self.num_timesteps/2000:g}) | {mins:.1f} min | success {sr:.2f}", flush=True)
            return True

    model.learn(budget, callback=Curve())
    minutes = (time.time() - t0) / 60

    model.policy.save(os.path.join(out, "policy.zip"))
    th.save(model.policy.state_dict(), os.path.join(out, "policy_weights.pt"))      # plain weights: load on any NumPy version
    stats = live_stats(venv); save_stats(stats, out)
    final = run_test(eval_env, lambda o: model.predict(normalize(o, stats), deterministic=True)[0],
                     os.path.join(out, "final_test.csv"), test_episodes)
    with open(os.path.join(out, "final.json"), "w") as f:   # written last: marks the run as finished
        json.dump(dict(condition=CONDITION, seed=seed, steps=int(model.num_timesteps), train_minutes=round(minutes, 2),
                       final_test_success=final, final_test_episodes=test_episodes, finished=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
    print(f"[seed{seed}] finished: {model.num_timesteps} steps in {minutes:.1f} min; final test success {final:.3f} on {test_episodes} episodes", flush=True)
    venv.close()


def load_policy(folder):
    """Rebuild the policy network and load the saved weights (no pickled objects involved)."""
    import torch as th
    from stable_baselines3.td3.policies import MultiInputPolicy
    env = NeedlePickEnv()
    policy = MultiInputPolicy(env.observation_space, env.action_space, lr_schedule=lambda _: HP["lr"], **policy_kwargs())
    policy.load_state_dict(th.load(os.path.join(folder, "policy_weights.pt"), map_location="cpu"))
    policy.set_training_mode(False)
    return env, policy


def test_one(seed, n_episodes=TEST_EPISODES):
    folder = run_dir(seed)
    env, policy = load_policy(folder); stats = load_stats(folder)
    out = os.path.join(folder, "final_test_reloaded.csv")
    sr = run_test(env, lambda o: policy.predict(normalize(o, stats), deterministic=True)[0], out, n_episodes)
    same = open(out).read() == open(os.path.join(folder, "final_test.csv")).read()
    print(f"[seed{seed}] reloaded policy: success {sr:.3f} on {n_episodes} episodes; identical to the test at the end of training: {same}")


# =================================================================================================
# part 2: tests with errors on the observed needle position
# =================================================================================================
def noise_for(noise_type, sigma_mm, ep):
    """Error (simulator units) on the needle position at each of the 50 observations of test episode ep.
    noise_type: none | jitter | offset, optionally with _xy (table plane only) or _z (height only)."""
    if noise_type == "none" or sigma_mm == 0:
        return np.zeros((MAX_T, 3))
    base, _, axis = noise_type.partition("_")
    z = np.random.default_rng(NOISE_SEED0[base] + ep)
    e = z.standard_normal((MAX_T, 3)) if base == "jitter" else np.repeat(z.standard_normal((1, 3)), MAX_T, axis=0)
    e = e * np.array(AXES["_" + axis if axis else ""], dtype=float)
    return sigma_mm * MM * e            # the same unit errors are scaled by sigma, so levels differ only in size


def with_error(obs, e):
    """Copy of the observation with the error e added to everything that comes from the needle position."""
    o = {k: v.copy() for k, v in obs.items()}
    e = e.astype(np.float32)
    o["observation"][I_OBJ] += e; o["observation"][I_REL] += e; o["observation"][I_WP] += e
    o["achieved_goal"] = o["achieved_goal"] + e
    return o


class NeedleFilter:
    """Filters the observed needle positions (needle point and grasp point) and rebuilds the observation from them.
    none: no change.  mean: mean of all observations so far in the episode.  ema: exponential average."""
    def __init__(self, kind):
        self.kind = kind; self.reset()
    def reset(self):
        self.n, self.obj, self.wp = 0, None, None
    def __call__(self, obs):
        if self.kind == "none":
            return obs
        obj, wp = obs["observation"][I_OBJ].astype(np.float64), obs["observation"][I_WP].astype(np.float64)
        self.n += 1
        if self.n == 1:
            self.obj, self.wp = obj, wp
        elif self.kind == "mean":
            self.obj += (obj - self.obj) / self.n; self.wp += (wp - self.wp) / self.n
        else:
            self.obj = EMA_WEIGHT * obj + (1 - EMA_WEIGHT) * self.obj; self.wp = EMA_WEIGHT * wp + (1 - EMA_WEIGHT) * self.wp
        o = {k: v.copy() for k, v in obs.items()}
        o["observation"][I_OBJ] = self.obj; o["observation"][I_REL] = self.obj - obs["observation"][I_TIP]
        o["observation"][I_WP] = self.wp; o["achieved_goal"] = self.wp.astype(np.float32)
        return o


class ScriptedFromObs:
    """The task's scripted controller (NeedlePick.get_oracle_action: approach, descend, grasp, lift), rebuilt so that
    it reads the grasp point from the observation at every step and therefore sees the same errors as the policies.
    The original reads the true needle pose once, at reset. Same waypoints, gains and switching thresholds."""
    S = 5.0                                   # SurRoL scene scaling
    def reset(self, obs):
        self.stage = 0
        yaw_needle, yaw_tip = float(obs["observation"][I_WPROT][2]), float(obs["observation"][I_YAW])
        wrap = lambda t: (t + np.pi) % (2 * np.pi) - np.pi
        self.yaw = yaw_needle if abs(wrap(yaw_needle - yaw_tip)) < abs(wrap(yaw_needle + np.pi - yaw_tip)) else wrap(yaw_needle + np.pi)
    def __call__(self, obs):
        o = obs["observation"].astype(np.float64)
        wp, goal = o[I_WP], obs["desired_goal"].astype(np.float64)
        dz = (-0.0007 + 0.0102) * self.S
        waypoints = [np.array([wp[0], wp[1], wp[2] + dz + 0.005 * self.S, self.yaw, 0.5]),     # above the needle, jaw open
                     np.array([wp[0], wp[1], wp[2] + dz, self.yaw, 0.5]),                      # down to the needle
                     np.array([wp[0], wp[1], wp[2] + dz, self.yaw, -0.5]),                     # close the jaw
                     np.array([goal[0], goal[1], goal[2] + 0.0102 * self.S, self.yaw, -0.5])]  # lift to the target
        action = np.zeros(5); action[4] = -0.5
        if self.stage < 4:
            w = waypoints[self.stage]
            delta_pos = (w[:3] - o[I_TIP]) / 0.01 / self.S
            delta_yaw = float(np.clip(w[3] - o[I_YAW], -0.4, 0.4))
            if np.abs(delta_pos).max() > 1:
                delta_pos /= np.abs(delta_pos).max()
            delta_pos *= 0.4
            action = np.array([delta_pos[0], delta_pos[1], delta_pos[2], delta_yaw, w[4]])
            if np.linalg.norm(delta_pos) * 0.01 / 0.4 < 1e-4 and abs(delta_yaw) < 1e-2:
                self.stage += 1
        return np.clip(action, -1, 1).astype(np.float32)


EVAL_COLS = ["noise_type", "sigma_mm", "episode", "success", "final_dist_mm", "min_dist_mm", "max_lift_mm", "final_lift_mm"]


def test_settings():
    return [("none", 0.0)] + [(t, s) for t in ("jitter", "offset") for s in TEST_SIGMAS]


def eval_one(controller, out_csv, filt="none", settings=None, n_episodes=TEST_EPISODES):
    """controller: 'seed<k>' (trained policy), 'scripted' or 'random'. One line per episode and setting."""
    settings = test_settings() if settings is None else settings
    scripted = None
    if controller.startswith("seed"):
        folder = run_dir(int(controller[4:]))
        env, policy = load_policy(folder); stats = load_stats(folder)
        act = lambda o: policy.predict(normalize(o, stats), deterministic=True)[0]
    else:
        env = NeedlePickEnv()
        if controller == "scripted":
            scripted = ScriptedFromObs(); act = scripted
        else:
            settings = [("none", 0.0)]; act = None
    flt = NeedleFilter(filt)
    rows = []
    for noise_type, sigma in settings:
        for ep in range(n_episodes):
            errs = noise_for(noise_type, sigma, ep)
            rng = np.random.default_rng(9_000_000 + ep)            # only used by the random controller
            obs, _ = env.reset(seed=TEST_SEED0 + ep)
            z0 = float(obs["achieved_goal"][2]); flt.reset()
            dmin, lift_max = np.inf, 0.0
            for t in range(MAX_T):
                seen = flt(with_error(obs, errs[t]))
                if t == 0 and scripted is not None:
                    scripted.reset(seen)
                a = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32) if act is None else act(seen)
                obs, r, term, trunc, info = env.step(a)
                d = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])) / MM      # true positions
                lift = (float(obs["achieved_goal"][2]) - z0) / MM
                dmin, lift_max = min(dmin, d), max(lift_max, lift)
            rows.append([noise_type, sigma, ep, int(info["is_success"]), round(d, 3), round(dmin, 3), round(lift_max, 3), round(lift, 3)])
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w") as f:
        w = csv.writer(f); w.writerow(EVAL_COLS); w.writerows(rows)
    print(f"evaluated {os.path.basename(out_csv)}: {len(rows)} episodes", flush=True)


def eval_targets():
    """(file name, controller, filter) for the test with errors."""
    t = [(f"policy_seed{s}", f"seed{s}", "none") for s in SEEDS]
    t += [(f"policy_{f}_seed{s}", f"seed{s}", f) for f in ("mean", "ema") for s in SEEDS]
    return t + [("scripted", "scripted", "none"), ("random", "random", "none")]


def scripted_test(n_episodes=TEST_EPISODES):
    """The task's scripted controller on the same test episodes (the fixed-rule baseline)."""
    out = os.path.join(RESULTS, "scripted_test.csv")
    if not os.path.exists(out):
        os.makedirs(RESULTS, exist_ok=True)
        env = NeedlePickEnv()
        sr = run_test(env, lambda o: np.clip(env.env.get_oracle_action(o), -1, 1).astype(np.float32), out, n_episodes)
        print(f"scripted controller: success {100*sr:.1f}% on {n_episodes} test episodes", flush=True)


def run_jobs(jobs, parallel, logdir):
    os.makedirs(logdir, exist_ok=True)
    running, done, t0, total = [], 0, time.time(), len(jobs)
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


def main():
    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["train", "status", "train-one", "test-one", "evaluate", "axes", "eval-one"])
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--budget", type=int, default=BUDGET)                  # the options below are for quick code tests only
    ap.add_argument("--n_demos", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=EVAL_EVERY)
    ap.add_argument("--curve_episodes", type=int, default=CURVE_EPISODES)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--controller", default="scripted")                    # eval-one: seed<k> | scripted | random
    ap.add_argument("--filter", choices=["none", "mean", "ema"], default="none")
    ap.add_argument("--settings", choices=["all", "axes"], default="all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    RESULTS = a.results
    episodes = a.episodes or TEST_EPISODES

    if a.command in ("eval-one", "evaluate", "axes") and (TASK != "needlepick" or not DEMOS):
        sys.exit("the tests with position errors exist for NeedlePick with demonstrations only")
    if a.command == "train-one":
        train_one(a.seed, a.budget, a.n_demos, a.eval_every, a.curve_episodes, episodes)
    elif a.command == "test-one":
        test_one(a.seed, episodes)
    elif a.command == "eval-one":
        axes = a.settings == "axes"
        eval_one(a.controller, a.out, a.filter, AXES_SETTINGS if axes else None, a.episodes or (AXES_EPISODES if axes else TEST_EPISODES))
    elif a.command in ("evaluate", "axes"):
        missing = [s for s in SEEDS if not os.path.exists(os.path.join(run_dir(s), "final.json"))]
        if missing:
            sys.exit(f"training has not finished for seeds {missing}")
        axes = a.command == "axes"
        folder = os.path.join(RESULTS, "eval_axes" if axes else "eval")
        targets = [t for t in eval_targets() if t[2] == "none" and t[1] != "random"] if axes else eval_targets()
        jobs = []
        for name, controller, filt in targets:
            out = os.path.join(folder, name + ".csv")
            if not os.path.exists(out):
                jobs.append((name, ["eval-one", "--controller", controller, "--filter", filt, "--out", out,
                                    "--settings", "axes" if axes else "all"] + (["--episodes", str(a.episodes)] if a.episodes else [])))
        print(f"{len(jobs)} evaluations to do, {a.parallel} at a time", flush=True)
        run_jobs(jobs, a.parallel, os.path.join(RESULTS, "logs", "eval_axes" if axes else "eval"))
        main_status()
    elif a.command == "train":
        jobs = [(f"{CONDITION}_seed{s}", ["train-one", "--seed", str(s)]) for s in SEEDS
                if not os.path.exists(os.path.join(run_dir(s), "final.json"))]
        print(f"{len(jobs)} training runs to do, {a.parallel} at a time", flush=True)
        run_jobs(jobs, a.parallel, os.path.join(RESULTS, "logs"))
        scripted_test(episodes)
        main_status()
    else:
        main_status()


def main_status():
    vals = []
    for s in SEEDS:
        fj, cv = os.path.join(run_dir(s), "final.json"), os.path.join(run_dir(s), "learning_curve.csv")
        if os.path.exists(fj):
            j = json.load(open(fj)); vals.append(j["final_test_success"])
            print(f"seed{s}: done, {j['train_minutes']:.0f} min, success {100*j['final_test_success']:.1f}% on {j['final_test_episodes']} test episodes")
        elif os.path.exists(cv):
            lines = open(cv).read().strip().splitlines()
            print(f"seed{s}: running, last check: {lines[-1] if len(lines) > 1 else 'none yet'}")
        else:
            print(f"seed{s}: not started")
    sc = os.path.join(RESULTS, "scripted_test.csv")
    if os.path.exists(sc):
        ok = [int(l.split(",")[1]) for l in open(sc).read().strip().splitlines()[1:]]
        print(f"scripted controller: success {100*np.mean(ok):.1f}% on {len(ok)} test episodes")
    if len(vals) == len(SEEDS):
        print(f"all {len(vals)} seeds: mean {100*np.mean(vals):.1f}%, standard deviation {100*np.std(vals, ddof=1):.1f} points "
              f"(paper: about 55% after 50 epochs in Fig. 5, read by eye; 81.3 +/- 1.5% over 3 policies in Table III)")
    for name, n in (("eval", len(eval_targets())), ("eval_axes", len(SEEDS) + 1)):
        d = os.path.join(RESULTS, name)
        print(f"{name}: {len([f for f in os.listdir(d) if f.endswith('.csv')]) if os.path.isdir(d) else 0}/{n} files")


if __name__ == "__main__":
    main()
