"""DDPG/TD3 + HER on SurRoL single-arm tasks (da Vinci PSM, simulation only): NeedleReach, GauzeRetrieve, NeedlePick.

Changes from v1:
  * Training env runs in its own process; evaluation uses a separate env in the main process,
    so test episodes no longer interfere with training episodes (SurRoL uses one global PyBullet client per process).
  * Observations are normalised (VecNormalize, clip 5), as in the original HER/OpenAI-baselines code SurRoL used.
  * HER-style hyperparameters: gamma 0.98, tau 0.05, lr 1e-3, batch 256, 3x256 networks, action noise 0.2.
  * --algo td3 option (twin critics, delayed actor, target smoothing).
Includes the SurRoL memory-leak fix (cache textures) and works on macOS (no EGL needed for state-based training).
"""
import os, sys, time, csv, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=90)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--algo", choices=["ddpg", "td3"], default="td3")
ap.add_argument("--task", choices=["needlereach", "gauzeretrieve", "needlepick"], default="gauzeretrieve")
ap.add_argument("--eval_every", type=int, default=5000)
ap.add_argument("--n_eval", type=int, default=30)
ap.add_argument("--surrol", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                 "SurRoL", "Benchmark", "state_based"))
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
args, _ = ap.parse_known_args()
sys.path.insert(0, args.surrol)

import pybullet as p
_load_texture, _textures = p.loadTexture, {}
def _cached_texture(path, *a, **k):
    if path not in _textures:
        _textures[path] = _load_texture(path, *a, **k)
    return _textures[path]
p.loadTexture = _cached_texture  # memory-leak fix

# SurRoL imports its soft-body (MPM/Taichi) module at load time, but NeedleReach never uses it.
# Taichi starts Apple's Metal GPU backend on macOS, which crashes in background processes, so stub it out.
import types
_mpm = types.ModuleType("MPM"); _mpm.mpm3d = types.ModuleType("MPM.mpm3d")
sys.modules.setdefault("MPM", _mpm); sys.modules.setdefault("MPM.mpm3d", _mpm.mpm3d)

import gymnasium as gym
from gymnasium import spaces

MAX_T = 50  # episode length used in the SurRoL paper for goal-based tasks
TASKS = {"needlereach": ("surrol.tasks.needle_reach_org", "NeedleReach"),
         "gauzeretrieve": ("surrol.tasks.gauze_retrieve_org", "GauzeRetrieve"),
         "needlepick": ("surrol.tasks.needle_pick_org", "NeedlePick")}


class SurRoLGymnasium(gym.Env):
    """Old-gym SurRoL env -> Gymnasium API (what Stable-Baselines3 expects)."""
    def __init__(self):
        import importlib
        mod, cls = TASKS[args.task]
        self.env = getattr(importlib.import_module(mod), cls)()
        o = self.env.reset()
        self.observation_space = spaces.Dict({k: spaces.Box(-np.inf, np.inf, np.shape(v), np.float32) for k, v in o.items()})
        a = self.env.action_space
        self.action_space = spaces.Box(a.low, a.high, dtype=np.float32)
        self.t = 0
    def _o(self, o):
        return {k: np.asarray(v, np.float32) for k, v in o.items()}
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.t = 0
        return self._o(self.env.reset()), {}
    def step(self, a):
        o, r, _, info = self.env.step(np.asarray(a))
        self.t += 1
        return self._o(o), float(r), bool(info["is_success"]), self.t >= MAX_T, info
    def compute_reward(self, ag, dg, info):
        return self.env.compute_reward(ag, dg, info)


def make_env():
    return SurRoLGymnasium()


if __name__ == "__main__":
    import torch
    from stable_baselines3 import DDPG, TD3, HerReplayBuffer
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(2)

    venv = VecNormalize(SubprocVecEnv([make_env], start_method="spawn"), norm_obs=True, norm_reward=False, clip_obs=5.0, gamma=0.98)
    venv.seed(args.seed)
    eval_env = SurRoLGymnasium()  # separate process from training env
    rng = np.random.default_rng(args.seed)

    def evaluate(model):
        s = 0.0
        for ep in range(args.n_eval):
            obs, _ = eval_env.reset(seed=10_000 + ep)
            for _ in range(MAX_T):
                a, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
                obs, r, term, trunc, info = eval_env.step(a)
                if term or trunc:
                    break
            s += float(info["is_success"])
        return s / args.n_eval

    class Logger(BaseCallback):
        def __init__(self, path, t0):
            super().__init__(); self.path, self.t0, self.next = path, t0, args.eval_every
        def _on_step(self):
            if self.num_timesteps >= self.next:
                self.next += args.eval_every
                sr = evaluate(self.model); mins = (time.time() - self.t0) / 60
                with open(self.path, "a") as f:
                    csv.writer(f).writerow([self.num_timesteps, f"{mins:.1f}", sr])
                print(f"{args.task} {args.algo} | {self.num_timesteps} steps | {mins:.1f} min | success {sr:.2f}", flush=True)
            return (time.time() - self.t0) / 60 < args.minutes

    n = venv.action_space.shape[0]
    Algo = TD3 if args.algo == "td3" else DDPG
    model = Algo("MultiInputPolicy", venv, replay_buffer_class=HerReplayBuffer,
                 replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
                 action_noise=NormalActionNoise(np.zeros(n), 0.2 * np.ones(n)),
                 learning_rate=1e-3, buffer_size=500_000, batch_size=256, gamma=0.98, tau=0.05,
                 learning_starts=1000, policy_kwargs=dict(net_arch=[256, 256, 256]),
                 seed=args.seed, verbose=0)
    log = os.path.join(args.out, f"{args.task}_{args.algo}_seed{args.seed}.csv")
    with open(log, "w") as f:
        csv.writer(f).writerow(["env_steps", "minutes", "success_rate"])
    t0 = time.time()
    print(f"{args.algo} | start | success before training {evaluate(model):.2f}", flush=True)
    model.learn(10_000_000, callback=Logger(log, t0))
    print("done", flush=True)
    venv.close()
