"""Feasibility test for the RL coursework: DDPG + HER on SurRoL NeedleReach (da Vinci PSM, simulation only).

Runs for a fixed wall-clock budget, evaluates every EVAL_EVERY steps on 20 fixed test episodes,
and logs (steps, minutes, success rate) to a CSV. Includes a fix for SurRoL's memory leak:
PyBullet keeps every texture loaded after resetSimulation, so textures are cached instead of reloaded.
"""
import os, sys, time, csv, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=60)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--surrol", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "SurRoL", "Benchmark", "state_based"))
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
args = ap.parse_args()
sys.path.insert(0, args.surrol)

import pybullet as p
_load_texture, _textures = p.loadTexture, {}
def _cached_texture(path, *a, **k):
    if path not in _textures:
        _textures[path] = _load_texture(path, *a, **k)
    return _textures[path]
p.loadTexture = _cached_texture  # memory-leak fix

import gymnasium as gym
from gymnasium import spaces
from surrol.tasks.needle_reach_org import NeedleReach
from stable_baselines3 import DDPG, HerReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback

MAX_T, EVAL_EVERY, N_EVAL = 50, 2000, 20


class SurRoLGymnasium(gym.Env):
    """Old-gym SurRoL env -> Gymnasium API (what Stable-Baselines3 expects)."""
    def __init__(self):
        self.env = NeedleReach()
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


env = SurRoLGymnasium()
eval_env = env  # single PyBullet client; evaluation episodes use fixed seeds


def evaluate(model):
    s = 0.0
    for ep in range(N_EVAL):
        obs, _ = eval_env.reset(seed=10_000 + ep)
        for _ in range(MAX_T):
            obs, r, term, trunc, info = eval_env.step(model.predict(obs, deterministic=True)[0])
            if term or trunc:
                break
        s += float(info["is_success"])
    np.random.seed(args.seed + int(time.time()) % 1000)  # restore training randomness
    return s / N_EVAL


class Logger(BaseCallback):
    def __init__(self, path, t0, budget):
        super().__init__(); self.path, self.t0, self.budget, self.next = path, t0, budget, EVAL_EVERY
    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += EVAL_EVERY
            sr = evaluate(self.model); mins = (time.time() - self.t0) / 60
            with open(self.path, "a") as f:
                csv.writer(f).writerow([self.num_timesteps, f"{mins:.1f}", sr])
            print(f"{self.num_timesteps} steps | {mins:.1f} min | success {sr:.2f}", flush=True)
        return (time.time() - self.t0) / 60 < self.budget


n = env.action_space.shape[0]
model = DDPG("MultiInputPolicy", env, replay_buffer_class=HerReplayBuffer,
             replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
             action_noise=NormalActionNoise(np.zeros(n), 0.1 * np.ones(n)),
             buffer_size=200_000, learning_starts=1000, seed=args.seed, verbose=0)
log = os.path.join(args.out, f"needlereach_seed{args.seed}.csv")
with open(log, "w") as f:
    csv.writer(f).writerow(["env_steps", "minutes", "success_rate"])
t0 = time.time()
print(f"start | success before training {evaluate(model):.2f}", flush=True)
model.learn(10_000_000, callback=Logger(log, t0, args.minutes))
print("done", flush=True)
