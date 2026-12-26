"""HER+DEMO on SurRoL, following the authors' own settings (SurRoL repo: Benchmark/state_based/run/herdemo_needlepick.sh).

The authors ran OpenAI-baselines HER (DDPG) with:
  --num_env=2 --num_timesteps=1e5 --bc_loss=1 --q_filter=1 --num_demo=100 --demo_batch_size=128
  --prm_loss_weight=0.001 --aux_loss_weight=0.0078 --n_cycles=20 --batch_size=1024 --random_eps=0.1 --noise_eps=0.1
plus the baselines HER defaults (3x256 networks, lr 1e-3, polyak 0.95, gamma 1-1/T = 0.98, action_l2 1.0,
returns clipped to [-1/(1-gamma), 0], 40 gradient steps per cycle, target networks updated once per cycle,
observation normalisation clipped at 5, fixed-length 50-step episodes, success read at the last step).

Reproduced here in Stable-Baselines3:
  * demonstrations: --n_demos successful episodes of the task's scripted controller, kept in their own HER buffer;
    every update uses 1024 samples = 896 from the agent's buffer + 128 from the demo buffer (critic and actor);
  * actor loss = 0.001 * ( -mean Q(s,pi(s)) + mean pi(s)^2 ) + 0.0078 * SUM over demo samples of
    1[Q(s,a_demo) > Q(s,pi(s))] * ||pi(s) - a_demo||^2        (behaviour cloning with Q-filter, Nair et al. 2018);
  * exploration: Gaussian noise 0.1, and with probability 0.1 a uniformly random action;
  * one "cycle" = 100 environment steps, then 40 gradient steps, then one soft target update (tau 0.05);
  * episodes always run 50 steps (no early stop on success), as in baselines.
Differences that remain: one environment process instead of two; a TensorFlow -> PyTorch implementation.
Output CSV: <task>_<algo>herdemo_seed<seed>.csv  (env_steps, minutes, success_rate).
"""
import os, sys, time, csv, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--timesteps", type=int, default=100_000)   # authors: --num_timesteps=1e5
ap.add_argument("--n_demos", type=int, default=100)         # authors: --num_demo=100; 0 = plain HER (no demonstrations)
ap.add_argument("--demo_batch", type=int, default=128)      # authors: --demo_batch_size=128
ap.add_argument("--batch", type=int, default=1024)          # authors: --batch_size=1024
ap.add_argument("--prm_w", type=float, default=0.001)       # authors: --prm_loss_weight=0.001
ap.add_argument("--aux_w", type=float, default=0.0078)      # authors: --aux_loss_weight=0.0078
ap.add_argument("--random_eps", type=float, default=0.1)    # authors: --random_eps=0.1
ap.add_argument("--noise_eps", type=float, default=0.1)     # authors: --noise_eps=0.1
ap.add_argument("--cycle_steps", type=int, default=100)     # 2 episodes x 50 steps per cycle (num_env=2)
ap.add_argument("--n_batches", type=int, default=40)        # baselines HER default
ap.add_argument("--action_l2", type=float, default=1.0)     # baselines HER default
hd, _ = ap.parse_known_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_surrol as base  # shared args (--task, --seed, --algo, --minutes, --eval_every, --n_eval, --out) + SurRoL fixes
from train_surrol import SurRoLGymnasium, MAX_T, args
import numpy as np


class FixedLength(SurRoLGymnasium):
    """Episodes always last MAX_T steps (baselines HER never stops an episode early)."""
    def step(self, a):
        o, r, _, trunc, info = super().step(a)
        return o, r, False, trunc, info


def make_env_fixed():
    return FixedLength()


def collect_demos(env, n, seed0=50_000):
    episodes, tries = [], 0
    while len(episodes) < n and tries < 3 * n:
        obs, _ = env.reset(seed=seed0 + tries); tries += 1
        ep = []
        for _ in range(MAX_T):
            a = np.clip(env.env.get_oracle_action(obs), -1, 1).astype(np.float32)
            nxt, r, term, trunc, info = env.step(a)
            ep.append((obs, a, r, nxt, trunc))
            obs = nxt
            if trunc:
                break
        if info["is_success"]:
            episodes.append(ep)
    return episodes, tries


if __name__ == "__main__":
    import torch as th
    import torch.nn.functional as F
    from stable_baselines3 import TD3, HerReplayBuffer
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.utils import polyak_update
    th.set_num_threads(2)
    gamma = 0.98
    clip_return = 1.0 / (1.0 - gamma)

    class HerDemo(TD3):
        demo_buffer = None

        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            a, ba = super()._sample_action(learning_starts, action_noise, n_envs)
            if self.num_timesteps >= learning_starts and hd.random_eps > 0:
                m = np.random.rand(n_envs) < hd.random_eps
                r = np.random.uniform(-1, 1, a.shape).astype(a.dtype)
                a = np.where(m[:, None], r, a); ba = np.where(m[:, None], r, ba)
            return a, ba

        def train(self, gradient_steps, batch_size=100):
            self.policy.set_training_mode(True)
            nd = hd.demo_batch if self.demo_buffer is not None else 0
            for _ in range(gradient_steps):
                self._n_updates += 1
                d = self.replay_buffer.sample(batch_size - nd, env=self._vec_normalize_env)
                if nd:
                    e = self.demo_buffer.sample(nd, env=self._vec_normalize_env)
                    obs = {k: th.cat([d.observations[k], e.observations[k]]) for k in d.observations}
                    nobs = {k: th.cat([d.next_observations[k], e.next_observations[k]]) for k in d.observations}
                    act = th.cat([d.actions, e.actions]); rew = th.cat([d.rewards, e.rewards])
                else:   # plain HER: the whole batch from the agent's own buffer, no behaviour cloning
                    obs, nobs, act, rew = d.observations, d.next_observations, d.actions, d.rewards
                with th.no_grad():
                    na = self.actor_target(nobs)
                    if self.target_policy_noise > 0:  # TD3 only
                        na = (na + (th.randn_like(na) * self.target_policy_noise).clamp(-self.target_noise_clip, self.target_noise_clip)).clamp(-1, 1)
                    nq, _ = th.min(th.cat(self.critic_target(nobs, na), dim=1), dim=1, keepdim=True)
                    target = (rew + gamma * nq).clamp(-clip_return, 0.0)  # fixed-length episodes: no terminal states
                critic_loss = sum(F.mse_loss(q, target) for q in self.critic(obs, act))
                self.critic.optimizer.zero_grad(); critic_loss.backward(); self.critic.optimizer.step()

                if self._n_updates % self.policy_delay == 0:
                    pi = self.actor(obs)
                    q_pi = self.critic.q1_forward(obs, pi)
                    actor_loss = hd.prm_w * (-q_pi.mean() + hd.action_l2 * (pi ** 2).mean())
                    if nd:
                        pi_d, a_d = pi[-nd:], act[-nd:]
                        with th.no_grad():
                            keep = (self.critic.q1_forward({k: v[-nd:] for k, v in obs.items()}, a_d) > q_pi[-nd:]).float()
                        actor_loss = actor_loss + hd.aux_w * (keep * (pi_d - a_d) ** 2).sum()
                    self.actor.optimizer.zero_grad(); actor_loss.backward(); self.actor.optimizer.step()
            # baselines updates the target networks once per cycle, after all gradient steps
            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
            polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)

    venv = VecNormalize(SubprocVecEnv([make_env_fixed], start_method="spawn"), norm_obs=True, norm_reward=False, clip_obs=5.0, gamma=gamma)
    venv.seed(args.seed)
    eval_env = FixedLength()
    np.random.seed(args.seed)

    def evaluate(model):
        s = 0.0
        for ep in range(args.n_eval):
            obs, _ = eval_env.reset(seed=10_000 + ep)
            for _ in range(MAX_T):
                a, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
                obs, r, term, trunc, info = eval_env.step(a)
                if trunc:
                    break
            s += float(info["is_success"])  # success at the final step, as baselines reports it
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
                print(f"{args.task} {args.algo}+HER{'+DEMO' if hd.n_demos > 0 else ''} | {self.num_timesteps} steps | {mins:.1f} min | success {sr:.2f}", flush=True)
            return (time.time() - self.t0) / 60 < args.minutes

    t0 = time.time()
    episodes, tries = collect_demos(eval_env, hd.n_demos) if hd.n_demos > 0 else ([], 0)
    print(f"demos: {len(episodes)} successful of {tries} scripted episodes ({(time.time()-t0)/60:.1f} min)", flush=True)
    if hd.n_demos > 0 and not episodes:
        sys.exit("scripted controller produced no successful episodes")

    n = venv.action_space.shape[0]
    ddpg = args.algo == "ddpg"
    model = HerDemo("MultiInputPolicy", venv, replay_buffer_class=HerReplayBuffer,
                    replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
                    action_noise=NormalActionNoise(np.zeros(n), hd.noise_eps * np.ones(n)),
                    learning_rate=1e-3, buffer_size=1_000_000, batch_size=hd.batch, gamma=gamma, tau=0.05,
                    learning_starts=hd.cycle_steps, train_freq=(hd.cycle_steps, "step"), gradient_steps=hd.n_batches,
                    policy_delay=1 if ddpg else 2, target_policy_noise=0.0 if ddpg else 0.2,
                    policy_kwargs=dict(net_arch=[256, 256, 256], n_critics=1 if ddpg else 2),
                    seed=args.seed, verbose=0)

    if episodes:
        keys = list(episodes[0][0][0].keys())
        for k in keys:
            venv.obs_rms[k].update(np.stack([t[0][k] for e in episodes for t in e]))
        n_tr = sum(len(e) for e in episodes)
        model.demo_buffer = HerReplayBuffer(n_tr + 10 * MAX_T, venv.observation_space, venv.action_space, env=venv,
                                            device=model.device, n_envs=1, n_sampled_goal=4, goal_selection_strategy="future")
    for e in episodes:
        for (o, a, r, o2, trunc) in e:
            model.demo_buffer.add({k: v[None] for k, v in o.items()}, {k: v[None] for k, v in o2.items()},
                                  a[None], np.array([r], np.float32), np.array([trunc]),
                                  [{"TimeLimit.truncated": bool(trunc)}])

    log = os.path.join(args.out, f"{args.task}_{args.algo}{'herdemo' if hd.n_demos > 0 else 'her'}_seed{args.seed}.csv")
    import json, platform
    vers = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__}
    for m in ["torch", "stable_baselines3", "gymnasium"]:
        try:
            vers[m] = __import__(m).__version__
        except Exception:
            vers[m] = "?"
    with open(log.replace(".csv", "_config.json"), "w") as f:   # configuration record for this run
        json.dump({"script": os.path.basename(__file__), "task": args.task, "algorithm": args.algo, "seed": args.seed,
                   "minutes_limit": args.minutes, "eval_every": args.eval_every, "n_eval": args.n_eval,
                   "herdemo_settings": vars(hd), "demos_collected": len(episodes), "scripted_episodes_tried": tries,
                   "fixed_settings": {"gamma": gamma, "tau": 0.05, "lr": 1e-3, "buffer": 1_000_000, "net": [256, 256, 256],
                                      "her": "future, 4 goals", "obs_norm_clip": 5.0, "episode_steps": MAX_T},
                   "versions": vers, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    with open(log, "w") as f:
        csv.writer(f).writerow(["env_steps", "minutes", "success_rate"])
    print(f"{args.algo}+HER{'+DEMO' if hd.n_demos > 0 else ''} | start | success before training {evaluate(model):.2f}", flush=True)
    model.learn(hd.timesteps, callback=Logger(log, time.time()))
    print("done", flush=True)
    venv.close()
