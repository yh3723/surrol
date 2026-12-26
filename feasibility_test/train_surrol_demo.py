"""TD3 + HER + demonstrations (HER+DEMO) on SurRoL single-arm tasks.

Same set-up as train_surrol.py (imported from it), plus the demonstration method the SurRoL paper
uses for the harder tasks (Nair et al. 2018, "Overcoming exploration in RL with demonstrations"):
  1. Before training, the task's built-in scripted controller (get_oracle_action) records --n_demos
     successful episodes.
  2. These episodes go into the HER replay buffer (so the critic learns from them, with goal relabelling)
     and into a separate demo buffer.
  3. The actor loss gets an extra behaviour-cloning term on demo samples, kept only where the critic
     rates the demo action higher than the actor's own action (the "Q-filter"):
        actor_loss = -Q(s, pi(s)) + bc_weight * mean( 1[Q(s,a_demo) > Q(s,pi(s))] * ||pi(s) - a_demo||^2 )
Output CSV: <task>_td3demo_seed<seed>.csv (same columns as train_surrol.py).
"""
import os, sys, time, csv, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--n_demos", type=int, default=100)
ap.add_argument("--bc_weight", type=float, default=1.0)
ap.add_argument("--demo_batch", type=int, default=128)
demo_args, _ = ap.parse_known_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_surrol as base  # parses the shared arguments (--task, --seed, --minutes, ...) and applies the SurRoL fixes
from train_surrol import SurRoLGymnasium, make_env, MAX_T, args
import numpy as np


def collect_demos(env, n, seed0=50_000):
    """Run the scripted controller until n successful episodes are recorded (raw, unnormalised obs)."""
    episodes, tries = [], 0
    while len(episodes) < n and tries < 3 * n:
        obs, _ = env.reset(seed=seed0 + tries); tries += 1
        ep = []
        for _ in range(MAX_T):
            a = np.clip(env.env.get_oracle_action(obs), -1, 1).astype(np.float32)
            nxt, r, term, trunc, info = env.step(a)
            ep.append((obs, a, r, nxt, term, trunc))
            obs = nxt
            if term or trunc:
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

    class TD3Demo(TD3):
        """TD3 whose actor update adds a Q-filtered behaviour-cloning loss on demonstration samples."""
        demo = None  # dict: obs (dict of arrays), actions

        def _demo_batch(self):
            idx = np.random.randint(0, len(self.demo["actions"]), demo_args.demo_batch)
            obs = {k: v[idx] for k, v in self.demo["obs"].items()}
            obs = self._vec_normalize_env.normalize_obs(obs)
            obs = {k: th.as_tensor(v, device=self.device) for k, v in obs.items()}
            return obs, th.as_tensor(self.demo["actions"][idx], device=self.device)

        def train(self, gradient_steps, batch_size=100):
            self.policy.set_training_mode(True)
            self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])
            for _ in range(gradient_steps):
                self._n_updates += 1
                d = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
                disc = getattr(d, "discounts", None)
                disc = disc if disc is not None else self.gamma
                with th.no_grad():
                    noise = d.actions.clone().data.normal_(0, self.target_policy_noise).clamp(-self.target_noise_clip, self.target_noise_clip)
                    na = (self.actor_target(d.next_observations) + noise).clamp(-1, 1)
                    nq, _ = th.min(th.cat(self.critic_target(d.next_observations, na), dim=1), dim=1, keepdim=True)
                    target = d.rewards + (1 - d.dones) * disc * nq
                cq = self.critic(d.observations, d.actions)
                critic_loss = sum(F.mse_loss(q, target) for q in cq)
                self.critic.optimizer.zero_grad(); critic_loss.backward(); self.critic.optimizer.step()

                if self._n_updates % self.policy_delay == 0:
                    actor_loss = -self.critic.q1_forward(d.observations, self.actor(d.observations)).mean()
                    dobs, dact = self._demo_batch()
                    pi = self.actor(dobs)
                    with th.no_grad():
                        keep = (self.critic.q1_forward(dobs, dact) > self.critic.q1_forward(dobs, pi)).float()
                    bc = (keep * ((pi - dact) ** 2).sum(dim=1, keepdim=True)).mean()
                    actor_loss = actor_loss + demo_args.bc_weight * bc
                    self.actor.optimizer.zero_grad(); actor_loss.backward(); self.actor.optimizer.step()
                    polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                    polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)
                    polyak_update(self.critic_batch_norm_stats, self.critic_batch_norm_stats_target, 1.0)
                    polyak_update(self.actor_batch_norm_stats, self.actor_batch_norm_stats_target, 1.0)

    venv = VecNormalize(SubprocVecEnv([make_env], start_method="spawn"), norm_obs=True, norm_reward=False, clip_obs=5.0, gamma=0.98)
    venv.seed(args.seed)
    eval_env = SurRoLGymnasium()
    np.random.seed(args.seed)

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
                print(f"{args.task} td3+demo | {self.num_timesteps} steps | {mins:.1f} min | success {sr:.2f}", flush=True)
            return (time.time() - self.t0) / 60 < args.minutes

    t0 = time.time()
    episodes, tries = collect_demos(eval_env, demo_args.n_demos)
    n_tr = sum(len(e) for e in episodes)
    print(f"demos: {len(episodes)} successful of {tries} scripted episodes, {n_tr} transitions "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)

    n = venv.action_space.shape[0]
    model = TD3Demo("MultiInputPolicy", venv, replay_buffer_class=HerReplayBuffer,
                    replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
                    action_noise=NormalActionNoise(np.zeros(n), 0.2 * np.ones(n)),
                    learning_rate=1e-3, buffer_size=500_000, batch_size=256, gamma=0.98, tau=0.05,
                    learning_starts=1000, policy_kwargs=dict(net_arch=[256, 256, 256]),
                    seed=args.seed, verbose=0)

    # demo transitions -> normaliser statistics, HER replay buffer, and demo buffer (raw obs; normalised when sampled)
    keys = list(episodes[0][0][0].keys())
    demo_obs = {k: np.stack([t[0][k] for e in episodes for t in e]) for k in keys}
    demo_act = np.stack([t[1] for e in episodes for t in e])
    for k in keys:
        venv.obs_rms[k].update(demo_obs[k])
    for e in episodes:
        for (o, a, r, o2, term, trunc) in e:
            done = term or trunc
            model.replay_buffer.add({k: v[None] for k, v in o.items()}, {k: v[None] for k, v in o2.items()},
                                    a[None], np.array([r], np.float32), np.array([done]),
                                    [{"TimeLimit.truncated": bool(trunc and not term)}])
    model.demo = {"obs": demo_obs, "actions": demo_act}

    log = os.path.join(args.out, f"{args.task}_td3demo_seed{args.seed}.csv")
    with open(log, "w") as f:
        csv.writer(f).writerow(["env_steps", "minutes", "success_rate"])
    print(f"td3+demo | start | success before training {evaluate(model):.2f}", flush=True)
    model.learn(10_000_000, callback=Logger(log, time.time()), reset_num_timesteps=True)
    print("done", flush=True)
    venv.close()
