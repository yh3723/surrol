"""Test the policies saved by the AUTHORS' training code on OUR fixed test episodes. Added 29 Dec 2026.

Why: during training Baselines tests 20 episodes per epoch with start positions of its own, while our policies are
tested on 200 fixed episodes (NeedlePick: start seeds 40000-40199, as experiment/needlepick.py; NeedleReach: start
seeds 30000-30199, as the confirmation test of experiment/experiment.py). With this script both kinds of policy are
tested on the same episodes, and the NeedlePick number can be set beside the paper's Table III (200 episodes per model).

It trains nothing. For every finished run in runs/ it rebuilds the Baselines DDPG networks with the Baselines
defaults (3 x 256, as in training), loads the saved variables (runs/<run>/policy) and runs the policy without
exploration noise for 50 steps per episode. Success is read at the last step, as everywhere else.

Use (in the surrol37 environment, see SETUP_NOTES.md):   python test_original_policies.py
Output: runs/<run>/test_200.csv (one line per episode) and runs/test_200_summary.csv (one line per run).
"""
import os, sys, csv, subprocess, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RUNS = os.path.join(HERE, "runs")
ENV_OF = {"needlereach": "NeedleReach-v0", "needlepick": "NeedlePick-v0"}
SEED0 = {"NeedleReach-v0": 30_000, "NeedlePick-v0": 40_000}
N, MAX_T, MM = 200, 50, 0.005


def test_one(run, n):
    import egl_skip  # noqa
    import numpy as np
    import surrol.gym  # noqa: registers the SurRoL environments with gym
    import gym
    from baselines.her.experiment import config
    import baselines.common.tf_util as U
    env_name = ENV_OF[run.split("_")[0]]
    params = dict(config.DEFAULT_PARAMS)
    params["env_name"], params["replay_strategy"] = env_name, "future"
    params = config.prepare_params(params)
    params["rollout_batch_size"] = 1
    policy = config.configure_ddpg(dims=config.configure_dims(params), params=params, clip_return=True)
    U.load_variables(os.path.join(RUNS, run, "policy"))
    env = gym.make(env_name)
    rows = []
    for ep in range(n):
        np.random.seed(SEED0[env_name] + ep)       # SurRoL places the needle and the target with numpy's global generator
        o = env.reset()
        for _ in range(MAX_T):
            a = policy.get_actions(o["observation"], o["achieved_goal"], o["desired_goal"])   # main network, no noise
            o, r, done, info = env.step(a)
        d = float(np.linalg.norm(o["achieved_goal"] - o["desired_goal"])) / MM
        rows.append([ep, int(info["is_success"]), round(d, 3)])
    out = os.path.join(RUNS, run, f"test_{n}.csv")
    with open(out, "w") as f:
        w = csv.writer(f); w.writerow(["episode", "success", "final_dist_mm"]); w.writerows(rows)
    print(f"{run}: success {100 * sum(r[1] for r in rows) / n:.1f}% on {n} episodes", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--one":
        test_one(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else N)
        sys.exit(0)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N
    runs = sorted(r for r in os.listdir(RUNS) if r.split("_")[0] in ENV_OF and os.path.exists(os.path.join(RUNS, r, "policy")))
    print(f"{len(runs)} saved policies found", flush=True)
    for r in runs:                                  # one process per policy: a fresh TensorFlow graph each time
        if not os.path.exists(os.path.join(RUNS, r, f"test_{n}.csv")):
            with open(os.path.join(RUNS, r, f"test_{n}.log"), "w") as log:
                subprocess.call([sys.executable, os.path.abspath(__file__), "--one", r, str(n)], stdout=log, stderr=subprocess.STDOUT)
        f = os.path.join(RUNS, r, f"test_{n}.csv")
        if os.path.exists(f):
            ok = [int(l.split(",")[1]) for l in open(f).read().strip().splitlines()[1:]]
            print(f"{r}: {100 * sum(ok) / len(ok):.1f}% of {len(ok)} episodes", flush=True)
        else:
            print(f"{r}: FAILED, see {os.path.join(RUNS, r, f'test_{n}.log')}", flush=True)
    with open(os.path.join(RUNS, f"test_{n}_summary.csv"), "w") as f:
        w = csv.writer(f); w.writerow(["run", "episodes", "success"])
        for r in runs:
            p = os.path.join(RUNS, r, f"test_{n}.csv")
            if os.path.exists(p):
                ok = [int(l.split(",")[1]) for l in open(p).read().strip().splitlines()[1:]]
                w.writerow([r, len(ok), round(sum(ok) / len(ok), 4)])
    print("TEST OF THE AUTHORS' POLICIES DONE", flush=True)
