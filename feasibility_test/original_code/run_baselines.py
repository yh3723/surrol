# Wrapper: registers the SurRoL environments, then calls the unmodified OpenAI Baselines launcher.
# Use exactly like `python -m baselines.run ...` (the command in the authors' run/*.sh files).
import sys, warnings
warnings.filterwarnings("ignore")
import surrol.gym  # noqa: registers NeedleReach-v0 etc. with gym (also in worker processes)
if __name__ == "__main__":
    import gym
    import baselines.run as br
    # Baselines sorts environments into types from gym's registry at import time; add the SurRoL ones as 'robotics'.
    for e in gym.envs.registry.all():
        if "surrol" in str(e.entry_point):
            br._game_envs["robotics"].add(e.id)
    br.main(sys.argv)
