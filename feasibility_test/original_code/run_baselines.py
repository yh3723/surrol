# Wrapper around the unmodified OpenAI Baselines launcher for the SurRoL 2021 release.
# Use exactly like `python -m baselines.run ...` (the command in the authors' run/*.sh files).
# It does two things the authors' own (unpublished) modified packages did for them:
#   1. registers the SurRoL environments with gym and tells Baselines they are goal-based robotics tasks;
#   2. on machines without the Linux-only EGL renderer (macOS), skips loading it. Rendering is not used for
#      state-based training. No file of SurRoL or Baselines is changed.
import sys, warnings, pkgutil
warnings.filterwarnings("ignore")
import pybullet as p

_get_loader, _load_plugin = pkgutil.get_loader, p.loadPlugin
class _NoEGL:
    def get_filename(self):
        return ""
pkgutil.get_loader = lambda name: (_get_loader(name) or _NoEGL()) if name == "eglRenderer" else _get_loader(name)
p.loadPlugin = lambda path, *a, **k: -1 if path == "" else _load_plugin(path, *a, **k)

import surrol.gym  # noqa: registers NeedleReach-v0 etc. with gym (also in worker processes)

if __name__ == "__main__":
    import gym
    import baselines.run as br
    for e in gym.envs.registry.all():
        if "surrol" in str(e.entry_point):
            br._game_envs["robotics"].add(e.id)
    br.main(sys.argv)
