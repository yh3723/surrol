# Wrapper around the unmodified OpenAI Baselines launcher for the SurRoL 2021 release.
# Use exactly like `python -m baselines.run ...` (the command in the authors' run/*.sh files).
# It does two things the authors' own (unpublished) modified packages did for them:
#   1. registers the SurRoL environments with gym and tells Baselines they are goal-based robotics tasks;
#   2. skips the Linux-only EGL renderer where it is missing (see egl_skip.py);
#   3. lets Baselines read the demonstration file under NumPy 1.16.3 or newer (allow_pickle).
import sys, warnings
warnings.filterwarnings("ignore")
import egl_skip  # noqa
import numpy as np
# Baselines loads the demonstration file with numpy.load, which refuses such files since NumPy 1.16.3 unless
# allow_pickle=True is given. The file is the one made here by the authors' own script.
_np_load = np.load
np.load = lambda *a, **k: _np_load(*a, **{**{"allow_pickle": True}, **k})
import surrol.gym  # noqa: registers NeedleReach-v0 etc. with gym (also in worker processes)

if __name__ == "__main__":
    import os
    import gym
    import baselines.run as br
    # Public Baselines reads its HER settings in an order (her.py: prepare_params, then params.update(kwargs)) that
    # makes --batch_size on the command line have no effect: the batch stays at the default of 256. To run the
    # authors' command with the batch size it names, set ORIG_FORCE_BATCH (for example 1024): the default itself
    # is then changed before Baselines starts. Without the variable nothing is changed.
    if os.environ.get("ORIG_FORCE_BATCH"):
        from baselines.her.experiment import config as her_config
        her_config.DEFAULT_PARAMS["batch_size"] = int(os.environ["ORIG_FORCE_BATCH"])
    for e in gym.envs.registry.all():
        if "surrol" in str(e.entry_point):
            br._game_envs["robotics"].add(e.id)
    br.main(sys.argv)
