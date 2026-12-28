# Runs the authors' own demonstration script (surrol/data/data_generation.py, unchanged) without a window and
# after skipping the Linux-only EGL renderer where it is missing. The script sets no random seed. Use:  python make_demos.py --env NeedlePick-v0
import os, runpy, sys, warnings
warnings.filterwarnings("ignore")
import egl_skip  # noqa
import surrol
import surrol.gym  # noqa: registers the environments with gym (the authors' modified gym did this itself)

script = os.path.join(list(surrol.__path__)[0], "data", "data_generation.py")   # surrol has no __init__.py
os.makedirs(os.path.join(os.path.dirname(script), "demo"), exist_ok=True)
# The authors' script opens the simulator window (render_mode='human'). Here it runs without a window: the option
# is dropped when the environment is made. The demonstrations themselves are produced by the unchanged script.
import gym
_make = gym.make
gym.make = lambda env_id, **kw: _make(env_id, **{k: v for k, v in kw.items() if k != "render_mode"})
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
