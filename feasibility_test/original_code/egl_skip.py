# On machines without the Linux-only EGL renderer (macOS), SurRoL's 2021 files fail when they try to load it.
# Importing this module before SurRoL skips that step. Rendering is not used for state-based training, and no
# file of SurRoL or Baselines is changed.
import pkgutil
import pybullet as p

_get_loader, _load_plugin = pkgutil.get_loader, p.loadPlugin


class _NoEGL:
    def get_filename(self):
        return ""


pkgutil.get_loader = lambda name: (_get_loader(name) or _NoEGL()) if name == "eglRenderer" else _get_loader(name)
p.loadPlugin = lambda path, *a, **k: -1 if path == "" else _load_plugin(path, *a, **k)
