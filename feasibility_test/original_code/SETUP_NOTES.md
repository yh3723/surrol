# Running the SurRoL authors' own training code (OpenAI Baselines, TensorFlow 1.14)

Status: installation and a first NeedleReach run tested by Claude on 28 Dec 2026 in Claude's cloud Linux
workspace (Ubuntu 24.04, Intel/AMD x86_64, 2 CPU cores, no GPU). NOT yet run on Yasmina's own machine.
Nothing from this test is a reported result.

Needs: a computer with an Intel or AMD processor (x86_64). TensorFlow 1.14 and Python 3.7 have no
build for Apple M-series chips.

Code: SurRoL branch `main` (the branch the repository README labels "IROS'21"), commit a903fa6
(28 Jun 2023). Note: our experiments use commit 10f7c8f, which is the repository's default branch
`SR-VPPV` (2025) and differs from `main` (see RUN_NOTES.md, entry of 28 Dec).

Steps that worked (in order):
1. Python 3.7.12 environment (micromamba / conda, conda-forge).
2. pip install tensorflow==1.14.0 "protobuf<3.21" numpy==1.21.6 gym==0.15.6 pybullet scipy pandas imageio
   opencv-python-headless "cloudpickle<1.4" click joblib tqdm        (pybullet 3.2.7 was installed)
3. conda-forge: mpi4py 3.1.3 and openmpi 4.1.6
4. pip install git+https://github.com/openai/baselines.git           (commit ea25b9e)
5. pip install roboticstoolbox-python imageio-ffmpeg ; pip install --no-deps -e <SurRoL main branch>
6. In <env>/etc/openmpi-mca-params.conf add:  plm_rsh_agent = /bin/false   and   rmaps_base_oversubscribe = 1
   (only needed where ssh is not installed, as in the test machine)
7. Run with run_baselines.py in this folder in place of `python -m baselines.run`, e.g.
   python run_baselines.py --num_env=2 --alg=her --env=NeedleReach-v0 --num_timesteps=1e5 --n_cycles=20 --seed=0 --log_path=<folder>

The authors' README says they used a "slightly modified" gym and a "modified" baselines, which they do
not publish. The steps above use the unmodified public packages plus the small wrapper.
