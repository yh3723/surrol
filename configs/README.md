# Configuration files

One file per experimental condition and simulator version, collected by `experiment/make_configs.py` from the
`config.json` that each training run wrote when it ran. The script checks that all seeds of a condition ran with
identical settings and software versions. Test settings (episodes, error sizes, seeds) are fixed in the scripts and
listed in the top-level README and in `docs/settings_table.md`.

Total: 180 training runs, 44.9 hours of training time (three runs at a time, so about a third of that in real time).
Tests, and the 15 runs of the authors' own code, are in addition and were not timed per run.

| Simulator version | File | Seeds |
|---|---|---|
| default_branch_10f7c8f | `gauzeretrieve_sharednorm__ddpg_her.json` | 5 |
| default_branch_10f7c8f | `gauzeretrieve_sharednorm__ddpg_herdemo.json` | 5 |
| default_branch_10f7c8f | `needlepick__ddpg_herdemo.json` | 5 |
| default_branch_10f7c8f | `needlepick_sharednorm__ddpg_her.json` | 5 |
| default_branch_10f7c8f | `needlepick_sharednorm__ddpg_herdemo.json` | 5 |
| default_branch_10f7c8f | `needlereach__ddpg_clean.json` | 5 |
| default_branch_10f7c8f | `needlereach__ddpg_nocap.json` | 5 |
| default_branch_10f7c8f | `needlereach__td3_1critic.json` | 5 |
| default_branch_10f7c8f | `needlereach__td3_clean.json` | 5 |
| default_branch_10f7c8f | `needlereach__td3_delay1.json` | 5 |
| default_branch_10f7c8f | `needlereach__td3_jit2.json` | 5 |
| default_branch_10f7c8f | `needlereach__td3_jit5.json` | 5 |
| default_branch_10f7c8f | `needlereach__td3_notargetnoise.json` | 5 |
| iros2021_release_a903fa6 | `gauzeretrieve_sharednorm__ddpg_her.json` | 5 |
| iros2021_release_a903fa6 | `gauzeretrieve_sharednorm__ddpg_herdemo.json` | 5 |
| iros2021_release_a903fa6 | `needlepick__ddpg_herdemo.json` | 5 |
| iros2021_release_a903fa6 | `needlepick_sharednorm__ddpg_her.json` | 5 |
| iros2021_release_a903fa6 | `needlepick_sharednorm__ddpg_herdemo.json` | 5 |
| iros2021_release_a903fa6 | `needlepick_sharednorm_jit0.01__ddpg_herdemo.json` | 5 |
| iros2021_release_a903fa6 | `needlepick_sharednorm_jit0.25__ddpg_herdemo.json` | 5 |
| iros2021_release_a903fa6 | `needlepick_sharednorm_jit0.5__ddpg_herdemo.json` | 5 |
| iros2021_release_a903fa6 | `needlepick_sharednorm_jit1__ddpg_herdemo.json` | 5 |
| iros2021_release_a903fa6 | `needlepick_sharednorm_jit2__ddpg_herdemo.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__ddpg_clean.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__ddpg_jit2.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__ddpg_jit5.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__ddpg_nocap.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_1critic.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_clean.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_clean_100k.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_delay1.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_jit2.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_jit5.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_notargetnoise.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_off2.json` | 5 |
| iros2021_release_a903fa6 | `needlereach__td3_off5.json` | 5 |
