# Target-position error in SurRoL surgical-robot policies

Coursework for Reinforcement Learning for Bioengineers (BIOE70077), Imperial College London, 2026-27.

**Status: work in progress.** This README is a placeholder; the full version (installation, commands, expected run times, how to regenerate every figure, limitations, AI acknowledgement) will replace it before submission.

## Coursework task

How does error in the observed target position affect policies trained with DDPG and TD3 plus hindsight relabelling on SurRoL's NeedleReach task, and does training with noise reduce the effect?

## Source

- Paper: Xu et al., "SurRoL: An Open-source Reinforcement Learning Centered and dVRK Compatible Platform for Surgical Robot Learning", IROS 2021.
- Code: https://github.com/med-air/SurRoL, commit 10f7c8fbb8f6585cb41e09a2ff9231b126266765 (MIT licence). Not stored in this repository.

## Contents so far

- `experiment/experiment.py`: main experiment (training and evaluation).
- `experiment/results/`: configuration, learning curve, saved policy and final record for every training run; one evaluation file per controller; logs.
- `experiment/pilot_results/`: pilot runs, not part of the results.
- `feasibility_test/`: earlier test scripts and their raw results, with configuration records.
- `RUN_NOTES.md`: what was run, why, and what happened, including what did not work.
