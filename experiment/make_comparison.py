"""Comparison tables and one figure. Reads saved result files only; trains and tests nothing.

    python make_comparison.py

What it compares:
  1. The authors' original training code (OpenAI Baselines, run on this Mac, files in
     feasibility_test/original_code/runs/) with our re-implementation (Stable-Baselines3).
  2. The two versions of the SurRoL task files: the repository's default branch (results/) and the
     IROS 2021 release (results_2021/).
  3. NeedlePick before and after the correction of the goal normalisation (needlepick/ and
     needlepick_sharednorm/), when the corrected runs exist.

Everything is written to results/tables/ (names starting with "original_code", "version", "reproduction")
and results/figures/fig_reproduction.*. Parts whose input files do not exist yet are skipped with a message.
Statistics as in make_figures.py: one training run = one sample; 95% percentile bootstrap intervals over
seeds (10,000 resamples); differences between separately trained sets of policies are unpaired.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_figures as mf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
R_DEFAULT = os.path.join(HERE, "results")
R_2021 = os.path.join(HERE, "results_2021")
ORIG = os.path.join(REPO, "feasibility_test", "original_code", "runs")
SEEDS = mf.SEEDS
STEPS_PER_EPOCH = 2000         # 20 cycles x 2 environments x 50 steps in the authors' code; 20 cycles x 100 steps in ours
LAST = 5                       # epochs averaged at the end of a run of the authors' code (5 x 20 = 100 test episodes)

ORIG_VARIANTS = [              # folder prefix, task, label
    ("needlereach_her", "NeedleReach", "Authors' code, HER"),
    ("needlepick_herdemo", "NeedlePick", "Authors' code, HER + demonstrations (as published: batch 256 in effect)"),
    ("needlepick_herdemo_batch1024", "NeedlePick", "Authors' code, HER + demonstrations (batch 1024 forced)"),
]
C_ORIG, C_ORIG2, C_OURS, C_OURS2 = "#6B6B6B", "#AA4499", "#0072B2", "#D55E00"


def seed_ci(x, rng):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(x), (mf.B, len(x)))
    return tuple(np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))


def diff_ci(a, b, rng):
    """Mean of a minus mean of b with an unpaired seed-bootstrap interval."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ia = rng.integers(0, len(a), (mf.B, len(a))); ib = rng.integers(0, len(b), (mf.B, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def summary_row(condition, metric, x, rng, **extra):
    x = np.asarray(x, dtype=float)
    lo, hi = seed_ci(x, rng)
    return dict(condition=condition, metric=metric, seeds=len(x), mean=x.mean(), sd=x.std(ddof=1) if len(x) > 1 else np.nan,
                ci_lo=lo, ci_hi=hi, per_seed=" ".join(f"{v:.3f}" for v in x), **extra)


# ----------------------------------------------------------------------------- 1. authors' code
def load_original():
    """{folder prefix: list of per-seed DataFrames (epoch, success)}; only complete sets of 5 seeds."""
    out = {}
    for prefix, _, _ in ORIG_VARIANTS:
        runs = []
        for k in SEEDS:
            f = os.path.join(ORIG, f"{prefix}_seed{k}", "progress.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                runs.append(pd.DataFrame(dict(epoch=d["epoch"].astype(int) + 1, success=d["test/success_rate"].astype(float),
                                              train_success=d["train/success_rate"].astype(float))))
        if len(runs) == len(SEEDS):
            out[prefix] = runs
    return out


def original_tables(orig, rng):
    per_seed, summary = [], []
    for prefix, task, label in ORIG_VARIANTS:
        if prefix not in orig:
            continue
        last, lastk, first100 = [], [], []
        for k, d in enumerate(orig[prefix]):
            full = d.epoch[d.success >= 1.0]
            row = dict(variant=prefix, task=task, seed=k, epochs=len(d), first_epoch_at_100=full.iloc[0] if len(full) else np.nan,
                       best_epoch_success=d.success.max(), last_epoch_success=d.success.iloc[-1],
                       mean_last_5_epochs=d.success.iloc[-LAST:].mean(), epochs_below_100_after_first=int((d.success[d.epoch > (full.iloc[0] if len(full) else 10**9)] < 1.0).sum()))
            per_seed.append(row); last.append(row["last_epoch_success"]); lastk.append(row["mean_last_5_epochs"]); first100.append(row["first_epoch_at_100"])
        summary.append(summary_row(label, "success, last epoch (20 test episodes per seed)", last, rng, task=task))
        summary.append(summary_row(label, f"success, mean of last {LAST} epochs (100 test episodes per seed)", lastk, rng, task=task))
        if task == "NeedleReach":
            summary.append(summary_row(label, "first epoch with 100% test success", first100, rng, task=task))
    return pd.DataFrame(per_seed), pd.DataFrame(summary)


def original_fixed_test(prefix, n=200):
    """Per-seed success of the authors'-code policies on our fixed test episodes (test_original_policies.py), or None."""
    files = [os.path.join(ORIG, f"{prefix}_seed{k}", f"test_{n}.csv") for k in SEEDS]
    return np.array([pd.read_csv(f).success.mean() for f in files]) if all(os.path.exists(f) for f in files) else None


# ----------------------------------------------------------------------------- 2. our runs
def our_curves(root, sub, cond):
    files = [os.path.join(root, sub, "train", cond, f"seed{k}", "learning_curve.csv") for k in SEEDS]
    return [pd.read_csv(f) for f in files] if all(os.path.exists(f) for f in files) else None


def np_final(root, sub, cond="ddpg_herdemo"):
    """Per-seed success in the 200-episode test of our policies (needlepick.py), or None."""
    files = [os.path.join(root, sub, "train", cond, f"seed{k}", "final_test.csv") for k in SEEDS]
    return np.array([pd.read_csv(f).success.mean() for f in files]) if all(os.path.exists(f) for f in files) else None


def reach_final(root, cond):
    """Per-seed success without error in the planned 50-episode test of our NeedleReach policies, or None."""
    data = mf.load_set(os.path.join(root, "eval"))
    if cond not in data:
        return None
    m = mf.matrix(data[cond], "none", 0.0)
    return None if m is None else m.mean(axis=1)


OUR_NP = [  # results root, sub-folder, label
    (R_2021, "needlepick", "Ours, 2021 files, as first run (goal normalisation defect)"),
    (R_2021, "needlepick_sharednorm", "Ours, 2021 files, corrected normalisation"),
    (R_DEFAULT, "needlepick", "Ours, default-branch files, as first run (goal normalisation defect)"),
    (R_DEFAULT, "needlepick_sharednorm", "Ours, default-branch files, corrected normalisation"),
]


# Added 29 Dec: the other cells of the reproduction table. First version = feasibility_test/train_surrol_herdemo.py
# (default-branch files, goal normalisation defect, last 30-episode check of each run); corrected = needlepick.py with
# NP_NORM=shared and NP_TASK / NP_DEMOS (200 test episodes per seed).
FIRST_CELLS = [("GauzeRetrieve", "gauzeretrieve_ddpgherdemo", "with demonstrations"), ("GauzeRetrieve", "gauzeretrieve_ddpgher", "without demonstrations"),
               ("NeedlePick", "needlepick_ddpgher", "without demonstrations")]
CORRECTED_CELLS = [("GauzeRetrieve", "gauzeretrieve_sharednorm", "ddpg_herdemo", "with demonstrations"),
                   ("GauzeRetrieve", "gauzeretrieve_sharednorm", "ddpg_her", "without demonstrations"),
                   ("NeedlePick", "needlepick_sharednorm", "ddpg_her", "without demonstrations")]


def first_version_cell(prefix):
    files = [os.path.join(REPO, "feasibility_test", f"{prefix}_seed{k}.csv") for k in SEEDS]
    if not all(os.path.exists(f) for f in files):
        return None
    return np.array([float(pd.read_csv(f).success_rate.iloc[-1]) for f in files])


def other_cells(rng):
    rows = [dict(task="GauzeRetrieve", condition="Paper, Fig. 5 (HER + demonstrations, 3 seeds; read by eye)", metric="success at 50 epochs", mean=mf.PAPER_FIG5_GAUZE),
            dict(task="GauzeRetrieve / NeedlePick", condition="Paper, Fig. 5 (HER without demonstrations)", metric="success at 50 epochs", mean=0.0)]
    for task, prefix, what in FIRST_CELLS:
        x = first_version_cell(prefix)
        if x is not None:
            rows.append(summary_row(f"Ours, default-branch files, first version (goal normalisation defect), {what}",
                                    "success, last check of 30 episodes per seed, after 50 epochs", x, rng, task=task))
    for root, where in ((R_2021, "2021 files"), (R_DEFAULT, "default-branch files")):
        for task, sub, cond, what in CORRECTED_CELLS:
            x = np_final(root, sub, cond)
            if x is not None:
                rows.append(summary_row(f"Ours, {where}, corrected normalisation, {what}",
                                        "success, 200 test episodes per seed, after 50 epochs", x, rng, task=task))
    return rows


def reproduction_table(orig_summary, rng):
    """One table for the paper's reproduction part: paper, authors' code, ours."""
    rows = [dict(task="NeedleReach", condition="Paper, Fig. 5 (HER, 3 seeds; read by eye)", metric="success at 50 epochs", mean=1.0),
            dict(task="NeedlePick", condition="Paper, Fig. 5 (HER + demonstrations, 3 seeds; read by eye)", metric="success at 50 epochs", mean=mf.PAPER_FIG5_AT_50_EPOCHS),
            dict(task="NeedlePick", condition="Paper, Table III (3 policies, 200 episodes each; training length not given)", metric="success", seeds=3, mean=mf.PAPER_TABLE3, sd=0.015)]
    rows += orig_summary[orig_summary.metric.str.startswith("success")].to_dict("records") if len(orig_summary) else []
    for prefix, task, label in ORIG_VARIANTS:       # the same policies on our fixed test episodes (added 29 Dec)
        x = original_fixed_test(prefix)
        if x is not None:
            rows.append(summary_row(label, "success, our 200 fixed test episodes per seed, after 50 epochs", x, rng, task=task))
    for root, label in ((R_2021, "Ours (DDPG + HER), 2021 files"), (R_DEFAULT, "Ours (DDPG + HER), default-branch files")):
        x = reach_final(root, "ddpg_clean")
        if x is not None:
            rows.append(summary_row(label, "success, 50 test episodes per seed, after 25 epochs", x, rng, task="NeedleReach"))
    for root, sub, label in OUR_NP:
        x = np_final(root, sub)
        if x is not None:
            rows.append(summary_row(label, "success, 200 test episodes per seed, after 50 epochs", x, rng, task="NeedlePick"))
    rows += other_cells(rng)
    df = pd.DataFrame(rows)
    return df.sort_values("task", kind="stable")[["task", "condition", "metric", "seeds", "mean", "sd", "ci_lo", "ci_hi", "per_seed"]]


def reproduction_differences(orig, rng):
    """Differences that the text quotes, each with an unpaired seed-bootstrap interval."""
    rows = []

    def add(name, a, b):
        if a is not None and b is not None:
            d, lo, hi = diff_ci(a, b, rng); rows.append(dict(comparison=name, diff=d, ci_lo=lo, ci_hi=hi, n_a=len(a), n_b=len(b)))

    last5 = {p: np.array([d.success.iloc[-LAST:].mean() for d in runs]) for p, runs in orig.items()}
    a256, a1024 = last5.get("needlepick_herdemo"), last5.get("needlepick_herdemo_batch1024")
    add("authors' code: batch 1024 forced minus batch 256 (2021 files)", a1024, a256)
    for root, sub, label in OUR_NP:
        x = np_final(root, sub)
        if root == R_2021:
            add(f"{label} minus authors' code, batch 256", x, a256)
            add(f"{label} minus authors' code, batch 1024", x, a1024)
    t256, t1024 = original_fixed_test("needlepick_herdemo"), original_fixed_test("needlepick_herdemo_batch1024")
    ours = np_final(R_2021, "needlepick_sharednorm")
    add("same 200 test episodes, 2021 files: ours (corrected) minus authors' code, batch 256", ours, t256)
    add("same 200 test episodes, 2021 files: ours (corrected) minus authors' code, batch 1024", ours, t1024)
    add("same 200 test episodes, 2021 files: authors' code, batch 1024 minus batch 256", t1024, t256)
    for root in (R_2021, R_DEFAULT):
        where = "2021 files" if root == R_2021 else "default-branch files"
        add(f"ours, {where}: corrected minus first run", np_final(root, "needlepick_sharednorm"), np_final(root, "needlepick"))
    for sub, what in (("needlepick", "first run"), ("needlepick_sharednorm", "corrected")):
        add(f"ours, {what}: 2021 files minus default-branch files", np_final(R_2021, sub), np_final(R_DEFAULT, sub))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3. the two versions, NeedleReach
def version_table(folder, rng):
    """Success of every controller present in both result folders, setting by setting."""
    a, b = mf.load_set(os.path.join(R_DEFAULT, folder)), mf.load_set(os.path.join(R_2021, folder))
    rows = []
    for g in mf.GROUPS + mf.EXTRA:
        if g not in a or g not in b:
            continue
        for t, s in mf.settings_of(a):
            ma, mb = mf.matrix(a[g], t, s), mf.matrix(b[g], t, s)
            if ma is None or mb is None:
                continue
            la, ha = mf.boot_seed(ma, rng); lb, hb = mf.boot_seed(mb, rng)
            st = mf.diff_stats(mb, ma, rng, paired=False) if ma.shape[1] == mb.shape[1] else {}
            rows.append(dict(controller=g, noise_type=t, sigma_mm=s, n_seeds=ma.shape[0], n_episodes=ma.shape[1],
                             success_default=ma.mean(axis=1).mean(), default_ci_lo=la, default_ci_hi=ha,
                             success_2021=mb.mean(axis=1).mean(), v2021_ci_lo=lb, v2021_ci_hi=hb,
                             diff_2021_minus_default=st.get("diff", np.nan), diff_seed_lo=st.get("seed_lo", np.nan), diff_seed_hi=st.get("seed_hi", np.nan),
                             diff_cross_lo=st.get("cross_lo", np.nan), diff_cross_hi=st.get("cross_hi", np.nan)))
    return pd.DataFrame(rows)


def version_hypotheses(tag):
    """The planned comparisons (H1 to H3 and the others) side by side for the two versions.
    Needs results/tables and results_2021/tables, i.e. make_figures.py run for both folders."""
    fa, fb = (os.path.join(r, "tables", f"comparisons_{tag}.csv") for r in (R_DEFAULT, R_2021))
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return pd.DataFrame()
    key = ["hypothesis", "comparison", "a", "b"]
    keep = ["diff", "seed_lo", "seed_hi", "cross_lo", "cross_hi"]
    a, b = pd.read_csv(fa)[key + keep], pd.read_csv(fb)[key + keep]
    m = a.merge(b, on=key, suffixes=("_default", "_2021"), how="inner")
    m["same_sign"] = np.sign(m.diff_default.round(4)) == np.sign(m.diff_2021.round(4))
    m["interval_excludes_0_default"] = (m.seed_lo_default > 0) | (m.seed_hi_default < 0)
    m["interval_excludes_0_2021"] = (m.seed_lo_2021 > 0) | (m.seed_hi_2021 < 0)
    return m


# ----------------------------------------------------------------------------- figure
def _band(ax, x, ys, color, marker, ls, label, rng):
    ys = np.asarray(ys, dtype=float)
    idx = rng.integers(0, len(ys), (mf.B, len(ys))); lo, hi = np.percentile(ys[idx].mean(axis=1), [2.5, 97.5], axis=0)
    for y in ys:
        ax.plot(x, y, color=color, lw=0.4, alpha=0.3)
    ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0)
    return ax.plot(x, ys.mean(axis=0), color=color, marker=marker, ls=ls, ms=3.5, markevery=max(1, len(x) // 12), label=label)[0]


def fig_reproduction(orig, folder, rng):
    """Test success during training on the 2021 files: authors' code and ours. Thin lines: single seeds.
    Thick line: mean of 5 seeds. Band: 95% bootstrap interval of the mean over seeds. No smoothing.
    The authors' code tests 20 episodes after every epoch; ours tests 20 (NeedleReach) or 30 (NeedlePick)
    fixed-seed episodes at the steps shown."""
    if "needlereach_her" not in orig and "needlepick_herdemo" not in orig:
        print("  figure fig_reproduction: no runs of the authors' code found, skipped"); return
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", sharey=True)
    hs = {}

    def orig_line(ax, prefix, color, marker, ls, label):
        if prefix in orig:
            x = orig[prefix][0].epoch.to_numpy() * STEPS_PER_EPOCH
            hs[label] = _band(ax, x, 100 * np.stack([d.success.to_numpy() for d in orig[prefix]]), color, marker, ls, label, rng)

    def our_line(ax, root, sub, cond, color, marker, ls, label):
        c = our_curves(root, sub, cond)
        if c is not None:
            hs[label] = _band(ax, c[0].env_steps.to_numpy(), 100 * np.stack([d.success_rate.to_numpy() for d in c]), color, marker, ls, label, rng)

    ax = axs[0]
    orig_line(ax, "needlereach_her", C_ORIG, "X", "-.", "Authors' code (Baselines)")
    our_line(ax, R_2021, "", "ddpg_clean", C_OURS, "o", "-", "Our code (Stable-Baselines3)")
    ax.set(xlabel="Environment steps", ylabel="Test success rate (%)", ylim=(-4, 104), title="NeedleReach, DDPG + HER")
    ax = axs[1]
    orig_line(ax, "needlepick_herdemo", C_ORIG, "X", "-.", "Authors' code (Baselines)")
    orig_line(ax, "needlepick_herdemo_batch1024", C_ORIG2, "v", ":", "Authors' code, batch 1024 forced")
    our_line(ax, R_2021, "needlepick", "ddpg_herdemo", C_OURS2, "s", "--", "Our code, first version (normalisation defect)")
    our_line(ax, R_2021, "needlepick_sharednorm", "ddpg_herdemo", C_OURS, "o", "-", "Our code (Stable-Baselines3)")
    hs["Paper, Fig. 5 at 50 epochs (about 55%, read by eye)"] = ax.plot([50 * STEPS_PER_EPOCH], [100 * mf.PAPER_FIG5_AT_50_EPOCHS], ls="none", marker="*", ms=9, mfc="white", mec="black")[0]
    hs["Paper, Table III (81.3%)"] = ax.axhline(100 * mf.PAPER_TABLE3, color="black", ls=(0, (1, 1)), lw=0.9)
    ax.set(xlabel="Environment steps", title="NeedlePick, DDPG + HER + demonstrations")
    for ax, s in zip(axs, "ab"):
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k"); ax.margins(x=0.03); mf.letter(ax, s)
    fig.legend(handles=list(hs.values()), labels=list(hs.keys()), loc="outside lower center", ncols=2)
    mf.save(fig, folder, "fig_reproduction")


# ----------------------------------------------------------------------------- main
def main():
    tabs, figs = os.path.join(R_DEFAULT, "tables"), os.path.join(R_DEFAULT, "figures")
    os.makedirs(tabs, exist_ok=True)
    mf.style()

    def write(df, name):
        if len(df):
            df.to_csv(os.path.join(tabs, name), index=False, float_format="%.4f"); print("  table:", name, f"({len(df)} rows)")
        else:
            print("  table:", name, "skipped (input files not there yet)")

    print("authors' original code:")
    orig = load_original()
    per_seed, summary = original_tables(orig, np.random.default_rng(50))
    write(per_seed, "original_code_runs.csv"); write(summary, "original_code_summary.csv")
    print("reproduction (paper, authors' code, ours):")
    write(reproduction_table(summary, np.random.default_rng(51)), "reproduction_table.csv")
    write(reproduction_differences(orig, np.random.default_rng(52)), "reproduction_differences.csv")
    fig_reproduction(orig, figs, np.random.default_rng(53))
    print("the two versions of the SurRoL files, NeedleReach:")
    for tag, folder, seed in (("planned", "eval", 60), ("confirm", "eval_confirm", 61)):
        write(version_table(folder, np.random.default_rng(seed)), f"version_success_{tag}.csv")
        write(version_hypotheses(tag), f"version_comparisons_{tag}.csv")
    print("done. Tables in", tabs, "and figure in", figs)


if __name__ == "__main__":
    main()
