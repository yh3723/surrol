"""
make_figures.py - turns the logged result files into the tables and figures of the paper.

It only READS the CSV files written by experiment.py and writes
    results/tables/*.csv    (every number quoted in the paper)
    results/figures/*.pdf and *.png
Nothing here trains or tests a policy, and no number is typed in by hand.

Run:   python make_figures.py                (uses ./results)
       python make_figures.py --results DIR  (another results folder)

Test sets
    planned : results/eval/          50 episodes per setting, fixed before any result was seen
    confirm : results/eval_confirm/  200 new episodes per setting, added 26 Dec after the planned results were seen
    axes    : results/eval_axes/     errors on the table plane only or on height only (exploratory, added 26 Dec)
    traces  : results/traces/        tip position at every step (illustration only)
    NeedlePick (second task, added 27 Dec): results/needlepick/train, eval and eval_axes
    NeedlePick with the corrected goal normalisation (added 29 Dec): results/needlepick_sharednorm/, same layout;
                 its tables and figures start with needlepick_corrected. The first runs stay as they are.
    Comparisons between the two simulator versions and with the authors' code: make_comparison.py

Uncertainty
    One training run (seed) is one sample. All policies are tested on the SAME episodes, so
    a percentile bootstrap over seeds alone leaves out the luck of which episodes were drawn.
    Every interval is therefore given twice:
      seed    : resample the seeds (10,000 times), episodes fixed
      crossed : resample the seeds AND the episodes (the same resampled episodes for every policy)
    The crossed interval is the one to quote; the seed interval shows how much it matters.
    When two settings of the SAME trained policies are compared (for example jitter against no error, or a
    filter against no filter), the seeds are resampled in pairs, so each policy is compared with itself.
    Policies from different training conditions are resampled independently. (Pairing added 27 Dec.)
    Probability of improvement: the share of pairs of runs, one from each side, that the first side wins;
    a tie counts as half a win (Lecture 8, Section 5.8; Agarwal et al., 2021).
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

B = 10_000                     # bootstrap resamples
TOL_MM = 5.0                   # success tolerance of NeedleReach (0.5 cm in the paper)
SIGMAS = [1.0, 2.0, 3.0, 5.0, 8.0]
SEEDS = [0, 1, 2, 3, 4]
GAMMA = 0.98

# controller -> (label, colour, marker, line style).  Each one differs in colour AND marker AND dash,
# so the figures still read in greyscale.
STYLE = {
    "td3_clean":     ("TD3, trained without error",        "#0072B2", "o", "-"),
    "ddpg_clean":    ("DDPG, trained without error",       "#D55E00", "s", "-"),
    "td3_jit2":      ("TD3, trained with 2 mm jitter",     "#009E73", "D", "-"),
    "td3_jit5":      ("TD3, trained with 5 mm jitter",     "#AA4499", "v", "-"),
    "td3_clean_avg": ("TD3 without error + running mean",  "#0072B2", "^", "--"),
    "scripted":      ("Scripted controller",               "#6B6B6B", "X", "-."),
    "td3_1critic":   ("TD3 with one critic, no error",     "#806000", "P", ":"),
    "td3_delay1":    ("TD3, actor updated every step",     "#806000", "P", ":"),
    "td3_notargetnoise": ("TD3 without target noise",      "#806000", "P", ":"),
    "ddpg_nocap":    ("DDPG without the cap on the target", "#806000", "P", ":"),
    # NeedlePick controllers
    "policy":        ("DDPG + HER + demonstrations",       "#0072B2", "o", "-"),
    "policy_mean":   ("  with running mean",               "#D55E00", "s", "--"),
    "policy_ema":    ("  with exponential average",        "#009E73", "D", "--"),
}
EXTRA = ["td3_1critic"]        # ablation added 27 Dec; used when its files exist
VALUE_ABL = ["td3_notargetnoise", "td3_delay1", "ddpg_nocap"]   # ablations added 28 Dec, tested without error only (eval_values/)
PARENT = {"td3_1critic": "td3_clean", "td3_notargetnoise": "td3_clean", "td3_delay1": "td3_clean", "ddpg_nocap": "ddpg_clean"}
VALUE_ORDER = ["ddpg_clean", "ddpg_nocap", "td3_clean", "td3_1critic", "td3_delay1", "td3_notargetnoise"]
NP_SIGMAS = [0.5, 1.0, 2.0, 3.0, 5.0]
NP_GROUPS = ["policy", "policy_mean", "policy_ema", "scripted"]
PAPER_TABLE3 = 0.813           # Xu et al. (2021), Table III: NeedlePick, trained and tested with physical interaction
PAPER_FIG5_AT_50_EPOCHS = 0.55  # Xu et al. (2021), Fig. 5: NeedlePick, HER + demonstrations, read by eye from the figure
PAPER_FIG5_GAUZE = 0.78         # Xu et al. (2021), Fig. 5: GauzeRetrieve, HER + demonstrations at 50 epochs, read by eye
LIFT_MM = 5.0                  # the needle counts as lifted when it has risen more than this above its start
XLABEL = "Target error, SD per axis (mm)"
SHORT = {"td3_clean": "TD3\nno error", "ddpg_clean": "DDPG\nno error", "td3_jit2": "TD3\n2 mm jitter", "td3_jit5": "TD3\n5 mm jitter",
         "td3_1critic": "TD3\none critic", "td3_delay1": "TD3\nno delay", "td3_notargetnoise": "TD3\nno target\nnoise",
         "ddpg_nocap": "DDPG\nno cap"}
LEARNED = ["td3_clean", "ddpg_clean", "td3_jit2", "td3_jit5"]
GROUPS = LEARNED + ["td3_clean_avg", "scripted"]


# ----------------------------------------------------------------------------- loading
def load_set(folder):
    """{controller group: DataFrame with a 'seed' column} for one test folder (empty dict if absent)."""
    out = {}
    for g in GROUPS + EXTRA:
        files = [os.path.join(folder, "scripted.csv")] if g == "scripted" else \
                [os.path.join(folder, f"{g}_seed{k}.csv") for k in SEEDS]
        frames = []
        for k, f in enumerate(files):
            if os.path.exists(f):
                d = pd.read_csv(f); d["seed"] = k; frames.append(d)
        if frames and (g == "scripted" or len(frames) == len(SEEDS)):
            out[g] = pd.concat(frames, ignore_index=True)
    f = os.path.join(folder, "random.csv")
    if os.path.exists(f):
        out["random"] = pd.read_csv(f).assign(seed=0)
    return out


def matrix(df, noise_type, sigma, col="success"):
    """seeds x episodes array of one column for one error setting."""
    d = df[(df.noise_type == noise_type) & (np.isclose(df.sigma_mm, sigma))]
    if d.empty:
        return None
    m = d.pivot(index="seed", columns="episode", values=col).sort_index(axis=0).sort_index(axis=1)
    return m.to_numpy(dtype=float)


# ----------------------------------------------------------------------------- statistics
def boot_seed(m, rng):
    """95% interval of the mean, resampling seeds only."""
    per_seed = m.mean(axis=1)
    if len(per_seed) == 1:
        return np.nan, np.nan
    idx = rng.integers(0, len(per_seed), (B, len(per_seed)))
    return tuple(np.percentile(per_seed[idx].mean(axis=1), [2.5, 97.5]))


def _resampled_means(m, si, ei):
    out = np.empty(len(si))
    for a in range(0, len(si), 500):                     # in blocks, to keep memory small
        out[a:a + 500] = m[si[a:a + 500, :, None], ei[a:a + 500, None, :]].mean(axis=(1, 2))
    return out


def boot_crossed(m, rng):
    """95% interval of the mean, resampling seeds and episodes."""
    S, E = m.shape
    si = rng.integers(0, S, (B, S)); ei = rng.integers(0, E, (B, E))
    return tuple(np.percentile(_resampled_means(m, si, ei), [2.5, 97.5]))


def diff_stats(a, b, rng, paired=False):
    """a minus b (seeds x episodes each, same episodes): mean difference with both intervals
    and the probability of improvement P(a run of A beats a run of B), ties counted as one half.
    paired=True: a and b are the same trained policies under two settings, so seeds are resampled together."""
    Sa, E = a.shape; Sb = b.shape[0]
    pa, pb = a.mean(axis=1), b.mean(axis=1)
    ia = rng.integers(0, Sa, (B, Sa)); ei = rng.integers(0, E, (B, E))
    ib = ia if paired and Sa == Sb else rng.integers(0, Sb, (B, Sb))
    seed_d = pa[ia].mean(axis=1) - pb[ib].mean(axis=1)
    cross_d = _resampled_means(a, ia, ei) - _resampled_means(b, ib, ei)

    def poi(x, y):
        return (x[..., :, None] > y[..., None, :]).mean(axis=(-1, -2)) + 0.5 * (x[..., :, None] == y[..., None, :]).mean(axis=(-1, -2))
    p = float(poi(pa, pb)); p_ci = np.percentile(poi(pa[ia], pb[ib]), [2.5, 97.5])
    return dict(paired=bool(paired and Sa == Sb), diff=pa.mean() - pb.mean(),
                seed_lo=np.percentile(seed_d, 2.5), seed_hi=np.percentile(seed_d, 97.5),
                cross_lo=np.percentile(cross_d, 2.5), cross_hi=np.percentile(cross_d, 97.5),
                prob_improve=p, prob_lo=p_ci[0], prob_hi=p_ci[1])


def planned_adjusted(data, comp, rng, alpha=0.05):
    """The comparisons that belong to the hypotheses written before the experiments (labels starting with H) form
    one family. For each, the 95% seed interval is repeated and an interval adjusted for the size of the family is
    added (Bonferroni: level 1 - alpha/k, percentile bootstrap over seeds with the same resampling rule as
    diff_stats). With 5 seeds the adjusted interval is close to the range that resampling can produce at all.
    All other comparisons in the tables are exploratory and are not adjusted."""
    fam = comp[comp.hypothesis.astype(str).str.match(r"^H\d")]
    k, rows = len(fam), []
    lo_p, hi_p = 100 * alpha / (2 * k), 100 * (1 - alpha / (2 * k))
    for _, r in fam.iterrows():
        (ga, sa_), (gb, sb_) = (x.split(" | ") for x in (r.a, r.b))
        (ta, sa), (tb, sb) = ((v.split()[0], float(v.split()[1])) for v in (sa_, sb_))
        a, b = matrix(data[ga], ta, sa), matrix(data[gb], tb, sb)
        pa, pb = a.mean(axis=1), b.mean(axis=1)
        ia = rng.integers(0, len(pa), (B, len(pa)))
        ib = ia if r.paired and len(pa) == len(pb) else rng.integers(0, len(pb), (B, len(pb)))
        d = pa[ia].mean(axis=1) - pb[ib].mean(axis=1)
        lo, hi = np.percentile(d, [lo_p, hi_p])
        rows.append(dict(hypothesis=r.hypothesis, comparison=r.comparison, paired=r.paired, diff=r["diff"], seed_lo=r.seed_lo, seed_hi=r.seed_hi,
                         family_size=k, adjusted_level=1 - alpha / k, adj_lo=lo, adj_hi=hi,
                         excludes_0_at_95=bool(r.seed_lo > 0 or r.seed_hi < 0), excludes_0_adjusted=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def iqm(x):
    """Interquartile mean: the mean after dropping the lowest and highest quarter."""
    x = np.sort(np.asarray(x, dtype=float)); k = int(0.25 * len(x))
    return float(x[k:len(x) - k].mean())


def predicted_offset_success(sigma, dims=3):
    """Share of Gaussian offsets shorter than the tolerance: what a controller that goes exactly
    to the target it is shown would score under a per-episode offset."""
    if sigma <= 0:
        return 1.0
    r = TOL_MM / sigma                                   # the tolerance in units of the standard deviation
    if dims == 2:                                        # length of a 2-D Gaussian error: Rayleigh distribution
        return 1.0 - math.exp(-r * r / 2)
    return math.erf(r / math.sqrt(2)) - math.sqrt(2 / math.pi) * r * math.exp(-r * r / 2)   # 3-D: Maxwell distribution


# ----------------------------------------------------------------------------- tables
def settings_of(data):
    return [("none", 0.0)] + [(t, s) for t in ("jitter", "offset") for s in SIGMAS]


def success_table(data, rng):
    rows = []
    for g in GROUPS + EXTRA:
        if g not in data:
            continue
        for t, s in settings_of(data):
            m = matrix(data[g], t, s)
            if m is None:
                continue
            per_seed = m.mean(axis=1)
            sl, sh = boot_seed(m, rng); cl, ch = boot_crossed(m, rng)
            dist = matrix(data[g], t, s, "final_dist_mm")
            rows.append(dict(controller=g, noise_type=t, sigma_mm=s, n_seeds=m.shape[0], n_episodes=m.shape[1],
                             success_mean=per_seed.mean(), success_median=np.median(per_seed), success_iqm=iqm(per_seed),
                             seed_min=per_seed.min(), seed_max=per_seed.max(),
                             ci_seed_lo=sl, ci_seed_hi=sh, ci_crossed_lo=cl, ci_crossed_hi=ch,
                             final_dist_mm_mean=dist.mean(), final_dist_mm_median=np.median(dist),
                             per_seed=" ".join(f"{v:.3f}" for v in per_seed)))
    if "random" in data:
        d = data["random"]
        rows.append(dict(controller="random", noise_type="none", sigma_mm=0.0, n_seeds=1, n_episodes=len(d),
                         success_mean=d.success.mean(), final_dist_mm_mean=d.final_dist_mm.mean(),
                         final_dist_mm_median=d.final_dist_mm.median()))
    return pd.DataFrame(rows)


def comparison_table(data, rng):
    """Every comparison used for a hypothesis, as 'A minus B' in success (fraction of episodes)."""
    rows = []

    same_policies = {"td3_clean_avg": "td3_clean"}      # the filter runs on the td3_clean policies

    def add(name, hyp, ga, ta, sa, gb, tb, sb):
        if ga not in data or gb not in data:
            return
        a, b = matrix(data[ga], ta, sa), matrix(data[gb], tb, sb)
        if a is None or b is None:
            return
        paired = same_policies.get(ga, ga) == same_policies.get(gb, gb) and ga != "scripted"
        rows.append(dict(hypothesis=hyp, comparison=name, a=f"{ga} | {ta} {sa:g} mm", b=f"{gb} | {tb} {sb:g} mm",
                         **diff_stats(a, b, rng, paired)))

    add("clean TD3: jitter 5 mm minus no error", "H1", "td3_clean", "jitter", 5.0, "td3_clean", "none", 0.0)
    for s in SIGMAS:
        add(f"clean TD3: offset minus jitter at {s:g} mm", "H2", "td3_clean", "offset", s, "td3_clean", "jitter", s)
    for g in ("td3_jit2", "td3_jit5"):
        add(f"{g} minus clean TD3, no error", "H3 cost", g, "none", 0.0, "td3_clean", "none", 0.0)
        for t in ("jitter", "offset"):
            for s in SIGMAS:
                add(f"{g} minus clean TD3, {t} {s:g} mm", f"H3 {t}", g, t, s, "td3_clean", t, s)
    for t in ("jitter", "offset"):
        for s in SIGMAS:
            add(f"running mean minus none (clean TD3), {t} {s:g} mm", "filter", "td3_clean_avg", t, s, "td3_clean", t, s)
            add(f"DDPG minus TD3 (both clean), {t} {s:g} mm", "ablation", "ddpg_clean", t, s, "td3_clean", t, s)
            add(f"clean TD3 minus scripted, {t} {s:g} mm", "baseline", "td3_clean", t, s, "scripted", t, s)
    add("TD3 with one critic minus TD3 (two critics), no error", "ablation: one critic", "td3_1critic", "none", 0.0, "td3_clean", "none", 0.0)
    for t in ("jitter", "offset"):
        for s in SIGMAS:
            add(f"TD3 with one critic minus TD3 (two critics), {t} {s:g} mm", "ablation: one critic", "td3_1critic", t, s, "td3_clean", t, s)
    return pd.DataFrame(rows)


def training_table(root):
    rows = []
    for c in LEARNED + EXTRA:
        for k in SEEDS:
            f = os.path.join(root, "train", c, f"seed{k}", "final.json")
            if os.path.exists(f):
                j = json.load(open(f))
                rows.append(dict(condition=c, seed=k, steps=j["steps"], train_minutes=j["train_minutes"],
                                 final_curve_success=j["final_curve_success"], final_curve_dist_mm=j["final_curve_dist_mm"]))
    return pd.DataFrame(rows)


def load_groups(folder, groups):
    """{group: DataFrame with a 'seed' column}; a group is used only when the files of all seeds exist."""
    out = {}
    for g in groups:
        files = [os.path.join(folder, f"{g}_seed{k}.csv") for k in SEEDS]
        if all(os.path.exists(f) for f in files):
            out[g] = pd.concat([pd.read_csv(f).assign(seed=k) for k, f in enumerate(files)], ignore_index=True)
    return out


ADD_REF = ["td3_clean", "ddpg_clean", "td3_1critic", "td3_jit2", "td3_jit5", "td3_clean_avg"]      # from eval_confirm/
ADD_NEW = ["td3_delay1", "td3_notargetnoise", "ddpg_jit2", "ddpg_jit5", "td3_off2", "td3_off5", "td3_clean_100k",
           "td3_jit5_avg", "ddpg_clean_avg"]                                                       # from eval_additions/
ADD_LABEL = {"td3_clean": "TD3", "ddpg_clean": "DDPG", "td3_1critic": "TD3 with one critic", "td3_delay1": "TD3 without the delay",
             "td3_notargetnoise": "TD3 without target noise", "td3_jit2": "TD3 trained with 2 mm jitter",
             "td3_jit5": "TD3 trained with 5 mm jitter", "td3_clean_avg": "TD3 + running mean",
             "ddpg_jit2": "DDPG trained with 2 mm jitter", "ddpg_jit5": "DDPG trained with 5 mm jitter",
             "td3_off2": "TD3 trained with 2 mm offset", "td3_off5": "TD3 trained with 5 mm offset",
             "td3_clean_100k": "TD3 trained for 100,000 steps", "td3_jit5_avg": "TD3 trained with 5 mm jitter + running mean",
             "ddpg_clean_avg": "DDPG + running mean"}
# question -> list of (A, B, paired): success of A minus success of B. paired = the same trained policies in A and B.
ADD_COMPARISONS = {
    "TD3 ablation: one change removed, against TD3": [("td3_1critic", "td3_clean", False), ("td3_delay1", "td3_clean", False),
                                                      ("td3_notargetnoise", "td3_clean", False), ("ddpg_clean", "td3_clean", False)],
    "TD3 ablation: one change removed, against DDPG": [("td3_1critic", "ddpg_clean", False), ("td3_delay1", "ddpg_clean", False),
                                                       ("td3_notargetnoise", "ddpg_clean", False)],
    "training with jitter, DDPG": [("ddpg_jit2", "ddpg_clean", False), ("ddpg_jit5", "ddpg_clean", False)],
    "training with an offset, TD3": [("td3_off2", "td3_clean", False), ("td3_off5", "td3_clean", False),
                                     ("td3_off2", "td3_jit2", False), ("td3_off5", "td3_jit5", False)],
    "training twice as long": [("td3_clean_100k", "td3_clean", False)],
    "running-mean filter on other policies": [("td3_jit5_avg", "td3_jit5", True), ("ddpg_clean_avg", "ddpg_clean", True),
                                              ("td3_jit5_avg", "td3_clean_avg", False)],
}
ADD_FIGS = {   # figure name -> (groups, styles: colour, marker, dash)
    "fig_ablations": (["td3_clean", "td3_1critic", "td3_delay1", "td3_notargetnoise", "ddpg_clean"],
                      [("#0072B2", "o", "-"), ("#806000", "P", ":"), ("#009E73", "D", "--"), ("#AA4499", "v", "-."), ("#D55E00", "s", "-")]),
    "fig_training_noise": (["td3_clean", "td3_jit5", "td3_off5", "ddpg_clean", "ddpg_jit5"],
                           [("#0072B2", "o", "-"), ("#AA4499", "v", "-."), ("#009E73", "D", "--"), ("#D55E00", "s", "-"), ("#806000", "P", ":")]),
}


def additions(root, write, figs):
    """Exploratory tests added 29 Dec (command "additions" of experiment.py), all on the 200-episode confirmation test:
    each of TD3's three changes removed alone; training with jitter for DDPG; training with an offset; training
    twice as long; the running-mean filter on other policies. Groups whose files are not complete are left out."""
    data = load_groups(os.path.join(root, "eval_confirm"), ADD_REF)
    new = load_groups(os.path.join(root, "eval_additions"), ADD_NEW)
    if not new or "td3_clean" not in data:
        print("additions (29 Dec): not run yet, skipped"); return
    data.update(new)
    print("additions (29 Dec):", ", ".join(new))
    rng = np.random.default_rng(45)
    rows = []
    for g in ADD_REF + ADD_NEW:
        if g not in data:
            continue
        for t, s in settings_of(data):
            m = matrix(data[g], t, s)
            if m is None:
                continue
            per_seed = m.mean(axis=1); sl, sh = boot_seed(m, rng); cl, ch = boot_crossed(m, rng)
            rows.append(dict(controller=g, label=ADD_LABEL[g], source="eval_additions" if g in new else "eval_confirm", noise_type=t, sigma_mm=s,
                             n_seeds=m.shape[0], n_episodes=m.shape[1], success_mean=per_seed.mean(), success_sd=per_seed.std(ddof=1),
                             seed_min=per_seed.min(), seed_max=per_seed.max(), ci_seed_lo=sl, ci_seed_hi=sh, ci_crossed_lo=cl, ci_crossed_hi=ch,
                             per_seed=" ".join(f"{v:.3f}" for v in per_seed)))
    table = pd.DataFrame(rows)
    comp = []
    for question, pairs in ADD_COMPARISONS.items():
        for a, b, paired in pairs:
            if a not in data or b not in data:
                continue
            for t, s in settings_of(data):
                ma, mb = matrix(data[a], t, s), matrix(data[b], t, s)
                if ma is not None and mb is not None:
                    comp.append(dict(question=question, comparison=f"{ADD_LABEL[a]} minus {ADD_LABEL[b]}", a=a, b=b, noise_type=t, sigma_mm=s,
                                     **diff_stats(ma, mb, rng, paired)))
    write(table, "success_additions.csv"); write(pd.DataFrame(comp), "comparisons_additions.csv")
    for name, (groups, styles) in ADD_FIGS.items():
        groups_here = [g for g in groups if g in data]
        if not any(g in new for g in groups_here):
            continue
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", sharey=True)
        for ax, t in zip(axs, ("jitter", "offset")):
            hs = []
            for j, g in enumerate(groups_here):
                d = table[(table.controller == g) & (table.noise_type.isin(["none", t]))].sort_values("sigma_mm")
                col, mk, ls = styles[groups.index(g)]
                x = d.sigma_mm.to_numpy() + (j - (len(groups_here) - 1) / 2) * 0.09
                y = 100 * d.success_mean.to_numpy()
                err = np.vstack([y - 100 * d.ci_crossed_lo.to_numpy(), 100 * d.ci_crossed_hi.to_numpy() - y])
                hs.append(ax.errorbar(x, y, yerr=err, color=col, marker=mk, ls=ls, capsize=1.5, elinewidth=0.8, label=ADD_LABEL[g]))
            ax.set_xticks([0] + SIGMAS); ax.set_xticklabels(["0"] + [f"{s:g}" for s in SIGMAS])
            ax.set(ylim=(-4, 104), xlim=(-0.4, max(SIGMAS) + 0.4), xlabel=XLABEL)
            ax.yaxis.grid(True, color="#DDDDDD", lw=0.5); ax.set_axisbelow(True)
        axs[0].set(ylabel="Success rate (%)", title="Jitter: a new error at every step")
        axs[1].set(title="Offset: one error for the whole episode"); axs[1].tick_params(labelleft=False)
        for ax, s_ in zip(axs, "ab"):
            letter(ax, s_)
        fig.legend(handles=hs, loc="outside lower center", ncols=3)
        save(fig, figs, name)


def load_values(folder):
    """{ablation: DataFrame} for results/eval_values (no-error episodes only); a group is used when all seeds exist."""
    out = {}
    for g in VALUE_ABL:
        files = [os.path.join(folder, f"{g}_seed{k}.csv") for k in SEEDS]
        if all(os.path.exists(f) for f in files):
            out[g] = pd.concat([pd.read_csv(f).assign(seed=k) for k, f in enumerate(files)], ignore_index=True)
    return out


def value_ablation_table(vt, rng):
    """Per controller: mean over seeds of (critic's value - return obtained) and of success without error, with a 95%
    seed-bootstrap interval, and the difference from the parent method (different training runs, so not paired)."""
    rows = []
    per = {g: vt[vt.controller == g].sort_values("seed") for g in VALUE_ORDER if g in set(vt.controller)}
    for g, d in per.items():
        v = d.q_minus_return.to_numpy()
        lo, hi = np.percentile(v[rng.integers(0, len(v), (B, len(v)))].mean(axis=1), [2.5, 97.5])
        row = dict(controller=g, changed_from=PARENT.get(g, ""), n_seeds=len(v), q_minus_return_mean=v.mean(), ci_lo=lo, ci_hi=hi,
                   success_no_error=d.success.mean(), per_seed=" ".join(f"{x:.2f}" for x in v))
        p = PARENT.get(g)
        if p in per:
            w = per[p].q_minus_return.to_numpy()
            diff = v[rng.integers(0, len(v), (B, len(v)))].mean(axis=1) - w[rng.integers(0, len(w), (B, len(w)))].mean(axis=1)
            row.update(diff_from_parent=v.mean() - w.mean(), diff_ci_lo=np.percentile(diff, 2.5), diff_ci_hi=np.percentile(diff, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def value_table(data, groups=None):
    """Critic's value at the first step against the discounted return actually obtained (no error)."""
    rows = []
    for g in (groups or LEARNED + EXTRA):
        if g not in data or "q_start" not in data[g]:
            continue
        d = data[g][data[g].noise_type == "none"]
        for k, dk in d.groupby("seed"):
            rows.append(dict(controller=g, seed=k, n_episodes=len(dk), success=dk.success.mean(), q_start_mean=dk.q_start.mean(),
                             return_mean=dk.disc_return.mean(), q_minus_return=(dk.q_start - dk.disc_return).mean()))
    return pd.DataFrame(rows)


def axis_error_table(data):
    """Mean absolute final tip error on each axis (mm), per controller and setting."""
    rows = []
    for g in GROUPS:
        if g not in data or "err_x_mm" not in data[g]:
            continue
        for (t, s), d in data[g].groupby(["noise_type", "sigma_mm"]):
            rows.append(dict(controller=g, noise_type=t, sigma_mm=s, abs_err_x_mm=d.err_x_mm.abs().mean(),
                             abs_err_y_mm=d.err_y_mm.abs().mean(), abs_err_z_mm=d.err_z_mm.abs().mean(),
                             success=d.success.mean()))
    return pd.DataFrame(rows)


def axes_table(axes, rng):
    rows = []
    for g in ("td3_clean", "td3_jit2", "td3_jit5", "scripted"):
        if g not in axes:
            continue
        for (t, s), _ in axes[g].groupby(["noise_type", "sigma_mm"]):
            m = matrix(axes[g], t, s)
            sl, sh = boot_seed(m, rng); cl, ch = boot_crossed(m, rng)
            rows.append(dict(controller=g, noise_type=t, sigma_mm=s, n_seeds=m.shape[0], n_episodes=m.shape[1],
                             success_mean=m.mean(axis=1).mean(), ci_seed_lo=sl, ci_seed_hi=sh, ci_crossed_lo=cl, ci_crossed_hi=ch,
                             per_seed=" ".join(f"{v:.3f}" for v in m.mean(axis=1))))
    comp = []
    for g in ("td3_jit2", "td3_jit5"):
        if g in axes and "td3_clean" in axes:
            for (t, s), _ in axes[g].groupby(["noise_type", "sigma_mm"]):
                comp.append(dict(comparison=f"{g} minus clean TD3", noise_type=t, sigma_mm=s,
                                 **diff_stats(matrix(axes[g], t, s), matrix(axes["td3_clean"], t, s), rng)))
    for g in ("td3_clean", "td3_jit2", "td3_jit5"):      # height-only against plane-only, same policies
        if g in axes:
            for base in ("jitter", "offset"):
                for s in sorted(axes[g].sigma_mm.unique()):
                    comp.append(dict(comparison=f"{g}: height only minus table plane only", noise_type=base, sigma_mm=s,
                                     **diff_stats(matrix(axes[g], base + "_z", s), matrix(axes[g], base + "_xy", s), rng, paired=True)))
    return pd.DataFrame(rows), pd.DataFrame(comp)


# ----------------------------------------------------------------------------- figures
def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 1.3, "lines.markersize": 4.5,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "sans-serif", "axes.grid": False,
    })


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"))
    plt.close(fig)
    print("  figure:", name)


def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def fig_learning_curves(root, planned, folder, rng):
    """Success and final distance during training. Thin lines: single seeds. Thick line: mean of 5 seeds.
    Band: 95% bootstrap interval of the mean over seeds. No smoothing."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    handles = []
    for c in LEARNED:
        curves = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "train", c, "seed*", "learning_curve.csv")))]
        if len(curves) != len(SEEDS):
            continue
        label, col, mk, ls = STYLE[c]
        x = curves[0].env_steps.to_numpy()
        for ax, column, scale in ((axs[0], "success_rate", 100.0), (axs[1], "mean_final_dist_mm", 1.0)):
            ys = np.stack([d[column].to_numpy() for d in curves]) * scale
            idx = rng.integers(0, len(ys), (B, len(ys)))
            lo, hi = np.percentile(ys[idx].mean(axis=1), [2.5, 97.5], axis=0)
            for y in ys:
                ax.plot(x, y, color=col, lw=0.5, alpha=0.35)
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            h, = ax.plot(x, ys.mean(axis=0), color=col, marker=mk, ls=ls, label=label)
        handles.append(h)
    if "scripted" in planned:
        d = planned["scripted"][planned["scripted"].noise_type == "none"]
        handles.append(axs[0].axhline(100 * d.success.mean(), color=STYLE["scripted"][1], ls="-.", lw=1, label="Scripted controller"))
        axs[1].axhline(d.final_dist_mm.mean(), color=STYLE["scripted"][1], ls="-.", lw=1)
    if "random" in planned:
        handles.append(axs[0].axhline(100 * planned["random"].success.mean(), color="#6B6B6B", ls=":", lw=1, label="Random actions"))
        axs[1].axhline(planned["random"].final_dist_mm.mean(), color="#6B6B6B", ls=":", lw=1)
    handles.append(axs[1].axhline(TOL_MM, color="black", ls=(0, (1, 1)), lw=0.8, label="Success tolerance (5 mm)"))
    axs[0].set(xlabel="Environment steps", ylabel="Success rate (%)", ylim=(-4, 104), title="Success, 5 seeds per curve")
    axs[1].set(xlabel="Environment steps", ylabel="Distance (mm)", yscale="log", title="Final distance from tip to target")
    axs[1].set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100]); axs[1].set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"]); axs[1].minorticks_off()
    for ax, s in zip(axs, "ab"):
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k"); ax.margins(x=0.03); letter(ax, s)
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    save(fig, folder, "fig_learning_curves")


def _robust_panel(ax, table, data, noise_type, groups, rng_note=None):
    hs = []
    for j, g in enumerate(groups):
        t = table[(table.controller == g) & (table.noise_type.isin(["none", noise_type]))].sort_values("sigma_mm")
        if t.empty:
            continue
        label, col, mk, ls = STYLE[g]
        x = t.sigma_mm.to_numpy() + (j - (len(groups) - 1) / 2) * 0.09      # small shift so bars do not hide each other
        y = 100 * t.success_mean.to_numpy()
        err = np.vstack([y - 100 * t.ci_crossed_lo.to_numpy(), 100 * t.ci_crossed_hi.to_numpy() - y])
        h = ax.errorbar(x, y, yerr=err, color=col, marker=mk, ls=ls, capsize=1.5, elinewidth=0.8,
                        mfc="white" if g == "td3_clean_avg" else col, label=label)
        hs.append(h)
    ax.set_xticks([0] + SIGMAS); ax.set_xticklabels(["0"] + [f"{s:g}" for s in SIGMAS])
    ax.set(ylim=(-4, 104), xlim=(-0.4, max(SIGMAS) + 0.4), xlabel=XLABEL)
    ax.yaxis.grid(True, color="#DDDDDD", lw=0.5); ax.set_axisbelow(True)
    return hs


def fig_robustness(table, data, folder, tag, groups, name):
    """Success against the size of the error. Points: mean over 5 seeds (scripted: one controller).
    Bars: 95% bootstrap interval, seeds and episodes resampled."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", sharey=True)
    hs = _robust_panel(axs[0], table, data, "jitter", groups)
    _robust_panel(axs[1], table, data, "offset", groups)
    xs = np.linspace(0.05, max(SIGMAS) + 0.3, 300)
    hp, = axs[1].plot(xs, [100 * predicted_offset_success(s) for s in xs], color="black", ls=(0, (1, 1)), lw=0.9,
                      label="Share of offsets shorter than 5 mm")
    axs[0].set(ylabel="Success rate (%)", title="Jitter: a new error at every step")
    axs[1].set(title="Offset: one error for the whole episode"); axs[1].tick_params(labelleft=False)
    for ax, s in zip(axs, "ab"):
        letter(ax, s)
    fig.legend(handles=hs + [hp], loc="outside lower center", ncols=3)
    save(fig, folder, f"{name}_{tag}")


def fig_noise_training(comp, folder, tag):
    """H3: success of the noise-trained policies minus the clean policy, in percentage points."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained", sharey=True)
    hs = []
    for ax, t in zip(axs, ("jitter", "offset")):
        for j, g in enumerate(("td3_jit2", "td3_jit5")):
            rows = [comp[comp.comparison == f"{g} minus clean TD3, no error"]] + \
                   [comp[comp.comparison == f"{g} minus clean TD3, {t} {s:g} mm"] for s in SIGMAS]
            d = pd.concat(rows)
            if len(d) != len(SIGMAS) + 1:
                continue
            label, col, mk, ls = STYLE[g]
            x = np.array([0.0] + SIGMAS) + (j - 0.5) * 0.12; y = 100 * d["diff"].to_numpy()
            h = ax.errorbar(x, y, yerr=np.vstack([y - 100 * d.cross_lo.to_numpy(), 100 * d.cross_hi.to_numpy() - y]),
                            color=col, marker=mk, ls=ls, capsize=1.5, elinewidth=0.8, label=label)
            if t == "jitter":
                hs.append(h)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks([0] + SIGMAS); ax.set_xticklabels(["0"] + [f"{s:g}" for s in SIGMAS]); ax.set(xlim=(-0.4, max(SIGMAS) + 0.4), xlabel=XLABEL)
        ax.yaxis.grid(True, color="#DDDDDD", lw=0.5); ax.set_axisbelow(True)
    axs[0].set(ylabel="Change in success rate\n(percentage points)", title="Tested with jitter")
    axs[1].set(title="Tested with offset"); axs[1].tick_params(labelleft=False)
    for ax, s in zip(axs, "ab"):
        letter(ax, s)
    fig.legend(handles=hs, loc="outside lower center", ncols=2)
    save(fig, folder, f"fig_noise_training_{tag}")


def fig_axes(tab, folder):
    """Errors on the table plane only (x, y) or on height only (z)."""
    kinds = [("jitter_xy", "Jitter, table plane"), ("jitter_z", "Jitter, height"),
             ("offset_xy", "Offset, table plane"), ("offset_z", "Offset, height")]
    groups = [g for g in ("td3_clean", "td3_jit2", "td3_jit5", "scripted") if g in set(tab.controller)]
    sig = sorted(tab.sigma_mm.unique())
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), layout="constrained", sharey=True)
    hs = []
    for ax, (kind, title) in zip(axs, kinds):
        for j, g in enumerate(groups):
            d = tab[(tab.controller == g) & (tab.noise_type == kind)].sort_values("sigma_mm")
            label, col, mk, ls = STYLE[g]
            x = np.arange(len(d)) + (j - (len(groups) - 1) / 2) * 0.13; y = 100 * d.success_mean.to_numpy()
            h = ax.errorbar(x, y, yerr=np.vstack([y - 100 * d.ci_crossed_lo.to_numpy(), 100 * d.ci_crossed_hi.to_numpy() - y]),
                            color=col, marker=mk, ls="none", capsize=1.5, elinewidth=0.8, label=label)
            if ax is axs[0]:
                hs.append(h)
        ax.set_xticks(range(len(sig))); ax.set_xticklabels([f"{s:g}" for s in sig]); ax.set(xlim=(-0.5, len(sig) - 0.5), ylim=(-4, 104), title=title, xlabel="Error SD (mm)")
        ax.yaxis.grid(True, color="#DDDDDD", lw=0.5); ax.set_axisbelow(True)
        if ax is not axs[0]:
            ax.tick_params(labelleft=False)
    axs[0].set(ylabel="Success rate (%)")
    fig.legend(handles=hs, loc="outside lower center", ncols=2)
    save(fig, folder, "fig_axes")


def fig_traces(root, folder):
    """Distance from the tool tip to the true target at every step (3 episodes per controller)."""
    files = {g: os.path.join(root, "traces", "steps", f"{f}.csv") for g, f in
             (("scripted", "scripted"), ("td3_clean", "td3_clean_seed0"), ("td3_clean_avg", "td3_clean_avg_seed0"), ("td3_jit5", "td3_jit5_seed0"))}
    files = {g: f for g, f in files.items() if os.path.exists(f)}
    if not files:
        return
    panels = [("none", 0.0, "No error"), ("jitter", 5.0, "Jitter, 5 mm"), ("offset", 5.0, "Offset, 5 mm")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained", sharey=True)
    hs = {}
    for ax, (t, s, title) in zip(axs, panels):
        for g, f in files.items():
            d = pd.read_csv(f); d = d[(d.noise_type == t) & np.isclose(d.sigma_mm, s)]
            label, col, mk, ls = STYLE[g]
            for ep, de in d.groupby("episode"):
                dist = np.sqrt((de.tip_x_mm - de.goal_x_mm) ** 2 + (de.tip_y_mm - de.goal_y_mm) ** 2 + (de.tip_z_mm - de.goal_z_mm) ** 2)
                hs[g], = ax.plot(de.step, dist, color=col, ls=ls, lw=0.9, alpha=0.85, label=label)
        ht = ax.axhline(TOL_MM, color="black", ls=(0, (1, 1)), lw=0.8, label="Success tolerance (5 mm)")
        ax.set(yscale="log", title=title, xlabel="Step in the episode")
        if ax is not axs[0]:
            ax.tick_params(labelleft=False)
    axs[0].set(ylabel="Distance from tip\nto true target (mm)")
    axs[0].set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100]); axs[0].set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"]); axs[0].minorticks_off()
    fig.legend(handles=list(hs.values()) + [ht], loc="outside lower center", ncols=3)
    save(fig, folder, "fig_traces")


def fig_values(vt, folder, groups=None, name="fig_value_estimates", width=3.5):
    """Critic's estimate at the first step against the discounted return obtained, one point per seed."""
    groups = [g for g in (groups or LEARNED + EXTRA) if g in set(vt.controller)]
    fig, ax = plt.subplots(figsize=(width, 2.7), layout="constrained")
    for i, g in enumerate(groups):
        d = vt[vt.controller == g].sort_values("seed"); label, col, mk, ls = STYLE[g]
        x = i + np.linspace(-0.16, 0.16, len(d))
        ax.plot(x, d.q_minus_return, ls="none", marker=mk, color=col)
        ax.plot([i - 0.25, i + 0.25], [d.q_minus_return.mean()] * 2, color=col, lw=2)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([SHORT[g] for g in groups])
    ax.set(ylabel="Critic's value minus return", xlim=(-0.5, len(groups) - 0.5))
    ax.margins(y=0.15)
    save(fig, folder, name)


def fig_profile(data, folder, tag):
    """Performance profile: share of (seed, jitter setting) pairs with success at or above each level."""
    fig, ax = plt.subplots(figsize=(3.5, 2.7), layout="constrained")
    taus = np.linspace(0, 1, 101); hs = []
    for g in LEARNED:
        if g not in data:
            continue
        scores = np.concatenate([matrix(data[g], "jitter", s).mean(axis=1) for s in SIGMAS])
        label, col, mk, ls = STYLE[g]
        h, = ax.plot(100 * taus, [100 * (scores >= t).mean() for t in taus], color=col, ls=ls, marker=mk, markevery=(LEARNED.index(g) * 5, 20), label=label)
        hs.append(h)
    ax.set(xlabel="Success rate level (%)", ylabel="Runs at or above (%)", ylim=(-4, 104))
    fig.legend(handles=hs, loc="outside lower center", ncols=1)
    save(fig, folder, f"fig_profile_{tag}")



# ----------------------------------------------------------------------------- NeedlePick (second task)
def np_load(folder):
    """{group: DataFrame with a 'seed' column} for results/needlepick/eval or eval_axes."""
    out = {}
    for g, pattern in (("policy", "policy_seed{}.csv"), ("policy_mean", "policy_mean_seed{}.csv"), ("policy_ema", "policy_ema_seed{}.csv")):
        files = [os.path.join(folder, pattern.format(k)) for k in SEEDS]
        if all(os.path.exists(f) for f in files):
            out[g] = pd.concat([pd.read_csv(f).assign(seed=k) for k, f in enumerate(files)], ignore_index=True)
    for g in ("scripted", "random"):
        f = os.path.join(folder, g + ".csv")
        if os.path.exists(f):
            out[g] = pd.read_csv(f).assign(seed=0)
    for d in out.values():
        d["lifted"] = (d.max_lift_mm > LIFT_MM).astype(float)
    return out


def np_training_table(root):
    rows = []
    for k in SEEDS:
        d = os.path.join(root, "train", "ddpg_herdemo", f"seed{k}")
        if not os.path.exists(os.path.join(d, "final.json")):
            return pd.DataFrame()
        j = json.load(open(os.path.join(d, "final.json"))); t = pd.read_csv(os.path.join(d, "final_test.csv"))
        rows.append(dict(seed=k, steps=j["steps"], train_minutes=j["train_minutes"], test_episodes=len(t),
                         success=t.success.mean(), needle_lifted_at_end=(t.needle_lift_mm > LIFT_MM).mean(),
                         final_dist_mm_median=t.final_dist_mm.median()))
    df = pd.DataFrame(rows)
    summary = dict(seed="mean", success=df.success.mean(), needle_lifted_at_end=df.needle_lifted_at_end.mean(), train_minutes=df.train_minutes.mean())
    sd = dict(seed="standard deviation", success=df.success.std(ddof=1), needle_lifted_at_end=df.needle_lifted_at_end.std(ddof=1))
    refs = [dict(seed="paper, Table III", success=PAPER_TABLE3), dict(seed="paper, Fig. 5 at 50 epochs (read by eye)", success=PAPER_FIG5_AT_50_EPOCHS)]
    f = os.path.join(root, "scripted_test.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        refs.append(dict(seed="scripted controller", test_episodes=len(t), success=t.success.mean(), needle_lifted_at_end=(t.needle_lift_mm > LIFT_MM).mean(),
                         final_dist_mm_median=t.final_dist_mm.median()))
    return pd.concat([df, pd.DataFrame([summary, sd] + refs)], ignore_index=True)


def np_settings(df):
    keys = df[["noise_type", "sigma_mm"]].drop_duplicates()
    return sorted(map(tuple, keys.to_numpy()), key=lambda k: (k[0] != "none", k[0], k[1]))


def np_success_table(data, rng):
    rows = []
    for g in NP_GROUPS:
        if g not in data:
            continue
        base = matrix(data[g], "none", 0.0)
        for t, s in np_settings(data[g]):
            m, lifted = matrix(data[g], t, s), matrix(data[g], t, s, "lifted")
            sl, sh = boot_seed(m, rng); cl, ch = boot_crossed(m, rng)
            row = dict(controller=g, noise_type=t, sigma_mm=s, n_seeds=m.shape[0], n_episodes=m.shape[1],
                       success_mean=m.mean(axis=1).mean(), success_median=np.median(m.mean(axis=1)),
                       ci_seed_lo=sl, ci_seed_hi=sh, ci_crossed_lo=cl, ci_crossed_hi=ch,
                       needle_lifted_mean=lifted.mean(), per_seed=" ".join(f"{v:.3f}" for v in m.mean(axis=1)))
            if t == "offset" and base is not None:      # the NeedleReach bound, scaled by success without error
                row["offset_bound"] = predicted_offset_success(s) * base.mean()
            rows.append(row)
    if "random" in data:
        rows.append(dict(controller="random", noise_type="none", sigma_mm=0.0, n_seeds=1, n_episodes=len(data["random"]),
                         success_mean=data["random"].success.mean(), needle_lifted_mean=data["random"].lifted.mean()))
    return pd.DataFrame(rows)


def np_comparison_table(data, rng):
    """Every comparison behind hypotheses N1 to N3 (design document, 27 Dec). All are between two settings of the
    same five policies, so seeds are resampled in pairs."""
    rows = []

    def add(hyp, name, ga, ta, sa, gb, tb, sb):
        if ga in data and gb in data:
            a, b = matrix(data[ga], ta, sa), matrix(data[gb], tb, sb)
            if a is not None and b is not None:
                rows.append(dict(hypothesis=hyp, comparison=name, **diff_stats(a, b, rng, paired=True)))

    for s in NP_SIGMAS:
        add("N1" if s == 2.0 else "N1 (other sizes)", f"policies: jitter {s:g} mm minus no error", "policy", "jitter", s, "policy", "none", 0.0)
    for s in NP_SIGMAS:
        add("offset drop", f"policies: offset {s:g} mm minus no error", "policy", "offset", s, "policy", "none", 0.0)
    for s in NP_SIGMAS:
        add("N2" if s in (2.0, 3.0) else "N2 (other sizes)", f"policies: offset minus jitter at {s:g} mm", "policy", "offset", s, "policy", "jitter", s)
    for g, label in (("policy_mean", "running mean"), ("policy_ema", "exponential average")):
        add("N3", f"{label} minus no filter, no error", g, "none", 0.0, "policy", "none", 0.0)
        for t in ("jitter", "offset"):
            for s in NP_SIGMAS:
                add("N3" if (g == "policy_ema" and t == "jitter" and s == 2.0) else "filters", f"{label} minus no filter, {t} {s:g} mm", g, t, s, "policy", t, s)
    return pd.DataFrame(rows)


def np_axes_tables(axes, rng):
    rows, comp = [], []
    for g in ("policy", "scripted"):
        if g not in axes:
            continue
        for t, s in np_settings(axes[g]):
            m = matrix(axes[g], t, s); sl, sh = boot_seed(m, rng); cl, ch = boot_crossed(m, rng)
            rows.append(dict(controller=g, noise_type=t, sigma_mm=s, n_seeds=m.shape[0], n_episodes=m.shape[1], success_mean=m.mean(axis=1).mean(),
                             ci_seed_lo=sl, ci_seed_hi=sh, ci_crossed_lo=cl, ci_crossed_hi=ch, needle_lifted_mean=matrix(axes[g], t, s, "lifted").mean()))
        for base in ("jitter", "offset"):
            for s in sorted(axes[g].sigma_mm.unique()):
                comp.append(dict(comparison=f"{g}: height only minus table plane only", noise_type=base, sigma_mm=s,
                                 **diff_stats(matrix(axes[g], base + "_z", s), matrix(axes[g], base + "_xy", s), rng, paired=True)))
    return pd.DataFrame(rows), pd.DataFrame(comp)


def fig_np_training(root, tt, folder, rng, name="fig_needlepick_training"):
    """a: success in the check episodes during training (30 episodes per check). b: the 200-episode test of each policy."""
    curves = [pd.read_csv(os.path.join(root, "train", "ddpg_herdemo", f"seed{k}", "learning_curve.csv")) for k in SEEDS]
    label, col, mk, ls = STYLE["policy"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained", gridspec_kw=dict(width_ratios=[2.2, 1]), sharey=True)
    ax = axs[0]
    x = curves[0].env_steps.to_numpy(); ys = 100 * np.stack([c.success_rate.to_numpy() for c in curves])
    idx = rng.integers(0, len(ys), (B, len(ys))); lo, hi = np.percentile(ys[idx].mean(axis=1), [2.5, 97.5], axis=0)
    for y in ys:
        ax.plot(x, y, color=col, lw=0.5, alpha=0.4)
    ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
    h1, = ax.plot(x, ys.mean(axis=0), color=col, marker=mk, ls=ls, label=f"{label}: mean of 5 seeds, single seeds thin, band = 95% interval")
    h2 = ax.axhline(100 * PAPER_TABLE3, color="black", ls=(0, (1, 1)), lw=0.9, label="Paper, Table III (81.3%)")
    h3, = ax.plot([x[-1]], [100 * PAPER_FIG5_AT_50_EPOCHS], ls="none", marker="*", ms=9, mfc="white", mec="black", label="Paper, Fig. 5 at 50 epochs (about 55%, read by eye)")
    hs = [h1, h2, h3]
    sc = tt[tt.seed == "scripted controller"]
    if len(sc):
        hs.append(ax.axhline(100 * float(sc.success.iloc[0]), color=STYLE["scripted"][1], ls="-.", lw=1, label="Scripted controller"))
    ax.set(xlabel="Environment steps", ylabel="Success rate (%)", ylim=(-4, 104), title="Check episodes during training")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k"); ax.margins(x=0.03); letter(ax, "a")
    ax = axs[1]
    seeds = tt[tt.seed.isin(SEEDS)]
    ax.plot(np.linspace(-0.2, 0.2, len(seeds)), 100 * seeds.success.to_numpy(), ls="none", marker=mk, color=col)
    ax.plot([-0.32, 0.32], [100 * seeds.success.mean()] * 2, color=col, lw=2)
    ax.axhline(100 * PAPER_TABLE3, color="black", ls=(0, (1, 1)), lw=0.9)
    if len(sc):
        ax.axhline(100 * float(sc.success.iloc[0]), color=STYLE["scripted"][1], ls="-.", lw=1)
    ax.set(xlim=(-0.6, 0.6), title="200 test episodes"); ax.set_xticks([0]); ax.set_xticklabels(["5 policies\n(bar: mean)"]); ax.tick_params(labelleft=False)
    letter(ax, "b")
    fig.legend(handles=hs, loc="outside lower center", ncols=1)
    save(fig, folder, name)


def fig_np_robustness(table, folder, name="fig_needlepick_robustness"):
    """NeedlePick success against the size of the error on the needle position. Bars: 95% interval, seeds and episodes resampled."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", sharey=True)
    groups = [g for g in NP_GROUPS if g in set(table.controller)]
    hs = []
    for ax, kind in zip(axs, ("jitter", "offset")):
        for j, g in enumerate(groups):
            t = table[(table.controller == g) & (table.noise_type.isin(["none", kind]))].sort_values("sigma_mm")
            label, col, mk, ls = STYLE[g]
            x = t.sigma_mm.to_numpy() + (j - (len(groups) - 1) / 2) * 0.06; y = 100 * t.success_mean.to_numpy()
            h = ax.errorbar(x, y, yerr=np.vstack([y - 100 * t.ci_crossed_lo.to_numpy(), 100 * t.ci_crossed_hi.to_numpy() - y]),
                            color=col, marker=mk, ls=ls, capsize=1.5, elinewidth=0.8, label=label.strip() if g == "policy" else "Policies" + label[1:] if g.startswith("policy_") else label)
            if kind == "jitter":
                hs.append(h)
        ax.set_xticks([0] + NP_SIGMAS); ax.set_xticklabels(["0"] + [f"{s:g}" for s in NP_SIGMAS])
        ax.set(ylim=(-4, 104), xlim=(-0.3, max(NP_SIGMAS) + 0.3), xlabel="Needle-position error, SD per axis (mm)")
        ax.yaxis.grid(True, color="#DDDDDD", lw=0.5); ax.set_axisbelow(True)
    base = table[(table.controller == "policy") & (table.noise_type == "none")].success_mean
    if len(base):
        xs = np.linspace(0.05, max(NP_SIGMAS) + 0.2, 300)
        hp, = axs[1].plot(xs, [100 * float(base.iloc[0]) * predicted_offset_success(v) for v in xs], color="black", ls=(0, (1, 1)), lw=0.9,
                          label="Share of offsets shorter than 5 mm x success without error")
        hs.append(hp)
    axs[0].set(ylabel="Success rate (%)", title="Jitter: a new error at every step")
    axs[1].set(title="Offset: one error for the whole episode"); axs[1].tick_params(labelleft=False)
    for ax, sname in zip(axs, "ab"):
        letter(ax, sname)
    fig.legend(handles=hs, loc="outside lower center", ncols=2)
    save(fig, folder, name)


def fig_np_axes(tab, folder, name="fig_needlepick_axes"):
    kinds = [("jitter_xy", "Jitter, table plane"), ("jitter_z", "Jitter, height"), ("offset_xy", "Offset, table plane"), ("offset_z", "Offset, height")]
    groups = [g for g in ("policy", "scripted") if g in set(tab.controller)]
    sig = sorted(tab.sigma_mm.unique())
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), layout="constrained", sharey=True)
    hs = []
    for ax, (kind, title) in zip(axs, kinds):
        for j, g in enumerate(groups):
            d = tab[(tab.controller == g) & (tab.noise_type == kind)].sort_values("sigma_mm"); label, col, mk, ls = STYLE[g]
            x = np.arange(len(d)) + (j - (len(groups) - 1) / 2) * 0.16; y = 100 * d.success_mean.to_numpy()
            h = ax.errorbar(x, y, yerr=np.vstack([y - 100 * d.ci_crossed_lo.to_numpy(), 100 * d.ci_crossed_hi.to_numpy() - y]),
                            color=col, marker=mk, ls="none", capsize=1.5, elinewidth=0.8, label=label)
            if ax is axs[0]:
                hs.append(h)
        ax.set_xticks(range(len(sig))); ax.set_xticklabels([f"{v:g}" for v in sig]); ax.set(xlim=(-0.5, len(sig) - 0.5), ylim=(-4, 104), title=title, xlabel="Error SD (mm)")
        ax.yaxis.grid(True, color="#DDDDDD", lw=0.5); ax.set_axisbelow(True)
        if ax is not axs[0]:
            ax.tick_params(labelleft=False)
    axs[0].set(ylabel="Success rate (%)")
    fig.legend(handles=hs, loc="outside lower center", ncols=2)
    save(fig, folder, name)


def needlepick(root, tabs_write, figs, sub="needlepick", tag="needlepick"):
    """sub: results sub-folder; tag: start of the table and figure names.
    needlepick/ = runs of 25 to 28 Dec (goal normalisation defect); needlepick_sharednorm/ = corrected code."""
    root = os.path.join(root, sub)
    tt = np_training_table(root)
    if tt.empty:
        print(f"NeedlePick ({sub}): training not complete, skipped"); return
    print(f"NeedlePick ({sub}):")
    tabs_write(tt, f"{tag}_training.csv")
    fig_np_training(root, tt, figs, np.random.default_rng(40), name=f"fig_{tag}_training")
    data = np_load(os.path.join(root, "eval"))
    if all(g in data for g in NP_GROUPS):
        rng = np.random.default_rng(41)
        st = np_success_table(data, rng); tabs_write(st, f"{tag}_success.csv")
        tabs_write(np_comparison_table(data, rng), f"{tag}_comparisons.csv")
        fig_np_robustness(st, figs, name=f"fig_{tag}_robustness")
    else:
        print("  NeedlePick tests with errors: not complete yet, skipped")
    axes = np_load(os.path.join(root, "eval_axes"))
    if "policy" in axes and "scripted" in axes:
        at, ac = np_axes_tables(axes, np.random.default_rng(42)); tabs_write(at, f"{tag}_success_axes.csv"); tabs_write(ac, f"{tag}_comparisons_axes.csv")
        fig_np_axes(at, figs, name=f"fig_{tag}_axes")
    else:
        print("  NeedlePick plane/height test: not complete yet, skipped")


def np_noise_training(root, tabs_write, lvl="2"):
    """NeedlePick policies trained with jitter of lvl mm on the needle position against policies trained without, both
    with the corrected code (needlepick_sharednorm_jit<lvl>/ and needlepick_sharednorm/). Exploratory addition of 30 Dec;
    the predictions N4 and N5 (design of 27 Dec) were made for 2 mm. The two sets are separately trained: unpaired."""
    a_dir, b_dir = os.path.join(root, f"needlepick_sharednorm_jit{lvl}"), os.path.join(root, "needlepick_sharednorm")
    rng, rows = np.random.default_rng(46), []
    A, Bc = np_load(os.path.join(a_dir, "eval")), np_load(os.path.join(b_dir, "eval"))
    if "policy" not in A or "policy" not in Bc:
        print(f"NeedlePick trained with {lvl} mm jitter: tests not complete, skipped"); return
    print(f"NeedlePick trained with {lvl} mm jitter against trained without:")
    for t, sg in [("none", 0.0)] + [(t, sg) for t in ("jitter", "offset") for sg in NP_SIGMAS]:
        ma, mb = matrix(A["policy"], t, sg), matrix(Bc["policy"], t, sg)
        if ma is not None and mb is not None:
            hyp = "N4" if (t, sg, lvl) == ("jitter", 2.0, "2") else ("cost without error" if t == "none" else "other settings")
            rows.append(dict(hypothesis=hyp, comparison=f"trained with {lvl} mm jitter minus trained without: {t} {sg:g} mm".replace("none 0 mm", "no error"),
                             **diff_stats(ma, mb, rng, paired=False)))
    Ax, Bx = np_load(os.path.join(a_dir, "eval_axes")), np_load(os.path.join(b_dir, "eval_axes"))
    if "policy" in Ax and "policy" in Bx:
        kinds = sorted({(t.split("_")[0], float(sg)) for t, sg in zip(Ax["policy"].noise_type, Ax["policy"].sigma_mm) if "_" in t})
        for base, sg in kinds:
            m = {(w, ax): matrix(d["policy"], f"{base}_{ax}", sg) for w, d in (("a", Ax), ("b", Bx)) for ax in ("xy", "z")}
            if any(v is None for v in m.values()):
                continue
            for ax, where in (("xy", "table plane only"), ("z", "height only")):
                rows.append(dict(hypothesis="N5 (parts)", comparison=f"trained with {lvl} mm jitter minus trained without: {base} {sg:g} mm, {where}",
                                 **diff_stats(m[("a", ax)], m[("b", ax)], rng, paired=False)))
            pa = {ax: m[("a", ax)].mean(axis=1) for ax in ("xy", "z")}; pb = {ax: m[("b", ax)].mean(axis=1) for ax in ("xy", "z")}
            ia = rng.integers(0, len(pa["z"]), (B, len(pa["z"]))); ib = rng.integers(0, len(pb["z"]), (B, len(pb["z"])))
            d = (pa["z"][ia].mean(axis=1) - pb["z"][ib].mean(axis=1)) - (pa["xy"][ia].mean(axis=1) - pb["xy"][ib].mean(axis=1))
            rows.append(dict(hypothesis="N5", comparison=f"gain on height only minus gain on table plane only: {base} {sg:g} mm", paired=False,
                             diff=(pa["z"].mean() - pb["z"].mean()) - (pa["xy"].mean() - pb["xy"].mean()),
                             seed_lo=np.percentile(d, 2.5), seed_hi=np.percentile(d, 97.5)))
    tabs_write(pd.DataFrame(rows), f"needlepick_jit{lvl}_vs_clean.csv")


NP_JIT_LEVELS = ("0.01", "0.25", "0.5", "1", "2")      # training jitter on the needle position, mm (exploratory, 30 Dec)


def np_noise_levels(root, tabs_write):
    """Success without error (200 test episodes per seed) of NeedlePick policies against the size of the jitter used
    in training. 0 = trained without (corrected code). 0.01 mm is a control of the code path."""
    def per_seed(sub):
        files = [os.path.join(root, sub, "train", "ddpg_herdemo", f"seed{k}", "final_test.csv") for k in SEEDS]
        return np.array([pd.read_csv(f).success.mean() for f in files]) if all(os.path.exists(f) for f in files) else None
    clean = per_seed("needlepick_sharednorm")
    levels = [(l, per_seed(f"needlepick_sharednorm_jit{l}")) for l in NP_JIT_LEVELS]
    if clean is None or all(x is None for _, x in levels):
        return
    rng, rows = np.random.default_rng(47), []
    for lvl, x in [("0", clean)] + levels:
        if x is None:
            continue
        idx = rng.integers(0, len(x), (B, len(x))); lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
        ia = rng.integers(0, len(x), (B, len(x))); ib = rng.integers(0, len(clean), (B, len(clean)))
        d = x[ia].mean(axis=1) - clean[ib].mean(axis=1)
        rows.append(dict(training_jitter_mm=float(lvl), n_seeds=len(x), success_mean=x.mean(), success_sd=x.std(ddof=1), ci_lo=lo, ci_hi=hi,
                         diff_from_no_jitter=np.nan if lvl == "0" else x.mean() - clean.mean(),
                         diff_lo=np.nan if lvl == "0" else np.percentile(d, 2.5), diff_hi=np.nan if lvl == "0" else np.percentile(d, 97.5),
                         per_seed=" ".join(f"{v:.3f}" for v in x)))
    print("NeedlePick, success without error against training jitter:")
    tabs_write(pd.DataFrame(rows), "needlepick_training_jitter_levels.csv")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()
    root = a.results
    tabs, figs = os.path.join(root, "tables"), os.path.join(root, "figures")
    os.makedirs(tabs, exist_ok=True)
    style()

    def write(df, name):
        if len(df):
            df.to_csv(os.path.join(tabs, name), index=False, float_format="%.4f"); print("  table:", name, f"({len(df)} rows)")

    planned = load_set(os.path.join(root, "eval"))
    write(training_table(root), "training_runs.csv")
    fig_learning_curves(root, planned, figs, np.random.default_rng(1))

    for tag, folder, seed in (("planned", "eval", 10), ("confirm", "eval_confirm", 20)):
        data = planned if tag == "planned" else load_set(os.path.join(root, folder))
        missing = [g for g in GROUPS if g not in data]
        if missing:
            print(f"{tag}: not complete yet, skipped (missing {', '.join(missing)})"); continue
        print(f"{tag} test set:")
        rng = np.random.default_rng(seed)
        st = success_table(data, rng); write(st, f"success_{tag}.csv")
        comp = comparison_table(data, rng); write(comp, f"comparisons_{tag}.csv")
        write(planned_adjusted(data, comp, np.random.default_rng(70)), f"comparisons_{tag}_adjusted.csv")
        pred = pd.DataFrame([dict(sigma_mm=s, predicted_3d=predicted_offset_success(s), predicted_xy_only=predicted_offset_success(s, 2)) for s in SIGMAS])
        write(pred, "offset_prediction.csv")
        write(value_table(data), f"value_estimates_{tag}.csv"); write(axis_error_table(data), f"axis_errors_{tag}.csv")
        fig_robustness(st, data, figs, tag, ["td3_clean", "ddpg_clean", "td3_clean_avg", "scripted"], "fig_robustness")
        fig_noise_training(comp, figs, tag); fig_profile(data, figs, tag)
        vt = value_table(data)
        if len(vt):
            fig_values(vt, figs)
        if tag == "confirm":      # ablations of the value estimate (28 Dec): same 200 no-error episodes, own folder
            vals = load_values(os.path.join(root, "eval_values"))
            if vals:
                vt2 = value_table({**data, **vals}, groups=VALUE_ORDER)
                write(vt2, "value_estimates_ablations_per_seed.csv")
                write(value_ablation_table(vt2, np.random.default_rng(40)), "value_estimates_ablations.csv")
                fig_values(vt2, figs, groups=VALUE_ORDER, name="fig_value_ablations", width=7.2)

    axes = load_set(os.path.join(root, "eval_axes"))
    if all(g in axes for g in ("td3_clean", "td3_jit2", "td3_jit5", "scripted")):
        print("axes test set:")
        at, ac = axes_table(axes, np.random.default_rng(30)); write(at, "success_axes.csv"); write(ac, "comparisons_axes.csv")
        fig_axes(at, figs)
    else:
        print("axes: not complete yet, skipped")
    fig_traces(root, figs)
    additions(root, write, figs)
    needlepick(root, write, figs)
    if os.path.isdir(os.path.join(root, "needlepick_sharednorm")):      # corrected goal normalisation (29 Dec)
        needlepick(root, write, figs, sub="needlepick_sharednorm", tag="needlepick_corrected")
    for lvl in ("2", "1"):                                               # trained with jitter (exploratory, 30 Dec)
        if os.path.isdir(os.path.join(root, f"needlepick_sharednorm_jit{lvl}")):
            needlepick(root, write, figs, sub=f"needlepick_sharednorm_jit{lvl}", tag=f"needlepick_jit{lvl}")
            np_noise_training(root, write, lvl)
    np_noise_levels(root, write)
    print("done. Tables in", tabs, "and figures in", figs)


if __name__ == "__main__":
    main()
