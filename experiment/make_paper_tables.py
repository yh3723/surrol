"""Tables for the paper, in the layout of the module's template (Condition, Metric, Seeds, Mean, SD, 95% CI).

Written 30 Dec 2026. Reads only tables that make_figures.py has already written from the raw results
(results*/tables/success_*.csv); it starts no simulator and changes no existing file.
Writes LaTeX to results*/tables/tex/<name>.tex, to be used in the paper with \\input{...}.

Use (from the experiment folder):
    python make_paper_tables.py                       default-branch SurRoL files  (results/)
    python make_paper_tables.py --results results_2021   IROS 2021 release       (results_2021/)

Numbers: success in percent. Mean and SD (sample standard deviation, n - 1) are over the seeds' success rates,
taken from the per_seed column; the 95% interval is the percentile bootstrap over seeds that make_figures.py
computed (10,000 resamples). One run is one sample.

Which rows go into which table is set in TABLES below; edit it when the Results section is written.
"""
import os, csv, argparse, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"td3_clean": "TD3", "ddpg_clean": "DDPG", "td3_jit2": "TD3, trained with 2 mm jitter",
         "td3_jit5": "TD3, trained with 5 mm jitter", "td3_clean_avg": "TD3 + running mean",
         "scripted": "Scripted controller", "random": "Random actions"}
MAIN_SETTINGS = [("none", 0), ("jitter", 2), ("jitter", 5), ("offset", 2), ("offset", 3), ("offset", 5)]
TABLES = {   # name of the .tex file: (source table, controllers, settings)
    "tab_clean_planned": ("success_planned.csv", ["td3_clean", "ddpg_clean"], MAIN_SETTINGS),
    "tab_clean_confirm": ("success_confirm.csv", ["td3_clean", "ddpg_clean"], MAIN_SETTINGS),
    "tab_mitigations_planned": ("success_planned.csv", ["td3_clean", "td3_jit2", "td3_jit5", "td3_clean_avg"],
                                [("jitter", 5), ("offset", 3)]),
}


def metric(kind, sigma):
    if kind == "none":
        return "Success, no error (\\%)"
    return f"Success, {kind} {sigma:g} mm (\\%)"


def num(x):
    return f"${100 * x:.1f}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    tdir = os.path.join(HERE, a.results, "tables")
    out = os.path.join(tdir, "tex"); os.makedirs(out, exist_ok=True)
    for name, (src, controllers, settings) in TABLES.items():
        path = os.path.join(tdir, src)
        if not os.path.exists(path):
            print(f"{name}: {src} not found, skipped"); continue
        rows = {(r["controller"], r["noise_type"], float(r["sigma_mm"])): r for r in csv.DictReader(open(path))}
        lines = ["\\begin{tabular}{llrrrr}", "\\toprule", "Condition & Metric & Seeds & Mean & SD & 95\\% CI \\\\", "\\midrule"]
        missing = []
        for c in controllers:
            for kind, sigma in settings:
                r = rows.get((c, kind, float(sigma)))
                if r is None:
                    missing.append(f"{c} {kind} {sigma}"); continue
                seeds = [float(x) for x in r["per_seed"].split()]
                assert len(seeds) == int(float(r["n_seeds"])), (name, c, kind, sigma)
                assert abs(sum(seeds) / len(seeds) - float(r["success_mean"])) < 6e-4, (name, c, kind, sigma)   # per_seed is rounded to 3 places
                sd = statistics.stdev(seeds) if len(seeds) > 1 else float("nan")
                lines.append(f"{NAMES.get(c, c)} & {metric(kind, sigma)} & {len(seeds)} & {num(float(r['success_mean']))} & {num(sd)} & "
                             f"$[{100 * float(r['ci_seed_lo']):.1f}, {100 * float(r['ci_seed_hi']):.1f}]$ \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(out, name + ".tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print(f"wrote {a.results}/tables/tex/{name}.tex ({len(lines) - 6} rows)" + (f"; NOT FOUND: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
