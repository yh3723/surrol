"""One configuration file per experimental condition, and the compute time, collected from the runs' own records.

Written 30 Dec 2026 (brief, Section 10: "configs/, a configuration file for every experiment reported in the paper").
Every training run wrote its settings to config.json and its training time to final.json when it ran. This script
reads those files only. For each condition it
  * checks that all seeds ran with identical settings and software versions (it stops with a message if not),
  * writes configs/<simulator version>/<group>__<condition>.json with the shared settings, the seeds and the run folders,
  * writes results*/tables/compute_time.csv (runs and training hours per condition) and configs/README.md.
It starts no simulator and changes no existing result.

Use (from the experiment folder):   python make_configs.py
"""
import os, json, glob, csv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "configs")
ROOTS = {"results": "default_branch_10f7c8f", "results_2021": "iros2021_release_a903fa6"}
PER_RUN = ("seed", "started")          # the only entries that may differ between the seeds of one condition


def main():
    total_runs, total_min, index = 0, 0.0, []
    for root, label in ROOTS.items():
        groups = {}
        for cfg in sorted(glob.glob(os.path.join(HERE, root, "**", "config.json"), recursive=True)):
            run = os.path.dirname(cfg); rel = os.path.relpath(run, HERE).replace(os.sep, "/")
            parts = rel.split("/")                       # results/train/<cond>/seed<k>  or  results/<task>/train/<cond>/seed<k>
            group = "needlereach" if parts[1] == "train" else parts[1]
            groups.setdefault((group, parts[-2]), []).append((rel, json.load(open(cfg))))
        rows = []
        for (group, cond), runs in sorted(groups.items()):
            shared = {k: v for k, v in runs[0][1].items() if k not in PER_RUN}
            for rel, c in runs[1:]:
                other = {k: v for k, v in c.items() if k not in PER_RUN}
                if other != shared:
                    diff = sorted(k for k in set(shared) | set(other) if shared.get(k) != other.get(k))
                    raise SystemExit(f"SETTINGS DIFFER between seeds of {root}/{group}/{cond}: {diff} ({runs[0][0]} vs {rel})")
            minutes, missing = [], []
            for rel, c in runs:
                f = os.path.join(HERE, rel, "final.json")
                if os.path.exists(f):
                    minutes.append(float(json.load(open(f)).get("train_minutes") or 0.0))
                else:
                    missing.append(rel)
            if missing:
                raise SystemExit(f"UNFINISHED RUNS: {missing}")
            seeds = [c["seed"] for _, c in runs]
            doc = {"simulator_version": label, "group": group, "condition": cond, "seeds": seeds,
                   "settings_shared_by_all_seeds": shared, "run_folders": [rel for rel, _ in runs],
                   "source": "collected by make_configs.py from each run's config.json; not edited by hand"}
            os.makedirs(os.path.join(OUT, label), exist_ok=True)
            name = f"{group}__{cond}.json"
            json.dump(doc, open(os.path.join(OUT, label, name), "w"), indent=2); index.append((label, name, len(seeds)))
            rows.append([group, cond, len(runs), " ".join(str(s) for s in seeds), f"{sum(minutes) / len(minutes):.2f}", f"{sum(minutes) / 60:.2f}"])
            total_runs += len(runs); total_min += sum(minutes)
        tdir = os.path.join(HERE, root, "tables"); os.makedirs(tdir, exist_ok=True)
        with open(os.path.join(tdir, "compute_time.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["group", "condition", "n_runs", "seeds", "train_minutes_per_run_mean", "train_hours_total"]); w.writerows(rows)
            w.writerow(["ALL", "", sum(r[2] for r in rows), "", "", f"{sum(float(r[5]) for r in rows):.2f}"])
        print(f"{root}: {len(rows)} conditions, {sum(r[2] for r in rows)} runs, {sum(float(r[5]) for r in rows):.1f} training hours; settings identical across seeds in every condition")
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Configuration files\n\nOne file per experimental condition and simulator version, collected by `experiment/make_configs.py` from the\n"
                "`config.json` that each training run wrote when it ran. The script checks that all seeds of a condition ran with\n"
                "identical settings and software versions. Test settings (episodes, error sizes, seeds) are fixed in the scripts and\n"
                "listed in the top-level README and in `docs/settings_table.md`.\n\n"
                f"Total: {total_runs} training runs, {total_min / 60:.1f} hours of training time (three runs at a time, so about a third of that in real time).\n"
                "Tests, and the 15 runs of the authors' own code, are in addition and were not timed per run.\n\n| Simulator version | File | Seeds |\n|---|---|---|\n"
                + "".join(f"| {a} | `{b}` | {n} |\n" for a, b, n in index))
    print(f"wrote {len(index)} files to configs/ ; total {total_runs} runs, {total_min / 60:.1f} training hours")


if __name__ == "__main__":
    main()
