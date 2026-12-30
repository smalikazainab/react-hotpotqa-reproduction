"""Analyze the saved predictions of src/run_experiment.py.

Reads results/{standard,cot,act,react}.jsonl and produces:
  - exact match / F1 with 95% bootstrap intervals and paired differences
  - how often ReAct and Act-only did not finish, and a ReAct -> CoT fallback
  - an automatic breakdown of ReAct failures
  - the relation between failed Wikipedia searches and correctness (with a control on the
    other methods and a paired bootstrap of the interaction)
  - two figures and results/analysis_summary.json

No GPU or internet access is needed.

Usage:
    python src/analyze.py --results-dir results --out-dir results
"""

import argparse
import ast
import json
import math
import os
import re
import string

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METHODS = ["standard", "cot", "act", "react"]
LABELS = {"standard": "Standard", "cot": "CoT", "act": "Act-only", "react": "ReAct"}
PAPER_EM = {"standard": 28.7, "cot": 29.4, "act": 25.7, "react": 27.4}  # PaLM-540B, Yao et al.
B = 10000


def load_data(results_dir):
    data = {}
    for m in METHODS:
        path = os.path.join(results_dir, f"{m}.jsonl")
        rows = [json.loads(l) for l in open(path) if l.strip()]
        data[m] = pd.DataFrame(rows).set_index("id")
    ids = data["standard"].index
    for m in METHODS:
        data[m] = data[m].loc[ids]
    return data


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def normalize(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def failed_search_stats(traj):
    """(number of 'Could not find' searches, whether a suggested title was searched afterwards)."""
    steps = [(m.group(2).strip(), m.group(3).strip())
             for m in re.finditer(r"^Action (\d+): (.*)\nObservation \1: (.*)$", traj, flags=re.M)]
    n_failed, used, suggested = 0, False, set()
    for action, observation in steps:
        m = re.match(r"Search\[(.*)\]\s*$", action, flags=re.I)
        if m and m.group(1).strip().lower() in suggested:
            used = True
        if observation.startswith("Could not find"):
            n_failed += 1
            s = re.search(r"Similar: (\[.*\])", observation)
            if s:
                try:
                    suggested |= {t.lower() for t in ast.literal_eval(s.group(1))}
                except Exception:
                    pass
    return n_failed, used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data = load_data(args.results_dir)
    n = len(data["standard"])
    em = {m: data[m]["em"].to_numpy() for m in METHODS}
    f1 = {m: data[m]["f1"].to_numpy() for m in METHODS}
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, n, size=(B, n))

    def ci(values):
        return np.percentile(values[boot_idx].mean(axis=1), [2.5, 97.5])

    summary = {"n_questions": n}

    # ---- overall results
    print(f"EM with 95% bootstrap CI (n={n})")
    summary["overall"] = {}
    for m in METHODS:
        lo, hi = ci(em[m])
        print(f"{m:9s} EM {em[m].mean():.3f} [{lo:.3f}, {hi:.3f}]  F1 {f1[m].mean():.3f}")
        summary["overall"][m] = {"em": round(float(em[m].mean()), 3), "em_ci": [round(float(lo), 3), round(float(hi), 3)],
                                 "f1": round(float(f1[m].mean()), 3)}

    print("\nPaired differences in EM (A - B)")
    summary["paired_em_differences"] = {}
    for a_, b_ in [("react", "act"), ("react", "standard"), ("react", "cot"), ("cot", "standard"), ("cot", "act"), ("standard", "act")]:
        d = em[a_] - em[b_]
        lo, hi = ci(d)
        clear = bool(lo > 0 or hi < 0)
        print(f"{a_} - {b_}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {'clear' if clear else 'not clear'}")
        summary["paired_em_differences"][f"{a_}-{b_}"] = {"diff": round(float(d.mean()), 3),
                                                          "ci": [round(float(lo), 3), round(float(hi), 3)], "clear": clear}

    # ---- unfinished runs and fallback
    r, a = data["react"], data["act"]
    fin = r["finished"].astype(bool).to_numpy()
    fa = a["finished"].astype(bool).to_numpy()
    print(f"\nReAct finished {fin.sum()}/{n}, EM when finished {em['react'][fin].mean():.3f}, mean steps {r['steps'].mean():.2f}")
    print(f"Act-only finished {fa.sum()}/{n}, EM when finished {em['act'][fa].mean():.3f}, mean steps {a['steps'].mean():.2f}")
    combo_em = np.where(fin, em["react"], em["cot"])
    combo_f1 = np.where(fin, f1["react"], f1["cot"])
    lo, hi = ci(combo_em)
    print(f"ReAct -> CoT fallback: EM {combo_em.mean():.3f} [{lo:.3f}, {hi:.3f}] F1 {combo_f1.mean():.3f}")
    summary["unfinished"] = {
        "react": {"finished": int(fin.sum()), "unfinished": int((~fin).sum()), "em_when_finished": round(float(em["react"][fin].mean()), 3),
                  "mean_steps": round(float(r["steps"].mean()), 2)},
        "act": {"finished": int(fa.sum()), "unfinished": int((~fa).sum()), "em_when_finished": round(float(em["act"][fa].mean()), 3),
                "mean_steps": round(float(a["steps"].mean()), 2)},
        "react_then_cot_fallback": {"em": round(float(combo_em.mean()), 3), "f1": round(float(combo_f1.mean()), 3)},
    }

    print()
    summary["near_misses_em0_f1_ge_0.5"] = {}
    for m in METHODS:
        near = int(((data[m]["em"] == 0) & (data[m]["f1"] >= 0.5)).sum())
        print(f"{m}: EM=0 but F1>=0.5: {near}")
        summary["near_misses_em0_f1_ge_0.5"][m] = near

    print()
    types = data["standard"]["type"]
    summary["by_type"] = {}
    for t in sorted(types.unique()):
        mask = (types == t).to_numpy()
        row = {m: round(float(em[m][mask].mean()), 2) for m in METHODS}
        print(f"type={t} (n={mask.sum()}): " + " | ".join(f"{m} {row[m]:.2f}" for m in METHODS))
        summary["by_type"][t] = {"n": int(mask.sum()), **row}

    # ---- automatic breakdown of ReAct failures
    react = r.reset_index()
    failed = react[react["em"] == 0]
    rows = []
    for _, row in failed.iterrows():
        gold = normalize(row["gold"])
        traj = row["trajectory"]
        obs = normalize(" ".join(l for l in traj.split("\n") if l.startswith("Observation")))
        acts = [x.lower().strip() for x in re.findall(r"^Action \d+: (.*)$", traj, flags=re.M)]
        obs_lines = [l for l in traj.split("\n") if l.startswith("Observation")]
        yesno = gold in {"yes", "no"}
        rows.append({
            "finished": bool(row["finished"]), "yesno": yesno,
            "gold_in_obs": (not yesno) and bool(gold) and re.search(r"\b" + re.escape(gold) + r"\b", obs) is not None,
            "near_miss": row["f1"] >= 0.5,
            "had_not_found": any("Could not find" in l for l in obs_lines),
            "repeated_action": len(acts) != len(set(acts)),
            "type": row["type"],
        })
    fdf = pd.DataFrame(rows)
    unf, fw = fdf[~fdf["finished"]], fdf[fdf["finished"]]
    print(f"\nReAct failures: {len(fdf)} = unfinished {len(unf)} + finished-but-wrong {len(fw)}")
    summary["react_failures"] = {
        "total": int(len(fdf)),
        "unfinished": {"n": int(len(unf)), "gold_in_observation": int(unf["gold_in_obs"].sum()),
                       "had_could_not_find": int(unf["had_not_found"].sum()), "repeated_action": int(unf["repeated_action"].sum()),
                       "bridge": int((unf["type"] == "bridge").sum())},
        "finished_but_wrong": {"n": int(len(fw)), "near_miss": int(fw["near_miss"].sum()), "yesno_wrong": int(fw["yesno"].sum()),
                               "gold_in_observation": int(fw["gold_in_obs"].sum()),
                               "gold_never_in_observation": int((~fw["gold_in_obs"] & ~fw["yesno"]).sum()),
                               "had_could_not_find": int(fw["had_not_found"].sum())},
    }
    print(json.dumps(summary["react_failures"], indent=1))

    # ---- failed searches
    stats = react["trajectory"].map(failed_search_stats)
    react["n_failed_searches"] = [s[0] for s in stats]
    react["used_suggestion"] = [s[1] for s in stats]
    react["outcome"] = np.where(react["finished"].astype(bool), np.where(react["em"] == 1, "correct", "finished_wrong"), "unfinished")
    has_fail = (react["n_failed_searches"] > 0).to_numpy()
    k_fail, n_fail = int(react.loc[has_fail, "em"].sum()), int(has_fail.sum())
    k_ok, n_ok = int(react.loc[~has_fail, "em"].sum()), int((~has_fail).sum())
    print(f"\nReAct EM with a failed search: {k_fail}/{n_fail} {wilson(k_fail, n_fail) if n_fail else ''}")
    print(f"ReAct EM without: {k_ok}/{n_ok} {wilson(k_ok, n_ok) if n_ok else ''}")
    p_value = None
    try:
        from scipy.stats import fisher_exact
        p_value = float(fisher_exact([[k_fail, n_fail - k_fail], [k_ok, n_ok - k_ok]])[1])
        print(f"Fisher exact p = {p_value:.4f} (post hoc, exploratory)")
    except Exception:
        print("scipy not installed: skipping Fisher test")
    had = react[has_fail]
    sugg = {bool(k): {"n": int(len(g)), "correct": int(g["em"].sum())} for k, g in had.groupby("used_suggestion")}
    print("Among runs with a failed search, by whether a suggested title was searched later:", sugg)
    summary["failed_search"] = {
        "runs_with_failed_search": n_fail, "correct_with": k_fail, "runs_without": n_ok, "correct_without": k_ok,
        "fisher_p_post_hoc": p_value, "by_used_suggestion": sugg,
        "by_outcome": {o: {"runs": int((react["outcome"] == o).sum()),
                           "with_failed_search_pct": round(100 * float((react.loc[react["outcome"] == o, "n_failed_searches"] > 0).mean()), 1),
                           "mean_failed_searches": round(float(react.loc[react["outcome"] == o, "n_failed_searches"].mean()), 2)}
                       for o in ["correct", "finished_wrong", "unfinished"] if (react["outcome"] == o).any()},
    }

    # ---- control: the same split applied to the other methods
    react_ix = react.set_index("id")
    mask_fail = (react_ix["n_failed_searches"] > 0).to_numpy()
    print("\nEM by the ReAct failed-search split (control)")
    summary["split_control"] = {}
    for m in METHODS:
        e = data[m].loc[react_ix.index]["em"].to_numpy()
        print(f"{m:9s} failed-search group {e[mask_fail].mean():.3f} | other group {e[~mask_fail].mean():.3f}")
        summary["split_control"][m] = {"failed_group": round(float(e[mask_fail].mean()), 3), "other_group": round(float(e[~mask_fail].mean()), 3),
                                       "k_failed": int(e[mask_fail].sum()), "k_other": int(e[~mask_fail].sum())}

    # ---- paired bootstrap of the interaction (exploratory; groups are defined by ReAct's own run)
    idx = np.random.default_rng(42).integers(0, n, size=(B, n))

    def diff_in_group(x, y, mask):
        mk = mask[idx]
        return ((x[idx] - y[idx]) * mk).sum(axis=1) / np.maximum(mk.sum(axis=1), 1)

    e_react = data["react"].loc[react_ix.index]["em"].to_numpy()
    summary["interaction_bootstrap"] = {}
    for name in ["cot", "standard"]:
        other = data[name].loc[react_ix.index]["em"].to_numpy()
        d_fail, d_ok = diff_in_group(e_react, other, mask_fail), diff_in_group(e_react, other, ~mask_fail)
        inter = d_ok - d_fail
        fmt = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
        print(f"ReAct - {name}: failed {d_fail.mean():+.3f} {fmt(d_fail)} | clean {d_ok.mean():+.3f} {fmt(d_ok)} | "
              f"difference {inter.mean():+.3f} {fmt(inter)}")
        summary["interaction_bootstrap"][name] = {
            "failed_group": [round(float(d_fail.mean()), 3), fmt(d_fail)], "clean_group": [round(float(d_ok.mean()), 3), fmt(d_ok)],
            "difference": [round(float(inter.mean()), 3), fmt(inter)]}

    # ---- figures
    ks = {m: int(em[m].sum()) for m in METHODS}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = list(range(len(METHODS)))
    vals = [100 * ks[m] / n for m in METHODS]
    lo_hi = [wilson(ks[m], n) for m in METHODS]
    ax.bar(xs, vals, 0.55, yerr=[[v - 100 * l for v, (l, _) in zip(vals, lo_hi)], [100 * h - v for v, (_, h) in zip(vals, lo_hi)]],
           capsize=4, label=f"This repo: n={n}")
    ax.scatter(xs, [PAPER_EM[m] for m in METHODS], color="black", marker="D", zorder=3, label="Paper: PaLM-540B")
    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS[m] for m in METHODS])
    ax.set_ylabel("HotpotQA exact match (%)")
    ax.set_ylim(0, 55)
    ax.set_title("Exact match by method (95% Wilson intervals)")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "react_em_overview.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.2
    for i, m in enumerate(METHODS):
        for g, (k, nn) in enumerate([(summary["split_control"][m]["k_failed"], n_fail), (summary["split_control"][m]["k_other"], n_ok)]):
            if nn == 0:
                continue
            p = 100 * k / nn
            lo, hi = wilson(k, nn)
            ax.bar(g + (i - 1.5) * w, p, w, yerr=[[p - 100 * lo], [100 * hi - p]], capsize=2, color=f"C{i}",
                   label=LABELS[m] if g == 0 else None)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"ReAct had a failed search\n(n={n_fail})", f"No failed search\n(n={n_ok})"])
    ax.set_ylabel("Exact match (%)")
    ax.set_ylim(0, 80)
    ax.set_title("EM split by ReAct failed-search status (95% Wilson intervals)")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "react_failed_search_split.png"), dpi=150)
    plt.close()

    with open(os.path.join(args.out_dir, "analysis_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved analysis_summary.json and two figures to", args.out_dir)


if __name__ == "__main__":
    main()
