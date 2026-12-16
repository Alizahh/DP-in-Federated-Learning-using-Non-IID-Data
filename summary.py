import argparse
import glob
import json
import os
from collections import defaultdict
import numpy as np

from report import table, pct, clip_rates

ORDER_A = {"iid": 0, "1.0": 1, "0.5": 2, "0.1": 3}

p = argparse.ArgumentParser()
p.add_argument("--dir", default="results")
p.add_argument("--rounds", type=int, default=None)
a = p.parse_args()

def clip_label(cfg):
    tag = f" [{cfg['tag']}]" if cfg.get("tag") else ""
    if cfg.get("clip") == "cliponly":
        return f"clip only C={cfg.get('max_grad_norm', 1.0):g}" + tag
    if cfg["epsilon"] is None:
        return "-"
    if cfg.get("clip") == "adaptive":
        q = float(cfg.get("target_quantile", 0.5))
        lab = "adaptive" if q == 0.5 else f"adaptive q{q:g}"
        if cfg.get("accounting") != "v2":
            lab += " (old accounting)"
        return lab + tag
    return f"C={cfg.get('max_grad_norm', 1.0):g}" + tag


runs = []
for f in glob.glob(os.path.join(a.dir, "*.json")):
    with open(f) as fh:
        r = json.load(fh)
    if a.rounds and r["config"]["rounds"] != a.rounds:
        continue
    cfg, s = r["config"], r["summary"]
    if f.endswith("_v2.json"): cfg["accounting"] = "v2"
    if f.endswith("_sev.json"): cfg["tag"] = "sev"
    cr = clip_rates(r)
    runs.append({
        "alpha": cfg["alpha"], "eps": cfg["epsilon"], "seed": cfg["seed"], "rounds": cfg["rounds"],
        "clip": clip_label(cfg),
        "skew": np.mean([c["skew"] for c in r["clients"]]),
        "global": s["global_acc"], "mean": s["mean_client_acc"],
        "worst10": s["worst10_acc"], "std": s["client_acc_std"],
        "clip_rare": cr["rare"] if cr else None, "clip_common": cr["common"] if cr else None,
    })

if not runs:
    raise SystemExit(f"No results found in {a.dir}/")

key = lambda r: (r["rounds"], ORDER_A.get(r["alpha"], 9), r["clip"] != "-", r["clip"], -(r["eps"] or 1e9), r["seed"])
runs.sort(key=key)
baseline = {(r["alpha"], r["seed"], r["rounds"]): r["global"] for r in runs if r["clip"] == "-"}

def drop(r):
    b = baseline.get((r["alpha"], r["seed"], r["rounds"]))
    return None if (b is None or r["clip"] == "-") else b - r["global"]

fmt_eps = lambda e: "inf" if e is None else f"{e:g}"
fmt = lambda x: "-" if x is None else pct(x)

rows = [[r["alpha"], fmt_eps(r["eps"]), r["clip"], r["seed"], r["rounds"], pct(r["skew"]),
         pct(r["global"]), pct(r["mean"]), pct(r["worst10"]), pct(r["std"]),
         fmt(drop(r)), fmt(r["clip_rare"]), fmt(r["clip_common"])] for r in runs]
hdr = ["alpha", "eps", "clipping", "seed", "rounds", "skew", "global acc", "mean client", "worst-10%",
       "client std", "drop vs no-DP", "clip rare", "clip common"]
out = [table(f"ALL RUNS ({len(runs)})", hdr, rows)]

groups = defaultdict(list)
for r in runs:
    groups[(r["rounds"], r["alpha"], r["eps"], r["clip"])].append(r)
if any(len(g) > 1 for g in groups.values()):
    rows = []
    for (rd, al, ep, cl), g in sorted(groups.items(), key=lambda kv: key(kv[1][0])):
        m = lambda k: np.mean([x[k] for x in g])
        sd = lambda k: np.std([x[k] for x in g])
        drops = [d for d in (drop(x) for x in g) if d is not None]
        rows.append([al, fmt_eps(ep), cl, rd, len(g),
                     f"{pct(m('global'))} \u00b1 {pct(sd('global'))}",
                     f"{pct(m('worst10'))} \u00b1 {pct(sd('worst10'))}",
                     pct(m("std")), fmt(np.mean(drops)) if drops else "-",
                     fmt(np.mean([x["clip_rare"] for x in g])) if ep is not None else "-",
                     fmt(np.mean([x["clip_common"] for x in g])) if ep is not None else "-"])
    out.append(table("AVERAGED OVER SEEDS (mean \u00b1 std)",
                     ["alpha", "eps", "clipping", "rounds", "seeds", "global acc", "worst-10%", "client std",
                      "drop vs no-DP", "clip rare", "clip common"], rows))

text = "\n".join(out)
print(text)
with open(os.path.join(a.dir, "summary.txt"), "w") as f:
    f.write(text + "\n")
