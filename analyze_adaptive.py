import glob
import json
import os
import numpy as np
from scipy import stats

ALPHAS = ["iid", "1.0", "0.5", "0.1"]
EPS = ["8", "4", "1"]
LAB = {"iid": "IID", "1.0": "α = 1.0", "0.5": "α = 0.5", "0.1": "α = 0.1"}
NAME = {"fixed": "fixed C = 1.0", "median": "adaptive, median (γ = 0.5)", "q0.9": "adaptive, γ = 0.9"}
COLOR = {"fixed": "#9e9e9e", "median": "#4292c6", "q0.9": "#08306b"}


def e_key(e):
    return "inf" if e is None else f"{float(e):g}"


def mode_of(cfg):
    if cfg.get("clip") == "cliponly" or cfg.get("tag"):
        return None
    if cfg.get("epsilon") is None:
        return "fixed"
    if cfg.get("clip") != "adaptive":
        return "fixed" if cfg.get("max_grad_norm", 1.0) == 1.0 else None
    if cfg.get("accounting") != "v2":
        return None
    q = float(cfg.get("target_quantile", 0.5))
    return "median" if q == 0.5 else f"q{q:g}"


runs = {}
for f in glob.glob("results/*.json"):
    try:
        with open(f) as fh:
            d = json.load(fh)
    except ValueError:
        print(f"skipping unreadable file {f}")
        continue
    c = d.get("config", {})
    if f.endswith("_v2.json"): c["accounting"] = "v2"
    if f.endswith("_sev.json"): c["tag"] = "sev"
    m = mode_of(c)
    if c.get("rounds") != 30 or m is None:
        continue
    runs[(m, str(c["alpha"]), e_key(c["epsilon"]), int(c["seed"]))] = d
seeds = sorted({k[3] for k in runs})
modes = [m for m in ("fixed", "median", "q0.9") if any(k[0] == m and k[2] != "inf" for k in runs)]
modes += sorted({k[0] for k in runs if k[0] not in modes and k[2] != "inf"})


def clip_rates(r):
    h = {"rare": [0, 0], "common": [0, 0]}
    for c in r["clients"]:
        cnt = np.array(c["class_counts"], float)
        sh = cnt / cnt.sum()
        for k in range(10):
            g = "rare" if sh[k] < 0.10 else "common"
            h[g][0] += c["clip_hits"][k]
            h[g][1] += c["clip_seen"][k]
    hits = h["rare"][0] + h["common"][0]
    seen = h["rare"][1] + h["common"][1]
    return (hits / max(seen, 1) * 100,
            h["rare"][0] / max(h["rare"][1], 1) * 100,
            h["common"][0] / max(h["common"][1], 1) * 100)


def metrics(mode, a, e, s):
    r, b = runs.get((mode, a, e, s)), runs.get(("fixed", a, "inf", s))
    if r is None or b is None:
        return None
    acc = np.array([c["acc"] for c in r["clients"]]) * 100
    drops = np.array([(cb["acc"] - c["acc"]) * 100 for c, cb in zip(r["clients"], b["clients"])])
    skew = np.array([c["skew"] for c in r["clients"]])
    final_c = [c["clip_history"][-1] for c in r["clients"]] if mode != "fixed" else [1.0]
    allc, rare, common = clip_rates(r)
    pairs = []
    for c, cb in zip(r["clients"], b["clients"]):
        corr, tot = np.array(c["class_correct"], float), np.array(c["class_total"], float)
        corrb, totb = np.array(cb["class_correct"], float), np.array(cb["class_total"], float)
        for k in range(10):
            if tot[k] >= 5 and c["clip_seen"][k] > 0:
                pairs.append((c["clip_hits"][k] / c["clip_seen"][k] * 100,
                              (corrb[k] / totb[k] - corr[k] / tot[k]) * 100))
    return dict(collapsed=float(r["summary"]["global_acc"] < 0.15),
                glob=r["summary"]["global_acc"] * 100,
                drop=(b["summary"]["global_acc"] - r["summary"]["global_acc"]) * 100,
                worst=r["summary"]["worst10_acc"] * 100,
                wdrop=(b["summary"]["worst10_acc"] - r["summary"]["worst10_acc"]) * 100,
                spread=acc.std(), dstd=drops.std(), dmax=drops.max(),
                clipped=allc, rare=rare, common=common,
                C=float(np.median(final_c)), Cmin=float(np.min(final_c)), Cmax=float(np.max(final_c)),
                eps=max(c["epsilon_spent"] for c in r["clients"]),
                drops=drops, skew=skew, pairs=pairs)


ARRAYS = ("drops", "skew", "pairs")
agg = {}
for a in ALPHAS:
    for e in EPS:
        for mode in modes:
            ms = [m for m in (metrics(mode, a, e, s) for s in seeds) if m]
            if not ms:
                continue
            g = {k: np.mean([m[k] for m in ms]) for k in ms[0] if k not in ARRAYS}
            g.update({k + "_sd": np.std([m[k] for m in ms]) for k in ("drop", "wdrop", "dstd", "clipped")})
            g["n"] = len(ms)
            g["n_collapsed"] = int(sum(m["collapsed"] for m in ms))
            g["drops"] = np.concatenate([m["drops"] for m in ms])
            g["skew"] = np.concatenate([m["skew"] for m in ms])
            g["pairs"] = [q for m in ms for q in m["pairs"]]
            agg[(mode, a, e)] = g

out = []


def p(x=""):
    print(x)
    out.append(x)


p(f"RQ4: FIXED C = 1.0 vs ADAPTIVE QUANTILE CLIPPING  (mean over seeds {seeds}; accuracy in %, drops in points)")
p("settings: " + "; ".join(f"{m} = {NAME.get(m, m)}" for m in modes))
hdr = (f"{'alpha':>5} {'eps':>3} {'setting':>7} {'clipped':>8} {'global':>7} {'drop':>6} {'worst10':>8} "
       f"{'w-drop':>7} {'spread':>7} {'drop std':>9} {'max drop':>9} {'clip rare':>10} {'clip comm':>10} "
       f"{'final C median (min-max)':>25} {'eps spent':>10} {'collapsed':>10}")
p(hdr)
p("-" * len(hdr))
for a in ALPHAS:
    for e in EPS:
        for mode in modes:
            g = agg.get((mode, a, e))
            if g is None:
                continue
            cs = "1.00" if mode == "fixed" else f"{g['C']:.2f} ({g['Cmin']:.2f}-{g['Cmax']:.2f})"
            p(f"{a:>5} {e:>3} {mode:>7} {g['clipped']:7.1f}% {g['glob']:7.1f} {g['drop']:6.1f} {g['worst']:8.1f} "
              f"{g['wdrop']:7.1f} {g['spread']:7.1f} {g['dstd']:9.1f} {g['dmax']:9.1f} {g['rare']:9.1f}% "
              f"{g['common']:9.1f}% {cs:>25} {g['eps']:10.2f} {str(g['n_collapsed']) + '/' + str(g['n']):>10}")
    p("-" * len(hdr))
p("collapsed = runs whose final global accuracy is below 15% (training diverged to chance level)")

for E in ("8", "4"):
    p(f"\nDOSE-RESPONSE AT eps = {E}: does clipping less shrink the gap between clients?")
    p(f"{'alpha':>5} {'setting':>7} {'clipped':>8} {'global drop':>12} {'worst-10% drop':>15} "
      f"{'std of client drops':>20} {'clip rare / common':>19} {'collapsed':>10}")
    for a in ALPHAS:
        for mode in modes:
            g = agg.get((mode, a, E))
            if g is not None:
                p(f"{a:>5} {mode:>7} {g['clipped']:7.1f}% {g['drop']:12.1f} {g['wdrop']:15.1f} {g['dstd']:20.1f} "
                  f"{g['rare']:8.1f}% / {g['common']:4.1f}% {str(g['n_collapsed']) + '/' + str(g['n']):>10}")

p("\nDoes the privacy level matter now? Global drop at eps = 8 vs eps = 1:")
for a in ALPHAS:
    for mode in modes:
        if (mode, a, "8") in agg and (mode, a, "1") in agg:
            d8, d1 = agg[(mode, a, "8")]["drop"], agg[(mode, a, "1")]["drop"]
            p(f"  {a:>3} {mode:>7}: {d8:5.1f} -> {d1:5.1f}  (difference {d1 - d8:+.1f})")

for E in ("8", "4"):
  p(f"\nPer-client drops at eps = {E} (all alphas and seeds pooled):")
  pooled = {}
  for mode in modes:
    gs = [agg[(mode, a, E)] for a in ALPHAS if (mode, a, E) in agg]
    if not gs:
        continue
    d = np.concatenate([g["drops"] for g in gs])
    sk = np.concatenate([g["skew"] for g in gs]) * 100
    pooled[mode] = d
    rho, pv = stats.spearmanr(sk, d)
    p(f"  {NAME.get(mode, mode)}: n = {len(d)}, mean drop = {d.mean():.1f}, std = {d.std():.1f}, "
      f"skew vs drop rho = {rho:.2f} (p = {pv:.1e})")
    for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 100)]:
        m = (sk >= lo) & (sk < hi)
        if m.sum():
            p(f"      skew {lo:>2}-{hi:<3}%: n = {m.sum():>3}, mean drop = {d[m].mean():5.1f}, "
              f"std of drop = {d[m].std():4.1f}")
  for mode in modes:
    if mode != "fixed" and "fixed" in pooled and mode in pooled:
        lv = stats.levene(pooled["fixed"], pooled[mode])
        p(f"  spread of client drops, fixed vs {mode}: std {pooled['fixed'].std():.1f} vs "
          f"{pooled[mode].std():.1f} (Levene p = {lv.pvalue:.1e})")

  p(f"  RQ3 mechanism (eps = {E}): clip rate of a class on a client vs its accuracy drop")
  for mode in modes:
    pr = [q for a in ALPHAS if (mode, a, E) in agg for q in agg[(mode, a, E)]["pairs"]]
    if len(pr) > 10:
        xy = np.array(pr)
        rho, pv = stats.spearmanr(xy[:, 0], xy[:, 1])
        p(f"    {NAME.get(mode, mode)}: n pairs = {len(xy)}, rho = {rho:.2f} (p = {pv:.1e})")

os.makedirs("results", exist_ok=True)
with open("results/analysis_adaptive.txt", "w") as f:
    f.write("\n".join(out) + "\n")

FIG_EPS = "8"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
panels = [("clipped", "Share of examples clipped", "percentage"),
          ("drop", "Global accuracy drop", "percentage points"),
          ("wdrop", "Worst-10% accuracy drop", "percentage points"),
          ("dstd", "Std of per-client accuracy drops", "percentage points")]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
x = np.arange(len(ALPHAS))
w = 0.8 / max(len(modes), 1)
for ax, (k, title, unit) in zip(axes.flat, panels):
    for i, mode in enumerate(modes):
        gs = [agg.get((mode, a, FIG_EPS), {}) for a in ALPHAS]
        dead = [bool(g) and g["n_collapsed"] == g["n"] and k != "clipped" for g in gs]
        v = [np.nan if dd else g.get(k, np.nan) for g, dd in zip(gs, dead)]
        sd = [0 if dd else g.get(k + "_sd", 0) for g, dd in zip(gs, dead)]
        xs = x + (i - (len(modes) - 1) / 2) * w
        ax.bar(xs, v, w, yerr=sd, capsize=2, color=COLOR.get(mode, "#6a51a3"), label=NAME.get(mode, mode))
        for xx, dd in zip(xs, dead):
            if dd:
                ax.text(xx, 0.3, "collapsed", rotation=90, ha="center", va="bottom", fontsize=8,
                        color=COLOR.get(mode, "#6a51a3"))
    ax.set_title(title + f" (ε = {FIG_EPS})", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([LAB[a] for a in ALPHAS])
    ax.set_ylabel(unit)
    if k in ("clipped", "drop"):
        ax.set_ylim(0, 90); ax.set_yticks(np.arange(0, 91, 10))
    else:
        ax.set_ylim(0, 40); ax.set_yticks(np.arange(0, 41, 5))
h_, l_ = axes.flat[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=len(l_), frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=11)
os.makedirs("figures", exist_ok=True)
plt.tight_layout(rect=(0, 0, 1, 0.95))
plt.savefig("figures/rq4_fixed_vs_adaptive.png", dpi=200)
plt.close()
print("\nWritten: results/analysis_adaptive.txt, figures/rq4_fixed_vs_adaptive.png")
