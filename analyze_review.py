import glob
import json
import os

import numpy as np
from scipy import stats

ALPHAS = ["iid", "1.0", "0.5", "0.1"]
SEEDS = [0, 1, 2]
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
out = []


def p(s=""):
    print(s)
    out.append(s)


def load(name):
    path = os.path.join("results", name)
    return json.load(open(path)) if os.path.exists(path) else None


def clipped_share(run):
    hits = sum(np.sum(c["clip_hits"]) for c in run["clients"])
    seen = sum(np.sum(c["clip_seen"]) for c in run["clients"])
    return hits / seen * 100


def rare_common(run, key):
    num = {"rare": 0.0, "common": 0.0}
    den = {"rare": 0.0, "common": 0.0}
    for c in run["clients"]:
        share = np.array(c["class_counts"], float) / c["n_train"]
        val, seen = np.array(c[key], float), np.array(c["clip_seen"], float)
        for grp, mask in (("rare", share < 0.10), ("common", share >= 0.10)):
            num[grp] += val[mask].sum()
            den[grp] += seen[mask].sum()
    return [num[g] / den[g] for g in ("rare", "common")]


p("1. CLIPPING ONLY (C = 1.0, no noise) vs DP-SGD with the same norm")
p("   drops in percentage points against the no-DP run with the same alpha and seed; mean over seeds")
p(f"{'alpha':>5} {'clip-only':>10} {'DP e=8':>8} {'DP e=4':>8} {'DP e=1':>8} {'worst10 clip':>13} {'worst10 DP4':>12} "
  f"{'spread clip':>12} {'spread DP4':>11} {'clipped clip':>13} {'clipped DP4':>12}")
for a in ALPHAS:
    rows = []
    for s in SEEDS:
        base = load(f"alpha-{a}_eps-inf_seed-{s}_r30.json")
        clip = load(f"alpha-{a}_eps-inf_seed-{s}_r30_cliponly.json")
        dp = {e: load(f"alpha-{a}_eps-{e}_seed-{s}_r30.json") for e in ("8", "4", "1")}
        if base is None or clip is None or any(v is None for v in dp.values()):
            continue
        b, c = base["summary"], clip["summary"]
        rows.append([(b["global_acc"] - c["global_acc"]) * 100,
                     *[(b["global_acc"] - dp[e]["summary"]["global_acc"]) * 100 for e in ("8", "4", "1")],
                     (b["worst10_acc"] - c["worst10_acc"]) * 100,
                     (b["worst10_acc"] - dp["4"]["summary"]["worst10_acc"]) * 100,
                     c["client_acc_std"] * 100, dp["4"]["summary"]["client_acc_std"] * 100,
                     clipped_share(clip), clipped_share(dp["4"])])
    if rows:
        m = np.mean(rows, axis=0)
        p(f"{a:>5} " + " ".join(f"{v:>{w}.1f}" for v, w in zip(m, [10, 8, 8, 8, 13, 12, 12, 11, 13, 12])))

p("\n   per-class drop of the global model, clipping only vs DP e=4 (mean over seeds)")
for a in ("iid", "0.1"):
    cl, dp = [], []
    for s in SEEDS:
        base = load(f"alpha-{a}_eps-inf_seed-{s}_r30.json")
        clip = load(f"alpha-{a}_eps-inf_seed-{s}_r30_cliponly.json")
        d4 = load(f"alpha-{a}_eps-4_seed-{s}_r30.json")
        if None in (base, clip, d4):
            continue
        b = np.array(base["global_class_acc"])
        cl.append((b - np.array(clip["global_class_acc"])) * 100)
        dp.append((b - np.array(d4["global_class_acc"])) * 100)
    if cl:
        cl, dp = np.mean(cl, 0), np.mean(dp, 0)
        p(f"   alpha {a}: Spearman rho over classes = {stats.spearmanr(cl, dp).statistic:.2f}")
        p("   " + "  ".join(f"{n}: {x:.0f}/{y:.0f}" for n, x, y in zip(CLASSES, cl, dp)))

p("\n2. CLIPPING SEVERITY: mean clipping factor min(1, C/||g||), rare / common classes")
p("   (1.0 = not cut, 0.2 = cut to 20 % of its length on average)")
for a in ALPHAS:
    line = [f"{a:>5}"]
    for label, pattern in (("clip only", f"alpha-{a}_eps-inf_seed-%d_r30_cliponly.json"),
                           ("DP e=4", f"alpha-{a}_eps-4_seed-%d_r30_sev.json")):
        vals = [rare_common(r, "clip_factor_sum") + rare_common(r, "clip_hits")
                for r in (load(pattern % s) for s in SEEDS) if r is not None]
        if vals:
            f_r, f_c, r_r, r_c = np.mean(vals, 0)
            line.append(f"{label}: factor {f_r:.2f} / {f_c:.2f}, clip rate {r_r*100:.1f} / {r_c*100:.1f} %")
    p("  ".join(line))

same = [abs(load(f"alpha-{a}_eps-4_seed-{s}_r30_sev.json")["summary"]["global_acc"]
            - load(f"alpha-{a}_eps-4_seed-{s}_r30.json")["summary"]["global_acc"]) * 100
        for a in ALPHAS for s in SEEDS
        if load(f"alpha-{a}_eps-4_seed-{s}_r30_sev.json") and load(f"alpha-{a}_eps-4_seed-{s}_r30.json")]
if same:
    p(f"   reproducibility: severity repeats vs original e=4 runs, max difference in global accuracy = {max(same):.2f} pp")

p("\n3. CLIP RATE / SEVERITY vs CLASS DROP, controlled for class difficulty (e = 4)")
p("   class difficulty = global accuracy of the class without DP; partial Spearman correlation")
rows = []
for f in glob.glob("results/*_eps-4_*_r30_sev.json"):
    run = json.load(open(f))
    base = load(os.path.basename(f).replace("eps-4", "eps-inf").replace("_sev", ""))
    if base is None:
        continue
    diff = np.array(base["global_class_acc"]) * 100
    for c, cb in zip(run["clients"], base["clients"]):
        corr, tot = np.array(c["class_correct"], float), np.array(c["class_total"], float)
        corr0 = np.array(cb["class_correct"], float)
        seen = np.array(c["clip_seen"], float)
        for k in range(10):
            if tot[k] >= 5 and seen[k] > 0:
                rows.append([run["config"]["alpha"] != "iid", k, (corr0[k] - corr[k]) / tot[k] * 100,
                             c["clip_hits"][k] / seen[k], 1 - c["clip_factor_sum"][k] / seen[k], diff[k]])
R = np.array(rows, dtype=float)


def partial(x, y, ctrl):
    rk = lambda v: stats.rankdata(v)
    X = np.column_stack([np.ones(len(x))] + [rk(c) for c in ctrl])
    res = lambda v: rk(v) - X @ np.linalg.lstsq(X, rk(v), rcond=None)[0]
    r = stats.pearsonr(res(x), res(y))
    return r.statistic, r.pvalue


if len(R):
    drop, rate, sev, diff = R[:, 2], R[:, 3], R[:, 4], R[:, 5]
    p(f"   n = {len(R)} client-class pairs")
    for name, v in (("clip rate", rate), ("severity (1 - factor)", sev)):
        raw = stats.spearmanr(v, drop)
        pc = partial(v, drop, [diff])
        noniid = R[:, 0] == 1
        pc_n = partial(v[noniid], drop[noniid], [diff[noniid]])
        within = [stats.spearmanr(v[R[:, 1] == k], drop[R[:, 1] == k]).statistic for k in range(10)]
        p(f"   {name:<22} raw rho = {raw.statistic:.2f}   controlled = {pc[0]:.2f} (p = {pc[1]:.1e})   "
          f"non-IID controlled = {pc_n[0]:.2f}   mean within-class rho = {np.nanmean(within):.2f}")

os.makedirs("results", exist_ok=True)
open("results/analysis_review.txt", "w").write("\n".join(out) + "\n")
print("\nWritten: results/analysis_review.txt")
