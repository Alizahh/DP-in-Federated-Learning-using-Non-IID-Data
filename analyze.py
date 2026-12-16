import glob, json, os
import numpy as np
from scipy import stats

ALPHAS = ["iid", "1.0", "0.5", "0.1"]
EPS = ["inf", "8", "4", "1"]
SEEDS = [0, 1, 2]
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def key(cfg):
    e = cfg["epsilon"]
    e = "inf" if e is None or (isinstance(e, float) and np.isinf(e)) or str(e) in ("inf", "Infinity") else str(int(e))
    return str(cfg["alpha"]), e, int(cfg["seed"])

runs = {}
for f in glob.glob("results/*_r30.json"):
    d = json.load(open(f))
    runs[key(d["config"])] = d
seeds = sorted({k[2] for k in runs})

def client_class_acc(c):
    corr, tot = np.array(c["class_correct"], float), np.array(c["class_total"], float)
    return corr, tot

out = []
def p(s=""):
    print(s); out.append(s)

p(f"RUNS FOUND: {len(runs)}  (seeds: {seeds})")
p("\nRQ1: SEED AVERAGES (mean ± std over seeds; accuracy in %, drop in points)")
hdr = f"{'alpha':>5} {'eps':>4} {'skew':>6} {'global':>12} {'worst-10%':>12} {'spread':>11} {'drop vs no-DP':>14} {'clip rare':>10} {'clip common':>11}"
p(hdr); p("-" * len(hdr))
rows1 = {}
for a in ALPHAS:
    for e in EPS:
        rs = [runs[(a, e, s)] for s in seeds if (a, e, s) in runs]
        g = np.array([r["summary"]["global_acc"] for r in rs]) * 100
        w = np.array([r["summary"]["worst10_acc"] for r in rs]) * 100
        sd = np.array([r["summary"]["client_acc_std"] for r in rs]) * 100
        sk = np.mean([np.mean([c["skew"] for c in r["clients"]]) for r in rs]) * 100
        if e != "inf":
            base = np.array([runs[(a, "inf", r["config"]["seed"])]["summary"]["global_acc"] for r in rs]) * 100
            dr = base - g
            cr = []
            for r in rs:
                h = {"rare": [0, 0], "common": [0, 0]}
                for c in r["clients"]:
                    cnt = np.array(c["class_counts"], float); sh = cnt / cnt.sum()
                    for k in range(10):
                        grp = "rare" if sh[k] < 0.10 else "common"
                        h[grp][0] += c["clip_hits"][k]; h[grp][1] += c["clip_seen"][k]
                cr.append([h[x][0] / max(h[x][1], 1) * 100 for x in ("rare", "common")])
            cr = np.array(cr)
            ds = f"{dr.mean():6.1f} ± {dr.std():3.1f}"
            c1, c2 = f"{cr[:,0].mean():5.1f}%", f"{cr[:,1].mean():5.1f}%"
        else:
            dr = None; ds, c1, c2 = "-", "-", "-"
        rows1[(a, e)] = dict(g=g, w=w, sd=sd, dr=dr)
        p(f"{a:>5} {e:>4} {sk:5.1f}% {g.mean():6.1f} ± {g.std():3.1f} {w.mean():6.1f} ± {w.std():3.1f} {sd.mean():5.1f} ± {sd.std():3.1f} {ds:>14} {c1:>10} {c2:>11}")
    p("-" * len(hdr))

p("\nRQ2: PER-CLIENT ACCURACY DROP vs CLIENT SKEW")
p("Each client compared with itself: accuracy without DP minus accuracy with DP (same alpha, same seed, same split).")
pc = []
for (a, e, s), r in runs.items():
    if e == "inf": continue
    base = runs[(a, "inf", s)]
    for c, cb in zip(r["clients"], base["clients"]):
        assert c["client"] == cb["client"] and c["class_counts"] == cb["class_counts"]
        pc.append((a, e, s, c["client"], c["skew"] * 100, cb["acc"] * 100, c["acc"] * 100, (cb["acc"] - c["acc"]) * 100))
pc_arr = np.array([x[4:] for x in pc], float)
p(f"{'eps':>4} {'n clients':>9} {'Spearman rho':>13} {'p-value':>9} {'slope (pts per 10% skew)':>25}")
rq2 = {}
for e in ["8", "4", "1"]:
    m = np.array([x[1] == e for x in pc])
    sk, dr = pc_arr[m, 0], pc_arr[m, 3]
    rho, pv = stats.spearmanr(sk, dr)
    sl = np.polyfit(sk, dr, 1)[0] * 10
    rq2[e] = (rho, pv, sl)
    p(f"{e:>4} {m.sum():>9} {rho:>13.2f} {pv:>9.1e} {sl:>25.2f}")
p("\nMean per-client drop by skew band (eps = 4, all alphas and seeds pooled):")
m = np.array([x[1] == "4" for x in pc])
bands = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
for lo, hi in bands:
    mm = m & (pc_arr[:, 0] >= lo) & (pc_arr[:, 0] < hi)
    if mm.sum():
        p(f"  skew {lo:>2}-{hi:<3}%: n = {mm.sum():>3}, mean drop = {pc_arr[mm,3].mean():5.1f} pts, worst drop = {pc_arr[mm,3].max():5.1f}")
p("\nWithin each alpha (eps = 4, seeds pooled): does skew still predict the drop?")
for a in ALPHAS:
    mm = np.array([x[1] == "4" and x[0] == a for x in pc])
    rho, pv = stats.spearmanr(pc_arr[mm, 0], pc_arr[mm, 3])
    p(f"  alpha {a:>3}: n = {mm.sum()}, rho = {rho:5.2f}, p = {pv:.1e}, mean drop = {pc_arr[mm,3].mean():5.1f}, max drop = {pc_arr[mm,3].max():5.1f}")

p("\nRQ2b: WHAT DOES PREDICT A CLIENT'S DROP? (eps = 4)")
rows2 = []
for (a, e, s), r in runs.items():
    if e != "4": continue
    b = runs[(a, "inf", s)]
    gd = (np.array(b["global_class_acc"]) - np.array(r["global_class_acc"])) * 100
    for c, cb in zip(r["clients"], b["clients"]):
        cnt = np.array(c["class_counts"], float); sh = cnt / cnt.sum()
        rows2.append((a, c["skew"] * 100, cb["acc"] * 100, (cb["acc"] - c["acc"]) * 100, (sh * gd).sum(), int(sh.argmax())))
R2 = np.array([x[1:5] for x in rows2], float)
rho, pv = stats.spearmanr(R2[:, 1], R2[:, 2])
p(f"  Client accuracy without DP vs its drop:           rho = {rho:5.2f}, p = {pv:.1e}  (clients that were already weak lose more)")
r_, pv = stats.pearsonr(R2[:, 3], R2[:, 2])
p(f"  Drop expected from class mix vs actual drop:      r   = {r_:5.2f}, p = {pv:.1e}")
p("    (expected drop = sum over classes of: client's share of class x global accuracy drop of that class)")
p("  Spread of client drops by skew band:")
for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 100)]:
    mm = (R2[:, 0] >= lo) & (R2[:, 0] < hi)
    p(f"    skew {lo:>2}-{hi:<3}%: n = {mm.sum():>3}, mean drop = {R2[mm,2].mean():5.1f}, std of drop = {R2[mm,2].std():4.1f}")
lv = stats.levene(R2[R2[:, 0] < 20, 2], R2[R2[:, 0] >= 60, 2])
p(f"    Levene test, skew <20% vs >=60%: p = {lv.pvalue:.1e}")
p("  Global per-class accuracy drop (points, mean over seeds):")
for a in ALPHAS:
    d = np.mean([(np.array(runs[(a, "inf", s)]["global_class_acc"]) - np.array(runs[(a, "4", s)]["global_class_acc"])) * 100 for s in seeds], 0)
    p(f"    {a:>3}: " + "  ".join(f"{CLASSES[k]} {d[k]:.0f}" for k in range(10)))
p("  alpha = 0.1: mean client drop by the client's main class:")
from collections import defaultdict
gm = defaultdict(list)
for x in rows2:
    if x[0] == "0.1": gm[CLASSES[x[5]]].append(x[3])
for k, v in sorted(gm.items(), key=lambda kv: -np.mean(kv[1])):
    p(f"    {k:<10} n = {len(v):>2}, mean drop = {np.mean(v):5.1f}")

p("\nRQ3: CLIPPING RATE vs ACCURACY DROP, per (client, class)")
p("For every client and class: clip rate of that class on that client (with DP) vs the client's accuracy drop on that class.")
cc = []
for (a, e, s), r in runs.items():
    if e == "inf": continue
    base = runs[(a, "inf", s)]
    for c, cb in zip(r["clients"], base["clients"]):
        cnt = np.array(c["class_counts"], float); sh = cnt / cnt.sum()
        corr, tot = client_class_acc(c); corrb, totb = client_class_acc(cb)
        for k in range(10):
            if tot[k] >= 5 and c["clip_seen"][k] > 0:
                cc.append((a, e, c["clip_hits"][k] / c["clip_seen"][k] * 100, (corrb[k] / totb[k] - corr[k] / tot[k]) * 100, sh[k] * 100))
cc_arr = np.array([x[2:] for x in cc], float)
p(f"{'eps':>4} {'n pairs':>8} {'rho(clip, drop)':>16} {'p-value':>9} {'rho(class share, clip)':>23}")
rq3 = {}
for e in ["8", "4", "1"]:
    m = np.array([x[1] == e for x in cc])
    rho, pv = stats.spearmanr(cc_arr[m, 0], cc_arr[m, 1])
    rho2, _ = stats.spearmanr(cc_arr[m, 2], cc_arr[m, 0])
    rq3[e] = (rho, pv)
    p(f"{e:>4} {m.sum():>8} {rho:>16.2f} {pv:>9.1e} {rho2:>23.2f}")

os.makedirs("results", exist_ok=True)
open("results/analysis.txt", "w").write("\n".join(out) + "\n")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs("figures", exist_ok=True)
labels = {"iid": "IID", "1.0": "α = 1.0", "0.5": "α = 0.5", "0.1": "α = 0.1"}
colE = {"8": "#9ecae1", "4": "#4292c6", "1": "#08306b"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

clip_g, clip_w = {}, {}
for a in ALPHAS:
    g, w = [], []
    for s in SEEDS:
        fn = f"results/alpha-{a}_eps-inf_seed-{s}_r30_cliponly.json"
        b = runs.get((a, "inf", s))
        if os.path.exists(fn) and b is not None:
            c = json.load(open(fn))["summary"]
            g.append((b["summary"]["global_acc"] - c["global_acc"]) * 100)
            w.append((b["summary"]["worst10_acc"] - c["worst10_acc"]) * 100)
    if g:
        clip_g[a], clip_w[a] = np.array(g), np.array(w)
have_clip = len(clip_g) == len(ALPHAS)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(4); wdt = 0.2 if have_clip else 0.26
off = [-1.5, -0.5, 0.5, 1.5] if have_clip else [-1, 0, 1]
for i, e in enumerate(["8", "4", "1"]):
    d = [rows1[(a, e)]["dr"] for a in ALPHAS]
    ax[0].bar(x + off[i] * wdt, [v.mean() for v in d], wdt, yerr=[v.std() for v in d], capsize=3, color=colE[e], label=f"ε = {e}")
    wd = [rows1[(a, "inf")]["w"] - rows1[(a, e)]["w"] for a in ALPHAS]
    ax[1].bar(x + off[i] * wdt, [v.mean() for v in wd], wdt, yerr=[v.std() for v in wd], capsize=3, color=colE[e], label=f"ε = {e}")
if have_clip:
    for k, dd in ((0, clip_g), (1, clip_w)):
        ax[k].bar(x + off[3] * wdt, [dd[a].mean() for a in ALPHAS], wdt, yerr=[dd[a].std() for a in ALPHAS],
                  capsize=3, color="white", edgecolor="#555555", hatch="///", label="clipping only, no noise")
for a_, t_ in zip(ax, ["Global accuracy drop vs no-DP", "Worst-10% clients: accuracy drop vs no-DP"]):
    a_.set_xticks(x); a_.set_xticklabels([labels[a] for a in ALPHAS]); a_.set_ylabel("Drop (percentage points)"); a_.set_title(t_, fontsize=12)
    a_.set_ylim(0, 40); a_.set_yticks(range(0, 41, 5))
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=len(l_), frameon=False, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=(0, 0, 1, 0.92)); plt.savefig("figures/rq1_drop_by_alpha.png", dpi=200); plt.close()

colA = {"iid": "#000000", "1.0": "#ff8c00", "0.5": "#800000", "0.1": "#1e90d6"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
data = [[x[3] for x in rows2 if x[0] == a] for a in ALPHAS]
ax[0].boxplot(data, widths=0.5, medianprops=dict(color="black"))
for i, d in enumerate(data):
    ax[0].scatter(np.random.default_rng(i).normal(i + 1, 0.06, len(d)), d, s=10, alpha=0.75, color=colA[ALPHAS[i]])
ax[0].set_xticks(range(1, 5)); ax[0].set_xticklabels([labels[a] for a in ALPHAS])
ax[0].set_ylabel("Client accuracy drop (points)"); ax[0].set_title("Per-client drop under DP (ε = 4)", fontsize=12)
for a in ALPHAS:
    mm = np.array([x[0] == a for x in rows2])
    ax[1].scatter(R2[mm, 3], R2[mm, 2], s=14, alpha=0.8, color=colA[a], label=labels[a])
lim = [min(R2[:, 2:4].min(), 0), R2[:, 2:4].max() + 2]
ax[1].plot(lim, lim, "k--", lw=1)
ax[1].set_xlabel("Drop expected from client's class mix (points)"); ax[1].set_ylabel("Actual client drop (points)")
ax[1].set_title(f"Class mix explains who loses most, r = {r_:.2f}", fontsize=12)
ax[1].legend(frameon=False, fontsize=11, markerscale=2.5, handletextpad=0.3)
plt.tight_layout(); plt.savefig("figures/rq2_client_drops.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
m = np.array([x[1] == "4" for x in cc])
ax[0].scatter(cc_arr[m, 2], cc_arr[m, 0], s=6, alpha=0.25, color="#4292c6")
ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xlabel("Class share on client (%)"); ax[0].set_ylabel("Clip rate (%)")
ax[0].set_title("Rarer classes are clipped more (ε = 4)", fontsize=12)
bins = np.arange(0, 101, 10); cb = np.digitize(cc_arr[m, 0], bins) - 1
mids, mean_d, se_d = [], [], []
for b in range(10):
    mm = cb == b
    if mm.sum() >= 40:
        mids.append(bins[b] + 5); mean_d.append(cc_arr[m, 1][mm].mean()); se_d.append(cc_arr[m, 1][mm].std() / np.sqrt(mm.sum()))
ax[1].errorbar(mids, mean_d, yerr=se_d, fmt="o-", color="#08306b", capsize=3)
ax[1].set_xlabel("Clip rate of class on client (%)"); ax[1].set_ylabel("Class accuracy drop (points)")
ax[1].set_title(f"Higher clip rate → larger accuracy drop, ρ = {rq3['4'][0]:.2f}", fontsize=12)
plt.tight_layout(); plt.savefig("figures/rq3_clipping_vs_drop.png", dpi=200); plt.close()
print("\nFigures written to figures/")
