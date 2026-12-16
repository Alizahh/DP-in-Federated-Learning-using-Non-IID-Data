import numpy as np

from data import CLASS_NAMES

RARE_SHARE = 0.10


def table(title, headers, rows):
    cols = list(zip(*([headers] + rows))) if rows else [[h] for h in headers]
    w = [max(len(str(x)) for x in col) for col in cols]
    line = "+" + "+".join("-" * (x + 2) for x in w) + "+"
    fmt = lambda r: "| " + " | ".join(str(v).rjust(x) for v, x in zip(r, w)) + " |"
    out = [f"\n{title}", line, fmt(headers), line] + [fmt(r) for r in rows] + [line]
    return "\n".join(out)


def pct(x):
    return f"{100 * x:.1f}%"


def clip_rates(res):
    if res["config"]["epsilon"] is None and res["config"].get("clip") != "cliponly":
        return None
    hits = {"all": 0.0, "rare": 0.0, "common": 0.0}
    seen = {"all": 0.0, "rare": 0.0, "common": 0.0}
    for c in res["clients"]:
        counts = np.array(c["class_counts"], float)
        share = counts / max(counts.sum(), 1)
        h, s = np.array(c["clip_hits"]), np.array(c["clip_seen"])
        rare = share < RARE_SHARE
        for key, mask in (("all", np.ones(10, bool)), ("rare", rare), ("common", ~rare)):
            hits[key] += h[mask].sum()
            seen[key] += s[mask].sum()
    return {k: hits[k] / seen[k] if seen[k] else float("nan") for k in hits}


def run_report(res, show_clients=True):
    cfg, s = res["config"], res["summary"]
    cliponly = cfg.get("clip") == "cliponly"
    dp = cfg["epsilon"] is not None or cliponly
    skews = [c["skew"] for c in res["clients"]]
    sizes = [c["n_train"] for c in res["clients"]]
    eps_spent = [c["epsilon_spent"] for c in res["clients"]]
    cr = clip_rates(res)

    parts = []
    parts.append(table("RUN SETTINGS",
        ["alpha", "epsilon", "seed", "rounds", "clients", "mean skew", "client size min-max"],
        [[cfg["alpha"], "clip only (no noise)" if cliponly else (cfg["epsilon"] if dp else "inf (no DP)"), cfg["seed"], cfg["rounds"],
          len(sizes), pct(np.mean(skews)), f"{min(sizes)}-{max(sizes)}"]]))

    parts.append(table("ACCURACY",
        ["global acc", "mean client acc", "worst-10% clients", "client acc std", "time"],
        [[pct(s["global_acc"]), pct(s["mean_client_acc"]), pct(s["worst10_acc"]),
          pct(s["client_acc_std"]), f"{res['seconds']:.0f}s"]]))
    if dp:
        parts.append(table("PRIVACY AND CLIPPING",
            ["eps spent", "clip rate (all)", "clip rate rare classes", "clip rate common classes"],
            [[f"{min(eps_spent):.2f}-{max(eps_spent):.2f}", pct(cr["all"]),
              pct(cr["rare"]), pct(cr["common"])]]))

    if show_clients:
        rows = []
        for c in sorted(res["clients"], key=lambda c: c["skew"]):
            counts = np.array(c["class_counts"])
            top = int(counts.argmax())
            seen = sum(c["clip_seen"])
            rows.append([c["client"], c["n_train"], pct(c["skew"]),
                         f"{CLASS_NAMES[top]} ({pct(counts[top] / counts.sum())})",
                         pct(c["acc"]), pct(sum(c["clip_hits"]) / seen) if dp and seen else "-"])
        parts.append(table("PER CLIENT (sorted by skew)",
                           ["client", "train size", "skew", "main class (share)", "accuracy", "clip rate"], rows))

        rows = []
        for k in range(10):
            hits = sum(c["clip_hits"][k] for c in res["clients"])
            seen = sum(c["clip_seen"][k] for c in res["clients"])
            rows.append([CLASS_NAMES[k], pct(res["global_class_acc"][k]),
                         pct(hits / seen) if dp and seen else "-"])
        parts.append(table("PER CLASS (global test set)", ["class", "accuracy", "clip rate"], rows))

    return "\n".join(parts)
