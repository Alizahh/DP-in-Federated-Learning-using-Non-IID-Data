import json
import os
import subprocess
import sys

ALPHAS = ["iid", "1.0", "0.5", "0.1"]
SEEDS = [0, 1, 2]
EPSILONS = {"0.5": ["8", "4", "1"],
            "0.9": ["8"]}

args = sys.argv[1:]
dry = "--dry-run" in args

if "--test" in args:
    cmd = [sys.executable, "run.py", "--alpha", "0.1", "--epsilon", "4", "--clip", "adaptive",
           "--rounds", "2", "--eval_every", "1", "--out", "test_adaptive", "--force"]
    if dry:
        print("would run: python " + " ".join(cmd[1:]))
    else:
        subprocess.run(cmd, check=True)
        print("test done")
    sys.exit()

if "--both" in args:
    quantiles = ["0.5", "0.9"]
elif "--quantile" in args:
    quantiles = [f"{float(args[args.index('--quantile') + 1]):g}"]
else:
    quantiles = ["0.5"]


def result_path(alpha, eps, seed, q):
    suffix = ("_adaptive" if q == "0.5" else f"_adaptive-q{q}") + "_v2"
    return os.path.join("results", f"alpha-{alpha}_eps-{eps}_seed-{seed}_r30{suffix}.json")


def finished(path):
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            json.load(f)
        return True
    except ValueError:
        if not dry:
            os.remove(path)
        return False


for q in quantiles:
    epsilons = EPSILONS.get(q, ["4"])
    label = "median (gamma = 0.5)" if q == "0.5" else f"gamma = {q}"
    total = len(ALPHAS) * len(epsilons) * len(SEEDS)
    print(f"\nadaptive clipping, {label}: {total} runs", flush=True)
    n = 0
    for seed in SEEDS:
        for alpha in ALPHAS:
            for eps in epsilons:
                n += 1
                if finished(result_path(alpha, eps, seed, q)):
                    print(f"[{n}/{total}]  alpha={alpha} eps={eps} seed={seed}: already done, skipped")
                    continue
                print(f"\n[{n}/{total}]  alpha={alpha} eps={eps} seed={seed}  adaptive clipping, {label}",
                      flush=True)
                cmd = [sys.executable, "run.py", "--alpha", alpha, "--epsilon", eps, "--seed", str(seed),
                       "--clip", "adaptive", "--target_quantile", q, "--rounds", "30", "--brief"]
                if dry:
                    print("   would run: python " + " ".join(cmd[1:]))
                else:
                    subprocess.run(cmd, check=True)

print("done")
