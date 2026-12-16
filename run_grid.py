import sys
import subprocess

ALPHAS = ["iid", "1.0", "0.5", "0.1"]
EPSILONS = ["inf", "8", "4", "1"]

args = sys.argv[1:]
seeds = [0, 1, 2]
if "--seeds" in args:
    i = args.index("--seeds")
    seeds = [int(s) for s in args[i + 1].split(",")]
    args = args[:i] + args[i + 2:]

total = len(ALPHAS) * len(EPSILONS) * len(seeds)
n = 0
for seed in seeds:
    for alpha in ALPHAS:
        for eps in EPSILONS:
            n += 1
            print(f"\n[{n}/{total}]", flush=True)
            subprocess.run([sys.executable, "run.py", "--alpha", alpha, "--epsilon", eps,
                            "--seed", str(seed), "--brief"] + args, check=True)
print("done")
