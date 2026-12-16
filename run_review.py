import json
import os
import subprocess
import sys

ALPHAS = ["iid", "1.0", "0.5", "0.1"]
SEEDS = [0, 1, 2]

args = sys.argv[1:]
dry = "--dry-run" in args

if "--test" in args:
    tests = [
        ["--alpha", "0.1", "--epsilon", "inf", "--clip", "cliponly"],
        ["--alpha", "0.1", "--epsilon", "8", "--clip", "adaptive"],
    ]
    for t in tests:
        cmd = [sys.executable, "run.py", *t, "--rounds", "2", "--eval_every", "1",
               "--out", "test_review", "--force", "--brief"]
        print("running: python " + " ".join(cmd[1:]), flush=True)
        if not dry:
            subprocess.run(cmd, check=True)
    print("test done")
    sys.exit()

GROUPS = [
    ("A  clipping only (no noise)", ["--clip", "cliponly"], ["inf"], "_cliponly"),
    ("B  adaptive median, eps 8, corrected accounting", ["--clip", "adaptive"], ["8"], "_adaptive_v2"),
    ("C  fixed C=1, eps 4, severity logging", ["--tag", "sev"], ["4"], "_sev"),
]
if "--full" in args:
    GROUPS.append(("D  adaptive median, eps 4 and 1, corrected accounting",
                   ["--clip", "adaptive"], ["4", "1"], "_adaptive_v2"))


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


total = sum(len(ALPHAS) * len(SEEDS) * len(e) for _, _, e, _ in GROUPS)
n = 0
for label, extra, epsilons, suffix in GROUPS:
    print(f"\n{label}", flush=True)
    for seed in SEEDS:
        for alpha in ALPHAS:
            for eps in epsilons:
                n += 1
                name = f"alpha-{alpha}_eps-{eps}_seed-{seed}_r30{suffix}"
                path = os.path.join("results", name + ".json")
                if finished(path):
                    print(f"[{n}/{total}]  {name}: already done, skipped", flush=True)
                    continue
                cmd = [sys.executable, "run.py", "--alpha", alpha, "--epsilon", eps,
                       "--seed", str(seed), "--rounds", "30", "--brief", *extra]
                print(f"[{n}/{total}]  python " + " ".join(cmd[1:]), flush=True)
                if not dry:
                    subprocess.run(cmd, check=True)

print("done")
