import argparse
import json
import logging
import os
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)

import numpy as np
import torch

from data import load_fashion_mnist, make_clients, class_skew
from fedavg import run_fl
from report import run_report


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--alpha", default="iid")
    p.add_argument("--epsilon", default="inf")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--clients", type=int, default=20)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--local_epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--clip", default="fixed", choices=["fixed", "adaptive", "cliponly"],
                   help="fixed clipping norm, adaptive median clipping (Andrew et al. 2021), "
                        "or cliponly = clipping without noise (ablation, use with --epsilon inf)")
    p.add_argument("--target_quantile", type=float, default=0.5)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--device", default="cpu", help="cpu or mps")
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="", help="extra text added to the result file name")
    p.add_argument("--force", action="store_true", help="re-run even if the result file exists")
    p.add_argument("--brief", action="store_true", help="only print settings + results tables")
    return p.parse_args()


def summarise(res):
    accs = np.array([c["acc"] for c in res["clients"]])
    k = max(1, int(np.ceil(0.1 * len(accs))))
    return {
        "global_acc": res["global_acc"],
        "mean_client_acc": accs.mean(),
        "worst10_acc": np.sort(accs)[:k].mean(),
        "client_acc_std": accs.std(),
    }


def main():
    a = parse()
    alpha = None if a.alpha == "iid" else float(a.alpha)
    eps = None if a.epsilon == "inf" else float(a.epsilon)
    cfg = dict(alpha=a.alpha, epsilon=eps, seed=a.seed, n_clients=a.clients,
               rounds=a.rounds, local_epochs=a.local_epochs, batch_size=a.batch_size,
               lr=a.lr, max_grad_norm=a.max_grad_norm, delta=a.delta,
               eval_every=a.eval_every, clip=a.clip, target_quantile=a.target_quantile,
               tag=a.tag)
    if a.clip == "adaptive":
        cfg["accounting"] = "v2"

    os.makedirs(a.out, exist_ok=True)
    name = f"alpha-{a.alpha}_eps-{a.epsilon}_seed-{a.seed}_r{a.rounds}"
    if a.clip == "adaptive" and eps is not None:
        name += "_adaptive" if a.target_quantile == 0.5 else f"_adaptive-q{a.target_quantile:g}"
        name += "_v2"
    elif a.clip == "cliponly":
        name += "_cliponly"
    if a.max_grad_norm != 1.0 and a.clip != "adaptive":
        name += f"_C{a.max_grad_norm:g}"
    if a.tag:
        name += f"_{a.tag}"
    path = os.path.join(a.out, name + ".json")
    if os.path.exists(path) and not a.force:
        print(f"skip {name}")
        return

    print(name)
    train, test = load_fashion_mnist()
    clients = make_clients(train, a.clients, alpha, seed=a.seed)
    skews = [class_skew(c["counts"]) for c in clients]

    res = run_fl(clients, test, cfg, device=a.device)
    for c, s in zip(res["clients"], skews):
        c["skew"] = s
    res["summary"] = summarise(res)

    with open(path, "w") as f:
        json.dump(res, f, default=float)
    print(run_report(res, show_clients=not a.brief))
    with open(os.path.join(a.out, name + ".txt"), "w") as f:
        f.write(run_report(res, show_clients=True) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    main()
