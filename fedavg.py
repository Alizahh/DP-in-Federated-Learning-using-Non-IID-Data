import math
import time
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import NUM_CLASSES
from model import SmallCNN


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def per_sample_grad_norms(model):
    sq = None
    for p in model.parameters():
        gs = getattr(p, "grad_sample", None)
        if p.requires_grad and gs is not None:
            s = gs.reshape(gs.shape[0], -1).pow(2).sum(1)
            sq = s if sq is None else sq + s
    return sq.sqrt()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = np.zeros(NUM_CLASSES)
    total = np.zeros(NUM_CLASSES)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        for c in range(NUM_CLASSES):
            m = y == c
            total[c] += m.sum().item()
            correct[c] += (pred[m] == c).sum().item()
    acc = correct.sum() / max(total.sum(), 1)
    return acc, correct, total


class Client:
    def __init__(self, cid, data, cfg, device):
        self.cid = cid
        self.n_train = len(data["train"])
        self.counts = data["counts"]
        self.device = device
        self.cfg = cfg
        self.test_loader = DataLoader(data["test"], batch_size=512)
        self.clip_hits = np.zeros(NUM_CLASSES)
        self.clip_seen = np.zeros(NUM_CLASSES)
        self.factor_sum = np.zeros(NUM_CLASSES)
        self.norm_sum = np.zeros(NUM_CLASSES)

        model = SmallCNN().to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
        loader = DataLoader(data["train"], batch_size=cfg["batch_size"], shuffle=True)

        mode = cfg.get("clip", "fixed")
        self.cliponly = mode == "cliponly"
        self.dp = cfg["epsilon"] is not None and not self.cliponly
        self.private = self.dp or self.cliponly
        self.adaptive = self.dp and mode == "adaptive"
        self.steps = 0
        self.clip_history = []
        if self.cliponly:
            from opacus import PrivacyEngine
            self.engine = PrivacyEngine(accountant="rdp")
            model, optimizer, loader = self.engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=loader,
                noise_multiplier=0.0,
                max_grad_norm=cfg["max_grad_norm"],
            )
        elif self.dp:
            from opacus import PrivacyEngine
            self.engine = PrivacyEngine(accountant="rdp")
            model, optimizer, loader = self.engine.make_private_with_epsilon(
                module=model,
                optimizer=optimizer,
                data_loader=loader,
                target_epsilon=cfg["epsilon"],
                target_delta=cfg["delta"],
                epochs=cfg["rounds"] * cfg["local_epochs"],
                max_grad_norm=cfg["max_grad_norm"],
            )
        self.model, self.optimizer, self.loader = model, optimizer, loader
        self.C = cfg["max_grad_norm"]
        if self.adaptive:
            self._setup_adaptive()

    def _setup_adaptive(self):
        cfg = self.cfg
        self.sigma = float(self.optimizer.noise_multiplier)
        self.m = float(getattr(self.optimizer, "expected_batch_size", None) or cfg["batch_size"])
        self.sigma_b = max(self.m / 20.0, 2.0 * self.sigma)
        self.sigma_delta = (self.sigma ** -2 - self.sigma_b ** -2) ** -0.5
        self.optimizer.noise_multiplier = self.sigma_delta
        self.C = cfg.get("clip_init", 0.1)
        self.optimizer.max_grad_norm = self.C
        self.gamma = cfg.get("target_quantile", 0.5)
        self.eta_c = cfg.get("clip_lr", 0.2)

    def base_module(self):
        return self.model._module if self.private else self.model

    def train(self, global_state):
        self.base_module().load_state_dict(global_state)
        self.model.train()
        for _ in range(self.cfg["local_epochs"]):
            for x, y in self.loader:
                if len(y) == 0:
                    continue
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                loss = F.cross_entropy(self.model(x), y)
                loss.backward()
                if self.private:
                    norms = per_sample_grad_norms(self.model)
                    nrm = norms.detach().cpu().numpy()
                    clipped = nrm > self.C
                    ys = y.cpu().numpy()
                    np.add.at(self.clip_hits, ys, clipped)
                    np.add.at(self.clip_seen, ys, 1)
                    np.add.at(self.factor_sum, ys, np.minimum(1.0, self.C / np.maximum(nrm, 1e-12)))
                    np.add.at(self.norm_sum, ys, nrm)
                self.optimizer.step()
                self.steps += 1
                if self.adaptive:
                    unclipped = float((~clipped).sum())
                    b = (unclipped + np.random.normal(0.0, self.sigma_b)) / self.m
                    self.C = float(np.clip(self.C * math.exp(-self.eta_c * (b - self.gamma)), 1e-3, 1e3))
                    self.optimizer.max_grad_norm = self.C
        self.clip_history.append(self.C)
        return copy.deepcopy(self.base_module().state_dict())

    def epsilon_spent(self):
        if not self.dp:
            return float("inf")
        if not self.adaptive:
            return self.engine.get_epsilon(self.cfg["delta"])
        try:
            from opacus.accountants import RDPAccountant
            acc = RDPAccountant()
            acc.history = [(self.sigma, q, n) for (_, q, n) in self.engine.accountant.history]
            return acc.get_epsilon(self.cfg["delta"])
        except Exception:
            from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
            orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))
            q = 1.0 / len(self.loader)
            steps = self.cfg["rounds"] * self.cfg["local_epochs"] * len(self.loader)
            rdp = compute_rdp(q=q, noise_multiplier=self.sigma, steps=steps, orders=orders)
            return float(get_privacy_spent(orders=orders, rdp=rdp, delta=self.cfg["delta"])[0])


def fedavg(states, weights):
    total = float(sum(weights))
    avg = {}
    for k in states[0]:
        avg[k] = sum(s[k].float() * (w / total) for s, w in zip(states, weights))
    return avg


def run_fl(clients_data, global_test, cfg, device="cpu", log=print):
    set_seed(cfg["seed"])
    t0 = time.time()
    clients = [Client(i, d, cfg, device) for i, d in enumerate(clients_data)]
    global_model = SmallCNN().to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    test_loader = DataLoader(global_test, batch_size=1024)

    history = []
    for r in range(1, cfg["rounds"] + 1):
        states = [c.train(global_state) for c in clients]
        global_state = fedavg(states, [c.n_train for c in clients])
        if r % cfg["eval_every"] == 0 or r == cfg["rounds"]:
            global_model.load_state_dict(global_state)
            acc, _, _ = evaluate(global_model, test_loader, device)
            history.append((r, acc))
            log(f"  round {r:3d}/{cfg['rounds']}  global test acc = {acc:.4f}  ({time.time() - t0:.0f}s)")

    global_model.load_state_dict(global_state)
    g_acc, g_correct, g_total = evaluate(global_model, test_loader, device)
    per_client = []
    for c in clients:
        acc, correct, total = evaluate(global_model, c.test_loader, device)
        per_client.append({
            "client": c.cid,
            "n_train": c.n_train,
            "class_counts": c.counts.tolist(),
            "acc": acc,
            "class_correct": correct.tolist(),
            "class_total": total.tolist(),
            "clip_hits": c.clip_hits.tolist(),
            "clip_seen": c.clip_seen.tolist(),
            "clip_factor_sum": c.factor_sum.tolist(),
            "grad_norm_sum": c.norm_sum.tolist(),
            "epsilon_spent": c.epsilon_spent(),
            "clip_history": c.clip_history,
            "noise": ({"sigma": c.sigma, "sigma_delta": c.sigma_delta, "sigma_b": c.sigma_b,
                       "accounting": "v2"} if c.adaptive else None),
        })

    return {
        "config": cfg,
        "global_acc": g_acc,
        "global_class_acc": (g_correct / np.maximum(g_total, 1)).tolist(),
        "history": history,
        "clients": per_client,
        "seconds": time.time() - t0,
    }
