import os
import numpy as np
import matplotlib.pyplot as plt

from data import load_fashion_mnist, make_clients, CLASS_NAMES

ALPHAS = ["iid", "1.0", "0.5", "0.1"]
N_CLIENTS = 20

train, _ = load_fashion_mnist()
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True)
colors = plt.cm.tab10(np.arange(10))
for ax, a in zip(axes, ALPHAS):
    clients = make_clients(train, N_CLIENTS, None if a == "iid" else float(a), seed=0)
    counts = np.array([c["counts"] for c in clients], dtype=float)
    shares = counts / counts.sum(1, keepdims=True)
    bottom = np.zeros(N_CLIENTS)
    for k in range(10):
        ax.bar(np.arange(N_CLIENTS), shares[:, k], bottom=bottom, color=colors[k],
               label=CLASS_NAMES[k], width=0.85)
        bottom += shares[:, k]
    ax.set_title("IID" if a == "iid" else f"\u03b1 = {a}")
    ax.set_xlabel("Client")
    ax.set_xticks(range(0, N_CLIENTS, 5))
axes[0].set_ylabel("Share of client's training data")
axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/data_splits.png", dpi=200, bbox_inches="tight")
print("saved figures/data_splits.png")
