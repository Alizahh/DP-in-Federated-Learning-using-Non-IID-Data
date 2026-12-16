import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

NUM_CLASSES = 10
CLASS_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_fashion_mnist(root="./data"):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    return train, test


def split_iid(labels, n_clients, rng):
    idx = rng.permutation(len(labels))
    return [arr.tolist() for arr in np.array_split(idx, n_clients)]


def split_dirichlet(labels, n_clients, alpha, rng, min_size=100):
    labels = np.asarray(labels)
    for _ in range(1000):
        client_idx = [[] for _ in range(n_clients)]
        for c in range(NUM_CLASSES):
            idx_c = rng.permutation(np.where(labels == c)[0])
            shares = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(shares) * len(idx_c)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx_c, cuts)):
                client_idx[k].extend(part.tolist())
        if min(len(ci) for ci in client_idx) >= min_size:
            return [rng.permutation(ci).tolist() for ci in client_idx]
    raise RuntimeError("Could not find a split with min_size per client; lower min_size.")


def make_clients(train_set, n_clients, alpha, seed, test_frac=0.2):
    rng = np.random.default_rng(seed)
    labels = train_set.targets.numpy()
    if alpha is None:
        parts = split_iid(labels, n_clients, rng)
    else:
        parts = split_dirichlet(labels, n_clients, alpha, rng)

    clients = []
    for idx in parts:
        n_test = max(1, int(len(idx) * test_frac))
        test_idx, train_idx = idx[:n_test], idx[n_test:]
        counts = np.bincount(labels[train_idx], minlength=NUM_CLASSES)
        clients.append({
            "train": Subset(train_set, train_idx),
            "test": Subset(train_set, test_idx),
            "counts": counts,
        })
    return clients


def class_skew(counts):
    p = counts / counts.sum()
    return 0.5 * np.abs(p - 1.0 / NUM_CLASSES).sum()
