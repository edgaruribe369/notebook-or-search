"""Learns the chance that a note will be needed (logistic regression on 10 plain columns, see features() in memory.py) from the practice projects only.
Usage: train.py KINDS[+task] SET ...     writes data/weights.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code')
from memory import replay, COLUMNS


def fit(X, y, w, ridge=1., steps=60):
    m, s = np.average(X[:, 1:], axis=0, weights=w), np.sqrt(np.average((X[:, 1:] - np.average(X[:, 1:], axis=0, weights=w)) ** 2, axis=0, weights=w)) + 1e-9
    Z = np.c_[X[:, 0], (X[:, 1:] - m) / s]; b = np.zeros(Z.shape[1]); R = np.eye(len(b)) * ridge; R[0, 0] = 0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ (w * (y - p)) - R @ b; H = (Z * (w * p * (1 - p))[:, None]).T @ Z + R; d = np.linalg.solve(H, g); d *= min(1, 3 / np.abs(d).max()); b += d
        if np.abs(d).max() < 1e-8: break
    out = b.copy(); out[1:] /= s; out[0] -= (b[1:] * m / s).sum(); return out


def data(sets, kinds, note):
    X, y, w, g = [], [], [], []
    for a, name in enumerate(sets):
        for d in replay(name, kinds, sample=60, note=note):
            for t in d['train']: X.append(t[0]); y.append(t[1]); w.append(t[2]); g.append(np.full(len(t[1]), a * 1000 + d['project']))
    return np.concatenate(X), np.concatenate(y).astype(float), np.concatenate(w), np.concatenate(g)


if __name__ == '__main__':
    kinds = sys.argv[1]; k, note = (kinds.split('+') + [None])[:2]
    X, y, w, g = data(sys.argv[2:], k, note); np.savez_compressed('raw/train_' + kinds + '.npz', X=X.astype(np.float32), y=y, w=w.astype(np.float32), g=g)
    # every data set weighs the same per need
    b = fit(X, y, w); W = json.load(open('data/weights.json')) if os.path.exists('data/weights.json') else {}
    W[kinds] = dict(w=b.tolist(), columns=COLUMNS, sets=sys.argv[2:], rows=len(y), needs=int(y.sum())); json.dump(W, open('data/weights.json', 'w'), indent=1)
    print(kinds, len(y), 'rows', int(y.sum()), 'needs'); [print(f'  {c:16s} {v:8.3f}   in standard deviations {v * X[:, i].std():6.2f}') for i, (c, v) in enumerate(zip(COLUMNS, b))]
