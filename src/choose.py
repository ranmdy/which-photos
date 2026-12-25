# Labelling is slow, so which 30 photos are worth it? Three ways to choose, 5 repeats each:
#   random      any 30
#   least sure  10 at random, then twice the 10 photos the model is least sure about
#   different   30 photos that look as unlike each other as possible
# The model is a random forest that decides crack or not for single pixels.
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

DATA = Path("../03-crack-width/data/deepcrack")     # already downloaded for the crack project
SIZE = (272, 192)
PIXELS = 600            # pixels taken from each labelled photo, a third of them crack
BUDGET, REPEATS = 30, 5


def features(gray):
    """A few simple filters per pixel: brightness, how dark compared with the surroundings, edges."""
    g = gray.astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-3)
    out = [g]
    for s in (1, 2, 4, 8):
        soft = cv2.GaussianBlur(g, (0, 0), s)
        out += [soft, cv2.Laplacian(soft, cv2.CV_32F) * s * s]
        gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
        out.append(np.hypot(gx, gy) * s)
    for k in (9, 21, 41):
        out.append(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    return np.dstack(out)


def load(split):
    X, Y = [], []
    for p in sorted((DATA / f"{split}_img").glob("*.jpg")):
        img = cv2.imread(str(p), 0)
        lab = cv2.imread(str(DATA / f"{split}_lab" / (p.stem + ".png")), 0)
        if img.shape[0] > img.shape[1]:
            img, lab = img.T, lab.T
        X.append(features(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)).astype(np.float32))
        Y.append(cv2.resize(lab, SIZE, interpolation=cv2.INTER_AREA) > 127)
    return X, Y


def sample(x, y, rng):
    crack, rest = np.flatnonzero(y), np.flatnonzero(~y)
    a = rng.choice(crack, min(len(crack), PIXELS // 3), replace=False)
    b = rng.choice(rest, PIXELS - len(a), replace=False)
    i = np.concatenate([a, b])
    return x.reshape(-1, x.shape[2])[i], y.ravel()[i]


def train(chosen, X, Y, rng):
    parts = [sample(X[i], Y[i], rng) for i in chosen]
    model = RandomForestClassifier(60, min_samples_leaf=5, random_state=int(rng.integers(1e6)), n_jobs=1)
    return model.fit(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))


def chance(model, x, step=1):
    return model.predict_proba(x[::step, ::step].reshape(-1, x.shape[2]))[:, 1]


def looks(x):
    """One short description of a whole photo, for measuring how alike two photos are."""
    flat = x.reshape(-1, x.shape[2])
    return np.concatenate([flat.std(axis=0), np.percentile(flat, 95, axis=0), np.percentile(flat, 5, axis=0)])


def pick(way, X, Y, rng):
    n = len(X)
    if way == "random":
        return list(rng.choice(n, BUDGET, replace=False))
    if way == "different":
        D = np.array([looks(x) for x in X])
        D = (D - D.mean(axis=0)) / (D.std(axis=0) + 1e-6)
        chosen = [int(rng.integers(n))]
        while len(chosen) < BUDGET:
            gap = np.min([np.linalg.norm(D - D[c], axis=1) for c in chosen], axis=0)
            chosen.append(int(gap.argmax()))
        return chosen
    chosen = list(rng.choice(n, 10, replace=False))
    while len(chosen) < BUDGET:
        model = train(chosen, X, Y, rng)
        unsure = np.array([np.mean(1 - 2 * np.abs(chance(model, x, step=4) - 0.5)) for x in X])
        unsure[chosen] = -1
        chosen += list(np.argsort(unsure)[::-1][:10])
    return chosen


def job(args):
    way, seed = args
    rng = np.random.default_rng(seed)
    X, Y = TRAIN
    chosen = pick(way, X, Y, rng)
    model = train(chosen, X, Y, rng)
    # the cut-off is set on the labelled photos themselves, the test photos are never used for it
    p = np.concatenate([chance(model, X[i], 2) for i in chosen])
    t = np.concatenate([Y[i][::2, ::2].ravel() for i in chosen])
    cuts = np.arange(0.3, 0.96, 0.05)
    f = [2 * (t & (p > c)).sum() / (t.sum() + (p > c).sum()) for c in cuts]
    cut = cuts[int(np.argmax(f))]
    tp = fp = fn = 0
    each = []
    for x, y in zip(*TEST):
        m = chance(model, x, 2) > cut
        y = y[::2, ::2].ravel()
        a, b, c = (m & y).sum(), (m & ~y).sum(), (~m & y).sum()
        tp, fp, fn = tp + a, fp + b, fn + c
        each.append(2 * a / max(1, 2 * a + b + c))
    return {"way": way, "seed": seed, "f1_all_pixels": 2 * tp / (2 * tp + fp + fn), "f1_per_photo": np.mean(each),
            "crack_share": np.mean([Y[i].mean() for i in chosen]), "cut": cut}


def start():
    global TRAIN, TEST
    cv2.setNumThreads(1)
    TRAIN, TEST = load("train"), load("test")


if __name__ == "__main__":
    jobs = [(w, s) for w in ("random", "least sure", "different") for s in range(REPEATS)]
    with ProcessPoolExecutor(5, initializer=start) as pool:
        out = pd.DataFrame(pool.map(job, jobs))
    out.round(4).to_csv("results/repeats.csv", index=False)
    table = out.groupby("way", sort=False)[["f1_all_pixels", "f1_per_photo", "crack_share"]].agg(["mean", "std"]).round(3)
    table.to_csv("results/summary.csv")
    print(table.to_string())
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for k, (way, g) in enumerate(out.groupby("way", sort=False)):
        ax.plot([k] * len(g), g["f1_per_photo"], "o", color="0.5", alpha=0.7)
        ax.errorbar(k, g["f1_per_photo"].mean(), g["f1_per_photo"].std(), fmt="s", color="tab:red", capsize=6)
    ax.set_xticks(range(3), ["random", "least sure", "different"])
    ax.set_ylabel("F1 on the 237 test photos")
    ax.set_title("30 labelled photos, 5 repeats each (mean and spread in red)")
    fig.tight_layout()
    fig.savefig("figures/which_photos.png", dpi=150)
