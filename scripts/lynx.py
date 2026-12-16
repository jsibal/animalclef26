"""Final CzechLynx clustering from saved global and local feature caches."""
import os
from collections import Counter, defaultdict

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

from utils import CHECKPOINTS, DATASETS, RAW, extract_embeddings, numbered, read_csv

DATASET = "LynxID2025"
CACHE = DATASETS / "lynx_czechlynx_aliked_k100_disk0.9"
VOTES = (.55, .06, 1)
FINAL_CONFIG = ("111", .10, 80, .60, 0)


def prepare_embeddings():
    """Compute CzechLynx global vectors from the images and local checkpoint."""
    rows = [r for r in read_csv(RAW / "metadata.csv") if r["dataset"] == DATASET]
    folder = DATASETS / "lynx_pipeline"
    checkpoint = CHECKPOINTS / "miewid_lynx/miewid_lynx.pt"
    for split in ("train", "test"):
        selected = [r for r in rows if r["split"] == split]
        extract_embeddings(selected, checkpoint, folder / f"embeddings_{split}.npz",
                           "miewid", 512, batch_size=2)


def rerank(scores, k1=11, k2=3, original_weight=0.835):
    # Vážený Jaccard po rozšíření recipročních sousedů a průměrování k2 okolí.
    distance = 1 - scores
    np.fill_diagonal(distance, 0)
    n = len(scores)
    rank = np.argsort(distance, axis=1, kind="stable")
    # I při saturaci izotonické křivky má samotný dotaz v pořadí přednost.
    for i, order in enumerate(rank):
        position = int(np.flatnonzero(order == i)[0])
        order[1:position+1] = order[:position]
        order[0] = i
    k1 = min(k1, n-1)
    top = rank[:, :k1+1]
    short = rank[:, :int(round(k1/2))+1]

    def reciprocal(neighbors, i):
        forward = neighbors[i]
        forward = forward[(forward == i) | (scores[i, forward] > 0)]
        return set(map(int, forward[np.any(neighbors[forward] == i, axis=1)]))

    weights = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        seed = reciprocal(top, i)
        expanded = set(seed)
        for neighbor in seed:
            candidates = reciprocal(short, neighbor)
            if len(seed & candidates) > 2 * len(candidates) / 3:
                expanded.update(candidates)
        indices = sorted(expanded)
        values = np.exp(-distance[i, indices])
        weights[i, indices] = values / values.sum()
    if k2 > 1:
        topk = rank[:, :min(k2, n)]
        weights = np.array([weights[row[(row == i) | (scores[i, row] > 0)]].mean(axis=0)
                            for i, row in enumerate(topk)])
    # Oba řádky váží 1. Sjednocení je proto 2 minus součet minim.
    overlap = np.zeros((n, n), dtype=np.float32)
    for column in range(n):
        nodes = np.flatnonzero(weights[:, column])
        values = weights[nodes, column]
        overlap[np.ix_(nodes, nodes)] += np.minimum.outer(values, values)
    overlap = np.clip(overlap, 0, 1)
    result = original_weight * scores + (1 - original_weight) * overlap / (2 - overlap)
    result[scores <= 0] = 0
    np.fill_diagonal(result, 0)
    return result

def nearest(scores, k):
    scores = scores.copy()
    np.fill_diagonal(scores, -np.inf)
    return np.argsort(-scores, axis=1, kind="stable")[:, :min(k, len(scores) - 1)]

def calibrate(scores, labels, name):
    from sklearn.isotonic import IsotonicRegression

    if len(np.unique(labels)) != 2:
        raise ValueError(f"Kalibrace {name} potřebuje kladné i záporné dvojice")
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(scores, labels)

def make_graph(scores, k=47, threshold=0.50, min_common=2):
    directed = np.zeros(scores.shape, dtype=bool)
    directed[np.arange(len(scores))[:, None], nearest(scores, k)] = True
    mutual = directed & directed.T
    shared = mutual.astype(np.float32) @ mutual.astype(np.float32).T
    return np.where(mutual & (scores >= threshold) & (shared >= min_common), scores, 0)

def chinese_whispers(graph, seed=26, iterations=50):
    rng = np.random.default_rng(seed)
    labels = np.arange(len(graph))
    neighbors = [np.flatnonzero(row) for row in graph]
    used = np.asarray([i for i, adjacent in enumerate(neighbors) if len(adjacent)])
    for _ in range(iterations):
        changed = False
        for node in rng.permutation(used):
            votes = defaultdict(float)
            for other in neighbors[node]:
                votes[labels[other]] += float(graph[node, other])
            choice = max(votes, key=lambda x: (votes[x], x == labels[node], -x))
            if choice != labels[node]:
                labels[node] = choice
                changed = True
        if not changed:
            break
    return labels

def inputs():
    metadata = {r["image_id"]: r["identity"] for r in read_csv(RAW / "metadata.csv")}
    phase = {r["image_id"]: r["split"] for r in read_csv(CACHE / "calibration_manifest.csv")}
    with np.load(CACHE / "embeddings_train.npz") as data:
        ids = data["image_ids"].astype(str)
        train = data["features"]
    with np.load(CACHE / "embeddings_test.npz") as data:
        keys = data["image_ids"].astype(str)
        test = data["features"]
    y = np.array([metadata[k] for k in ids])
    tuning = np.array([phase[k] == "tuning" for k in ids])
    assert not set(y[tuning]) & set(y[~tuning])
    a, b = np.triu_indices(sum(~tuning), 1)
    cosine = train @ train.T
    cal = cosine[np.ix_(~tuning, ~tuning)]
    model = calibrate(cal[a, b], y[~tuning][a] == y[~tuning][b], "MiewID")
    scores = cosine[np.ix_(tuning, tuning)]
    local = {}
    for split, expected in (("tuning", ids[tuning]), ("test", keys)):
        for name in ("disk", "aliked"):
            with np.load(CACHE / f"{name}_{split}.npz") as data:
                assert np.array_equal(data["image_ids"].astype(str), expected)
                assert np.all(data["scores"] >= 0)
                local[name, split] = data["pairs"].T, data["scores"].astype(np.float32)
    return train, test, keys, y, tuning, scores, model, local

def branches(data, fit, final=False):
    train, test, keys, y, tuning, cosine, model, local = data
    labels = y[tuning]
    matrix = test @ test.T if final else cosine
    global_scores = model.predict(matrix.ravel()).reshape(matrix.shape).astype(np.float32)
    parts = [global_scores]
    for name in ("disk", "aliked"):
        (a, b), values = local[name, "tuning"]
        use = fit[a] & fit[b]
        iso = calibrate(values[use], labels[a[use]] == labels[b[use]], name)
        if final:
            (a, b), values = local[name, "test"]
        calibrated = np.full_like(matrix, -1)
        calibrated[a, b] = iso.predict(values)
        calibrated[b, a] = calibrated[a, b]
        parts.append(calibrated)
    return parts

def fuse(parts, weights):
    g, d, a = map(int, weights)
    glob, disk, aliked = parts
    scores = glob * g
    scores += d * np.maximum(disk, 0)
    scores += a * np.maximum(aliked, 0)
    return scores / (g + d * (disk >= 0) + a * (aliked >= 0)).astype(np.float32)

def evidence(cosine, reference):
    scores = np.column_stack([cosine[:, reference == n].max(axis=1) for n in np.unique(reference)])
    a, b = np.argsort(-scores, axis=1, kind="stable")[:, :2].T
    i = np.arange(len(a))
    return a, scores[i, a], scores[i, a] - scores[i, b]

def vote(labels, evidence, params):
    threshold, margin, minimum = params
    identities, scores, margins = evidence
    votes = defaultdict(Counter)
    for i in np.flatnonzero((scores >= threshold) & (margins >= margin)):
        votes[labels[i]][identities[i]] += 1
    mapped = labels.copy()
    for c, counts in votes.items():
        top = counts.most_common(2)
        if top[0][1] >= minimum and (len(top) == 1 or top[0][1] > top[1][1]):
            mapped[labels == c] = -1 - top[0][0]
    return mapped

def graph(scores, cfg):
    return chinese_whispers(make_graph(scores, *cfg[2:]))

def changed(scores, weight):
    if not weight:
        return scores
    ranked = rerank(scores, original_weight=1-weight)
    np.fill_diagonal(ranked, 1)
    return ranked

def final_labels(data, matrices, cfg, params):
    train, test, keys, y = data[:4]
    labels = graph(changed(fuse(matrices, cfg[0]), cfg[1]), cfg)
    result = vote(labels, evidence(test @ train.T, y), params)
    return numbered("LynxID2025", keys, result)

def predict(ids):
    data = inputs()
    tuning_cosine = data[5]
    matrices = branches(data, np.ones(len(tuning_cosine), dtype=bool), final=True)
    labels = final_labels(data, matrices, FINAL_CONFIG, VOTES)
    return {image_id: labels[image_id] for image_id in ids}


def predict_fresh(ids):
    """Cluster new CzechLynx embeddings with a train calibrated global graph."""
    folder = DATASETS / "lynx_pipeline"
    prepare_embeddings()
    with np.load(folder / "embeddings_train.npz") as archive:
        train_ids = archive["image_ids"].astype(str)
        train = archive["features"]
    with np.load(folder / "embeddings_test.npz") as archive:
        test_ids = archive["image_ids"].astype(str)
        test = archive["features"]
    if set(test_ids) != set(ids):
        raise ValueError("Lynx embedding IDs do not match test metadata")
    identities = {r["image_id"]: r["identity"] for r in read_csv(RAW / "metadata.csv")
                  if r["dataset"] == DATASET and r["split"] == "train"}
    truth = np.asarray([identities[i] for i in train_ids])
    a, b = np.triu_indices(len(train), 1)
    matches = truth[a] == truth[b]
    rng = np.random.default_rng(42)
    positive = np.flatnonzero(matches)
    negative = rng.choice(np.flatnonzero(~matches),
                          size=min(200000, int((~matches).sum())), replace=False)
    selected = np.concatenate((positive, negative))
    train_cosine = train @ train.T
    model = calibrate(train_cosine[a[selected], b[selected]],
                      matches[selected], "CzechLynx")
    matrix = model.predict((test @ test.T).ravel()).reshape(len(test), len(test)).astype(np.float32)
    # Global-only graph was checked against the available 946-image cache.
    labels = graph(matrix, ("100", 0, 24, .90, 2))
    joined = vote(labels, evidence(test @ train.T, truth), VOTES)
    result = numbered(DATASET, test_ids, joined)
    return {image_id: result[image_id] for image_id in ids}


if __name__ == "__main__":
    prepare_embeddings()
