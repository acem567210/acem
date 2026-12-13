"""Original arithmetic examples, not image inference or model training."""

import math


def cosine(u, v):
    if len(u) != len(v) or not u:
        raise ValueError("Expected nonempty vectors of equal length")
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu == 0 or nv == 0:
        raise ValueError("Zero vector has no cosine direction")
    return sum(a * b for a, b in zip(u, v)) / (nu * nv)


def softmax(scores, temperature=1.0):
    if not scores or temperature <= 0:
        raise ValueError("Nonempty scores and positive temperature required")
    if not math.isfinite(temperature) or not all(math.isfinite(s) for s in scores):
        raise ValueError("Scores and temperature must be finite")
    maximum = max(scores)
    values = [math.exp((s - maximum) / temperature) for s in scores]
    total = sum(values)
    return [v / total for v in values]


def rank_k(ranks, k):
    if not ranks or k < 1 or int(k) != k or any(r < 1 or int(r) != r for r in ranks):
        raise ValueError("Positive integer ranks and k required")
    return sum(r <= k for r in ranks) / len(ranks)


def mrr(ranks):
    if not ranks or any(r < 1 or int(r) != r for r in ranks):
        raise ValueError("Positive integer ranks required")
    return sum(1 / r for r in ranks) / len(ranks)


def average_precision(relevance):
    """Full binary ranking; ties already resolved; all true positives included."""
    if any(r not in (0, 1) for r in relevance):
        raise ValueError("Relevance must be binary")
    positive_count = sum(relevance)
    if positive_count == 0:
        raise ValueError("This example excludes queries with no relevant item")
    found = 0
    precision_sum = 0.0
    for rank, relevant in enumerate(relevance, start=1):
        if relevant:
            found += 1
            precision_sum += found / rank
    return precision_sum / positive_count


def evidence_states(observable, compatible):
    if not 0 <= observable <= 1 or not 0 <= compatible <= 1:
        raise ValueError("Both inputs must be in [0, 1]")
    return {
        "unknown": 1 - observable,
        "support": observable * compatible,
        "contradict": observable * (1 - compatible),
    }


def gradient_steps(learning_rate=0.1, updates=2):
    x, target, weight = 2.0, 6.0, 1.0
    history = []
    for i in range(updates + 1):
        prediction = weight * x
        history.append((i, weight, prediction, (prediction - target) ** 2))
        if i < updates:
            gradient = 2 * (prediction - target) * x
            weight -= learning_rate * gradient
    return history


def verify_identity_splits(records):
    identity_split = {}
    for record in records:
        identity, split = record["vehicle_id"], record["split"]
        if identity in identity_split and identity_split[identity] != split:
            raise ValueError(f"Identity leakage: {identity}")
        identity_split[identity] = split
    return True


def toy_retrieval():
    query = [1.0, 0.0]
    gallery = {
        "A": [[0.6, 0.8], [1.0, 0.0]],
        "B": [[0.8, 0.6], [0.2, math.sqrt(0.96)]],
        "C": [[0.0, 1.0], [-1.0, 0.0]],
    }
    front = {key: cosine(query, views[0]) for key, views in gallery.items()}
    fused = {key: sum(cosine(query, v) for v in views) / len(views)
             for key, views in gallery.items()}
    # Equal scores are resolved by the existing insertion order, never by truth.
    return (sorted(front.items(), key=lambda x: x[1], reverse=True),
            sorted(fused.items(), key=lambda x: x[1], reverse=True))


def main():
    print("TEACHING NUMBERS ONLY - no image data, no trained model")
    print("cosine((3,4),(4,3)) =", round(cosine([3, 4], [4, 3]), 6))
    print("softmax([2,1,0]) =", [round(x, 6) for x in softmax([2, 1, 0])])
    print("gradient history (step, weight, prediction, loss):")
    for row in gradient_steps():
        print(tuple(round(v, 6) for v in row))
    ranks = [1, 2, 4, 5]
    print("Rank-1, Rank-3, Rank-5:", [rank_k(ranks, k) for k in (1, 3, 5)])
    print("MRR =", mrr(ranks))
    print("AP at relevant positions 1,3,4 =", round(average_precision([1, 0, 1, 1, 0]), 6))
    print("states (a=0.8,c=0.25) =", {k: round(v, 6) for k, v in evidence_states(0.8, 0.25).items()})
    front, fused = toy_retrieval()
    print("front ranking =", front)
    print("mean-score ranking =", fused)


if __name__ == "__main__":
    main()
