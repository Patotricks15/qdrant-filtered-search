"""Compare filtered Qdrant exact search with an independent NumPy ranking."""
import numpy as np

from common import SEED, api, collection, load_data, overlap, search


def main():
    data = load_data()
    rng = np.random.default_rng(SEED)
    values = rng.random(len(data["docs"]))
    payloads = [{"bucket": float(value)} for value in values]
    predicate = {"must": [{"key": "bucket", "range": {"lt": .05}}]}
    with collection(data["docs"], payloads=payloads) as name:
        api("PUT", f"/collections/{name}/index?wait=true",
            json={"field_name": "bucket", "field_schema": "float"})
        exact, _ = search(name, data["vectors"][:30], exact=True, query_filter=predicate)
        approx, _ = search(name, data["vectors"][:30], ef=64, query_filter=predicate)
        eligible = np.flatnonzero(values < .05)
        scores = data["vectors"][:30] @ data["docs"][eligible].T
        numpy_rank = [[(int(eligible[i]), float(row[i])) for i in np.argsort(-row)[:10]] for row in scores]
        exact_overlap = float(overlap(exact, numpy_rank).mean())
        if exact_overlap < .999:
            raise AssertionError(f"Qdrant exact and NumPy rankings disagree: {exact_overlap}")
        if not all(values[idx] < .05 for row in approx for idx, _ in row):
            raise AssertionError("An approximate result violates the predicate")
        print(f"Qdrant exact vs NumPy overlap@10: {exact_overlap:.4f}")
        print(f"Approximate vs exact overlap@10: {overlap(approx, exact).mean():.4f}")
        print(f"Mean number of returned points: {np.mean([len(row) for row in approx]):.2f}")


if __name__ == "__main__":
    main()
