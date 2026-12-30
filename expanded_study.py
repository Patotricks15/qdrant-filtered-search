"""Filtered ANN audit with controlled payloads and independently checked exact search."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from threadpoolctl import threadpool_limits

from common import ARCHIVES, BASE, DATA, api, collection, load_data, overlap, search

DATASETS = ("scifact", "nfcorpus")
PAYLOADS = ("uniform", "projection")
MODES = ("before", "after")
SCAN_THRESHOLDS = (10, 10000)
SEEDS = (2026, 2027, 2028)
FRACTIONS = (.01, .05, .1, .25, .5, 1.)
EFS = (32, 128)


def payload_values(docs: np.ndarray, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.random(len(docs))
    if kind == "projection":
        direction = rng.normal(size=docs.shape[1])
        direction /= np.linalg.norm(direction)
        order = np.argsort(docs @ direction, kind="stable")
        ranks = np.empty(len(order), dtype=int)
        ranks[order] = np.arange(len(order))
        return ranks / len(order)
    raise ValueError(f"Unknown payload kind: {kind}")


def verify_exact(docs: np.ndarray, queries: np.ndarray, values: np.ndarray,
                 fraction: float, rankings: list) -> dict:
    eligible = np.flatnonzero(values < fraction)
    if len(eligible) < 11 or len(rankings) != len(queries):
        raise ValueError("Too few eligible documents or missing rankings")
    if any(len(row) != 10 or len({idx for idx, _ in row}) != 10 for row in rankings):
        raise ValueError("Exact search did not return 10 distinct results")
    ids = np.asarray([[idx for idx, _ in row] for row in rankings], dtype=int)
    actual = np.asarray([[score for _, score in row] for row in rankings])
    if np.any((ids < 0) | (ids >= len(docs))) or np.any(values[ids] >= fraction):
        raise ValueError("Exact results contain ineligible document IDs")
    scores = queries @ docs[eligible].T
    expected = np.sort(np.partition(scores, -11, axis=1)[:, -11:], axis=1)[:, ::-1]
    score_by_id = np.sum(queries[:, None, :] * docs[ids], axis=2)
    error = float(max(np.max(np.abs(actual - expected[:, :10])), np.max(np.abs(actual - score_by_id))))
    if error > 1e-5:
        raise ValueError(f"Filtered exact scores disagree with NumPy: {error}")
    return {"max_score_error": error,
            "near_ties_at_10": int(np.count_nonzero(expected[:, 9] - expected[:, 10] <= 1e-6))}


def summarize(values: np.ndarray, seed: int) -> dict:
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Invalid query sample")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return {"mean": float(values.mean()), "query_bootstrap_95": np.quantile(means, [.025, .975]).tolist()}


def run_build(data: dict, kind: str, mode: str, scan: int, seed: int) -> dict:
    values = payload_values(data["docs"], kind, seed)
    payloads = [{"bucket": float(v)} for v in values]
    index = {"field_name": "bucket", "field_schema": "float"}
    rows = []
    with collection(data["docs"], payloads=payloads, hnsw={"full_scan_threshold": scan},
                    payload_index=index if mode == "before" else None) as name:
        if mode == "after":
            api("PUT", f"/collections/{name}/index?wait=true", json=index)
        for fraction in FRACTIONS:
            predicate = {"must": [{"key": "bucket", "range": {"lt": fraction}}]}
            exact, _ = search(name, data["vectors"], exact=True, query_filter=predicate)
            verified = verify_exact(data["docs"], data["vectors"], values, fraction, exact)
            for ef in EFS:
                found, seconds = search(name, data["vectors"], ef=ef, query_filter=predicate)
                for ranking in found:
                    ids = [idx for idx, _ in ranking]
                    if any(idx < 0 or idx >= len(values) or values[idx] >= fraction for idx in ids):
                        raise ValueError("Filtered approximate search returned an ineligible point")
                    if len(ids) != len(set(ids)) or len(ids) > 10:
                        raise ValueError("Invalid approximate ranking")
                recalls = overlap(found, exact)
                underfilled = np.asarray([len(row) < 10 for row in found], dtype=float)
                rows.append({"requested_fraction": fraction, "actual_fraction": float(np.mean(values < fraction)),
                             "eligible": int(np.sum(values < fraction)), "ef": ef,
                             "recall_at_10": summarize(recalls, seed),
                             "underfilled_fraction": summarize(underfilled, seed),
                             "mean_returned": float(np.mean([len(row) for row in found])),
                             "batch_seconds": seconds, "exact_validation": verified})
            print(f"{data['name']} {kind} {mode} scan={scan} seed={seed} fraction={fraction}", flush=True)
    return {"dataset": data["name"], "payload": kind, "index_timing": mode,
            "full_scan_threshold_kb": scan, "seed": seed, "n_queries": len(data["vectors"]), "rows": rows}


def plot_results(runs: list[dict], output: Path) -> None:
    for metric, filename, ylabel in (
        ("recall_at_10", "filtered-recall.png", "Recall of filtered exact top-10"),
        ("underfilled_fraction", "underfilled.png", "Fraction returning fewer than 10"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
        for ri, dataset in enumerate(DATASETS):
            for ci, kind in enumerate(PAYLOADS):
                ax = axes[ri, ci]
                for scan, style in ((10, "-"), (10000, "--")):
                    for mode, color in (("before", "tab:blue"), ("after", "tab:orange")):
                        selected = [r for r in runs if r["dataset"] == dataset and r["payload"] == kind
                                    and r["index_timing"] == mode and r["full_scan_threshold_kb"] == scan]
                        values = [[next(row for row in r["rows"] if row["requested_fraction"] == frac
                                        and row["ef"] == 128)[metric]["mean"] for r in selected]
                                  for frac in FRACTIONS]
                        ax.plot(FRACTIONS, [np.mean(v) for v in values], marker="o", linestyle=style,
                                color=color, label=f"{mode}, scan={scan} KB")
                        ax.fill_between(FRACTIONS, [min(v) for v in values], [max(v) for v in values],
                                        color=color, alpha=.08)
                ax.set(xscale="log", ylim=(-.02, 1.02), title=f"{dataset} / {kind}",
                       xlabel="Requested eligible fraction", ylabel=ylabel)
                ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("ef=128: mean and range over three payload seeds / builds")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, dataset in zip(axes, DATASETS, strict=True):
        for ef, color in ((32, "tab:blue"), (128, "tab:orange")):
            selected = [r for r in runs if r["dataset"] == dataset and r["payload"] == "uniform"
                        and r["index_timing"] == "after" and r["full_scan_threshold_kb"] == 10]
            vals = [[next(row for row in r["rows"] if row["requested_fraction"] == frac
                          and row["ef"] == ef)["recall_at_10"]["mean"] for r in selected] for frac in FRACTIONS]
            ax.plot(FRACTIONS, [np.mean(v) for v in vals], marker="o", color=color, label=f"ef={ef}")
        ax.set(xscale="log", ylim=(0, 1.02), title=dataset,
               xlabel="Requested eligible fraction", ylabel="Mean recall of filtered exact top-10")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("After-ingest index, 10 KB threshold: search-depth sensitivity")
    fig.tight_layout()
    fig.savefig(output / "ef-sensitivity.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if urlparse(BASE).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Use an isolated Qdrant instance bound to loopback")
    response = requests.get(BASE + "/", timeout=10)
    response.raise_for_status()
    server = response.json()
    if server.get("version") != "1.21.0":
        raise ValueError(f"Expected Qdrant 1.21.0, got {server}")
    config = {"datasets": DATASETS, "payloads": PAYLOADS, "modes": MODES, "scans_kb": SCAN_THRESHOLDS,
              "seeds": SEEDS, "fractions": FRACTIONS, "ef": EFS, "threads": args.threads,
              "archives": ARCHIVES,
              "embeddings": {d: hashlib.sha256((DATA / f"{d}.npz").read_bytes()).hexdigest() for d in DATASETS},
              "qdrant": server, "python": platform.python_version(), "numpy": np.__version__}
    config = json.loads(json.dumps(config))
    if args.output.exists() and any(args.output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {args.output}")
        if json.loads((args.output / "run-config.json").read_text()) != config:
            raise ValueError("Resume configuration does not match")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "run-config.json").write_text(json.dumps(config, indent=2) + "\n")
    runs = []
    with threadpool_limits(limits=args.threads):
        for dataset in DATASETS:
            data = load_data(dataset)
            for kind in PAYLOADS:
                for mode in MODES:
                    for scan in SCAN_THRESHOLDS:
                        for seed in SEEDS:
                            path = args.output / f"{dataset}-{kind}-{mode}-scan{scan}-seed{seed}.json"
                            if path.exists():
                                run = json.loads(path.read_text())
                                if (run["dataset"], run["payload"], run["index_timing"],
                                        run["full_scan_threshold_kb"], run["seed"], len(run["rows"])) != (
                                        dataset, kind, mode, scan, seed, len(FRACTIONS) * len(EFS)):
                                    raise ValueError(f"Invalid checkpoint: {path}")
                            else:
                                run = run_build(data, kind, mode, scan, seed)
                                temporary = path.with_suffix(".json.tmp")
                                temporary.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
                                temporary.replace(path)
                            runs.append(run)
    plot_results(runs, args.output)


if __name__ == "__main__":
    main()
