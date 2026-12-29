"""Independent Qdrant research pilot."""
from __future__ import annotations
import argparse
import os
import re
import subprocess
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from common import SEED, api, collection, load_data, metrics, overlap, search, wait_indexed, write_result


def filters(data, output):
    rng = np.random.default_rng(SEED)
    draws = rng.random(len(data["docs"]))
    payloads = [{"bucket": float(x)} for x in draws]
    rows = []
    index = {"field_name": "bucket", "field_schema": "float"}
    for mode in ("index_before_ingest", "index_after_ingest"):
        with collection(data["docs"], payloads=payloads,
                        payload_index=index if mode == "index_before_ingest" else None) as name:
            if mode == "index_after_ingest":
                api("PUT", f"/collections/{name}/index?wait=true", json=index)
            for fraction in (.01, .05, .1, .25, .5, 1.0):
                predicate = {"must": [{"key": "bucket", "range": {"lt": fraction}}]}
                exact, _ = search(name, data["vectors"], exact=True, query_filter=predicate)
                found, seconds = search(name, data["vectors"], ef=64, query_filter=predicate)
                rows.append({"mode": mode, "requested_fraction": fraction,
                             "actual_fraction": float(np.mean(draws < fraction)),
                             "overlap10": float(overlap(found, exact).mean()),
                             "mean_returned": float(np.mean([len(row) for row in found])),
                             "fraction_underfilled": float(np.mean([len(row) < 10 for row in found])),
                             "ms_per_query": 1000 * seconds / len(found)})
                print("filter", rows[-1], flush=True)
    def draw(path):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for mode in ("index_before_ingest", "index_after_ingest"):
            part = [r for r in rows if r["mode"] == mode]
            for ax, metric in zip(axes, ("overlap10", "fraction_underfilled", "ms_per_query"), strict=True):
                ax.plot([r["actual_fraction"] for r in part], [r[metric] for r in part], marker="o", label=mode)
        for ax, ylabel in zip(axes, ("Recall of filtered exact top-10", "Queries returning < 10 points",
                                     "Batch elapsed / query (ms)"), strict=True):
            ax.set(xlabel="Eligible fraction", ylabel=ylabel)
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
    write_result(output, {"dataset": data["name"], "rows": rows, "seed": SEED}, draw)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("scifact", "nfcorpus"), default="scifact")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    filters(load_data(args.dataset), args.output)
