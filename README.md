# Filtered Approximate Vector Search in Qdrant

An independent research pilot using public data and an actual local Qdrant server. This is an exploratory evaluation, not a production benchmark.

## Research question

How do filter selectivity and payload-index creation order affect filtered ANN recall?

## Method

Assign each document a seeded uniform synthetic numeric payload. For eligible fractions near 1%, 5%, 10%, 25%, 50%, and 100%, compare filtered HNSW at ef=64 to exact Qdrant search using the identical predicate. Compare creating the float payload index before ingest with creating it afterwards. The explicitly low full_scan_threshold is 10 KB.

Dataset: [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact), 5,183 documents and 300 judged test queries unless a subset is stated above. Embeddings use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, mean pooling and L2 normalization. Document encoding truncates at 256 tokens. Test qrels provide graded relevance; nDCG and recall are measured at document level. Qdrant v1.21.0 used m=16 and ef_construct=100 unless varied. All indexing was complete before evaluation. The indexing threshold was 1 KB and the full-scan threshold was 10 KB, so these are not default-planner settings.

## Results

index_before_ingest at 0.7% eligible: recall **1.000**, underfilled queries 0.0% | index_before_ingest at 9.5% eligible: recall **0.996**, underfilled queries 0.0% | index_after_ingest at 0.7% eligible: recall **0.101**, underfilled queries 100.0% | index_after_ingest at 9.5% eligible: recall **0.463**, underfilled queries 0.0%.

As a separate check on 30 queries and a fresh index built with the payload index added after ingestion, Qdrant's filtered exact top-10 had 100% overlap with an independent NumPy cosine ranking. The approximate search averaged 0.01 recall and returned two results per query at the 5% requested filter in that check. These numbers depend on the deliberately low planner threshold and stochastic index construction.

![Study results](results/figure.png)

[Full measured results](results/summary.json)

## Limitations

Payloads are synthetic and independent of semantic relevance. The deliberately low full-scan threshold and index creation timing strongly influence the query planner and HNSW behavior; results are not default-Qdrant or production claims. Returned-count shortfalls are reported separately.

All reported latency values are one batch wall-clock measurement divided by the number of queries, including network/serialization overhead, not per-query latency percentiles. The shared host may introduce noise. There are no confidence intervals. Public data and model weights have their own licenses and are not included here.

## Reproduce

Python 3.12 and CPU were used. Download and hash-check the public BEIR files, then create embeddings using the pinned model revision:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python download_data.py
python prepare.py --dataset scifact --output data/scifact.npz --threads 3
```

In another terminal, launch the pinned server bound to localhost. The container is temporary; the experiment creates and deletes only its own randomly named collections:

```bash
docker run --rm --name qdrant-research --cpus=3 --memory=4g \
  -e QDRANT__TELEMETRY_DISABLED=true -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.21.0
```

Then run the study. It refuses to overwrite a nonempty output directory:

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 python study.py --output reproduced-results
```

For the independent filtered-exact check, run `python validate_filtered_exact.py` while the server is running.

For quantization, optionally set `QDRANT_CONTAINER=qdrant-research` to measure collection-directory allocated disk bytes using `docker exec` and `du -sB1`; otherwise disk size is reported as null. Use `QDRANT_URL` only to explicitly select another Qdrant endpoint. Never point experiments at a shared or production server.

## References

- [Qdrant indexing documentation](https://qdrant.tech/documentation/manage-data/indexing/).
- [Thakur et al., BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663).
