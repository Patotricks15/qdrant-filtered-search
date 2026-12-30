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

## Expanded study

The expanded experiment uses both SciFact and NFCorpus, three payload seeds, two synthetic payload constructions, two payload-index creation orders, two full-scan thresholds and two `ef` values. It executes **48 collection builds and 576 filtered-search conditions**:

- **Uniform payloads** are independent random values. **Projection payloads** rank document vectors along a seeded random direction, creating metadata correlated with one embedding-space projection. Neither represents real production metadata.
- A float payload index is created either **before ingestion** or **after ingestion and HNSW indexing**. Each pair of conditions uses the same payload seed; Qdrant's internal index-building randomness is not controlled.
- The full-scan threshold is set to **10 or 10,000 KB** while the indexing threshold remains at 1 KB. The latter threshold configuration is not a claim that the rest of the server uses production defaults, and the query planner's actual execution path is not observed directly.
- The predicate accepts approximately 1%, 5%, 10%, 25%, 50% or 100% of the corpus, with actual eligible counts recorded. Search uses `ef=32` and `ef=128`.

For every filter, independent NumPy cosine calculations check all exact Qdrant top-10 scores, returned IDs and predicate eligibility. Approximate results are also checked for eligibility. Report recall against the filtered exact ranking, returned counts and the fraction of queries returning fewer than ten results; batch elapsed time per query is not a latency percentile. Intervals bootstrap held-out queries within a build; ranges in figures reflect three payload seeds/builds, not confidence intervals.

### Selected results

The table gives mean recall and underfilled-query fraction across three builds at a requested 5% eligible fraction and `ef=128`. The payload index was created **after** vector indexing and the full-scan threshold was **10 KB**:

| Dataset | Payload | Recall@10 | Underfilled |
|---|---|---:|---:|
| SciFact | uniform | 0.021 | 100% |
| NFCorpus | uniform | 0.032 | 100% |
| SciFact | projection | 0.704 | 0% |
| NFCorpus | projection | 0.840 | 0% |

For the same uniform-payload conditions with the payload index created **before** ingestion, mean recall was 1.000 and underfill was 0% for both datasets. With the threshold set to 10,000 KB, recall was 1.000 and underfill 0% for both index orders in these selected uniform-payload conditions. Changing `ef` from 32 to 128 did not alter the uniform-payload numbers above; it did increase mean recall in the projection-payload conditions from 0.530 to 0.704 on SciFact and from 0.649 to 0.840 on NFCorpus. These contrasts are specific to the tested configurations and cannot identify the query planner's execution path.

All 288 filtered exact query batches were independently checked; the maximum score discrepancy was `3.71e-7`. There were 416 query/filter/build instances whose tenth and eleventh NumPy scores differed by at most `1e-6`, so boundary ties remain relevant to recall interpretation.

![Filtered recall](results/expanded/filtered-recall.png)
![Underfilled queries](results/expanded/underfilled.png)
![Search-depth sensitivity](results/expanded/ef-sensitivity.png)

[Per-build results and run configuration](results/expanded/)

### Interpretation and limitations

Both collections are small biomedical datasets using one embedding model. Synthetic payloads, especially one random projection, cannot represent all real metadata–vector correlations. Queries and documents are reused across builds; changing the payload seed also changes index construction, so build differences cannot be attributed solely to payload randomness. Query bootstrap intervals condition on the data, index and payload; comparisons are exploratory and uncorrected for multiplicity. Near-ties at the exact top-10 boundary can alter overlap and are counted in the results. The study does not establish a general Qdrant planner rule or production recall, throughput or latency.

### Reproduce the expanded study

Prepare both datasets, then start a dedicated local server:

```bash
python download_data.py
python prepare.py --dataset scifact --output data/scifact.npz --threads 3
python prepare.py --dataset nfcorpus --output data/nfcorpus.npz --threads 3
docker run --rm --name qdrant-research --cpus=3 --memory=3g \
  -e QDRANT__TELEMETRY_DISABLED=true -p 127.0.0.1:16333:6333 qdrant/qdrant:v1.21.0
```

In another terminal:

```bash
python -m unittest -v
QDRANT_URL=http://127.0.0.1:16333 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 \
  python expanded_study.py --output reproduced-expanded --threads 3
```

Each completed collection build is checkpointed atomically. Repeat the same command with `--resume` to continue; a changed configuration is rejected. The script requires a loopback server and deletes only its own randomly named collections. Stop the dedicated server after the experiment. The run configuration records dataset and embedding hashes, seeds and server version.

## Pilot limitations

Payloads are synthetic and independent of semantic relevance. The deliberately low full-scan threshold and index creation timing strongly influence the query planner and HNSW behavior; results are not default-Qdrant or production claims. Returned-count shortfalls are reported separately.

All reported latency values are one batch wall-clock measurement divided by the number of queries, including network/serialization overhead, not per-query latency percentiles. The shared host may introduce noise. There are no confidence intervals. Public data and model weights have their own licenses and are not included here.

## Reproduce the pilot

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
