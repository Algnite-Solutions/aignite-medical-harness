# Preparing MIMIC queries without changing NAS data

Reference embeddings and query preparation are separate. A frozen AMA image can
only use the existing client if its exact byte SHA maps to a readable prepared
server image. Preparing missing queries does not insert test images into Qdrant
or require reference re-encoding.

`python -m ama.medheb_preparation` provides four explicit stages. The inventory
and staging commands do not read targets, report text, evaluation labels or private
provenance. Outputs contain restricted image/subject identifiers: keep them in
ignored local storage or protected DGX project storage, never commit them.

## 1. Inventory the released images

Run inside the AMA environment:

```bash
python -m ama.medheb_preparation inventory /path/to/frozen/dataset \
  --output local_data/medheb/query-preparation/inventory.json
```

This requires single-turn MIMIC episodes with `image-<DICOM-ID>` evidence IDs.
It hashes only their visible image files and rejects files escaping the dataset.
No images or standard answers are sent to a model provider.

## 2. Stage byte-identical queries on DGX SSD

Copy `src/ama/medheb_preparation.py` and the private inventory to the DGX project.
The file can run standalone using Python's standard library for staging/auditing.
Use the actual source paths and a separate SSD output directory:

```bash
python3 prepare_queries.py stage inventory.json \
  --raw-root /mnt/nas/data/raw/mimic-cxr-jpg-2.1.0 \
  --existing-source /path/to/existing/prepared/query/root \
  --existing-lookup /path/to/catalog/query_lookup.json \
  --output /home/aignitelab/projects/cwb/medembed/vector-service/state/query-source
```

The command reads original metadata and split CSVs to resolve identity, then reads
unpacked JPEGs or the appropriate patient ZIP. Every image must match the frozen
AMA SHA. It copies to a temporary SSD file, checks the hash, and atomically publishes
it. A mismatch fails instead of assigning a misleading mapping. Reruns verify and
reuse already copied files. Existing files with wrong hashes are never overwritten.

Every previously mapped query is copied and verified as well, preserving existing
clients. The output includes `query_lookup.json`, `query_inventory.json` and an
aggregate `preparation.json`. Both NAS source trees are opened read-only; the tool
rejects an output nested in either source tree. Choose SSD storage explicitly.

## 3. Audit query/reference isolation before deployment

```bash
python3 prepare_queries.py audit state/query-source/query_inventory.json \
  --catalog state/corpus/corpus.sqlite3 --output isolation-audit.json
```

The catalog is opened in SQLite read-only mode. Success requires nonempty MIMIC
reference data, every query in the original test split, no overlapping query
patients or image hashes, and only train/train_reference gallery entries.
This checks the MIMIC catalog, not patient independence across all other sources.

After success, back up the service's compose configuration and catalog lookup.
Bind the complete SSD cache to the API's existing `/source` target as **read-only**,
replace the project lookup atomically, and recreate only your API container using
its full existing compose stack. Do not change NAS files, teacher containers,
reference collections, reference vectors or the API protocol. Preserve Qdrant.
Check the merged mount configuration in memory; expanded compose config may
contain credentials and must not be printed or committed.

On the current deployment the SSD mount is part of `compose.multi.yaml`, applied
last after `compose.yaml` and `compose.query-gpu.yaml`. `run-service.sh` keeps this
three-file stack. Wait for the API's actual ready log and successful `/health`
before any batch query; a running container alone is not readiness.

Copy the verified lookup into AMA's ignored local storage and set
`MEDHEB_QUERY_LOOKUP`, `MEDHEB_SEARCH_URL`, and `MEDHEB_SEARCH_KEY_FILE` as usual.
The mapping belongs to image bytes; it must not be inferred from an arbitrary ID.

## 4. Verify every image against the real service

```bash
python -m ama.medheb_preparation live /path/to/frozen/dataset \
  --output local_data/medheb/query-preparation/live-audit.json --top-k 3
```

This runs real scoped MIMIC/xray searches for all released image views, without an
LLM. It checks the actual client contract and independently excludes the query's
patient, byte hash and decoded RGB pixel hash from returned training results.
An empty result is marked failed for this readiness check. The saved output keeps
counts/timings and identifiers, without report text or credentials.

Readiness is checked before the batch. Transport, authentication or client setup
errors stop it early. The output resumes only for identical image inputs and top_k;
failed rows remain failures. To retry after fixing an issue, use a new output file
and preserve the failed audit. An audit is not a claim of clinical retrieval quality.
