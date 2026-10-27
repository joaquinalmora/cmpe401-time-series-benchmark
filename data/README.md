# Prepared time-series data

FordA train/test and Jena Climate are downloaded and inspected. Original data is unchanged and ignored by Git. [Source URLs, integrity hashes, counts, and anomalies](../reports/data-audit.json). [Setup results](../reports/setup-smoke-2026-09-25.md).

Verify with `.venv/bin/python scripts/prepare_data.py --check` from the project root. A fresh setup can run without `--check` to retrieve the data.
