# From Chat Logs to Fraud Signals

DSAN 6000 (Big Data and Cloud Computing) final project by Oluwatosin Ayokunle.

A PySpark medallion pipeline (bronze → silver → gold) over the expanded Banking77 dataset (1,175,670 bank-chatbot messages) that classifies each message into one of 77 intents with Spark MLlib, maps intents to fraud-risk tiers, and monitors the hourly high-risk share.

- **Final report:** `index.qmd`, rendered to `docs/` (HTML website and PDF)
- **Pipeline code:** `src/` (`01_ingest.py` → `02_eda.py` → `03_model.py` → `04_gold.py`, plus analysis scripts)
- **Intent → risk-tier configuration:** `config/dim_intent.csv`
- **Results:** `outputs/` (CSV query results and figures; `outputs/cluster/` holds the run on a 3-worker Spark cluster)
- **Earlier milestones:** `proposal/`, `reports/`; slides in `presentation/`

## Running

Locally (PySpark 4.x, Java 17), with the CSV downloaded to `data/raw/`:

```bash
cd src && python 01_ingest.py && python 02_eda.py && python 03_model.py && python 04_gold.py
```

On a Spark standalone cluster with S3 access:

```bash
export OUT_BUCKET=s3a://<your-bucket>/banking77
./run_cluster.sh
```

The input is read from `s3a://dsan6000-final/banking77/banking77_expanded.csv`.

To rebuild the report: `quarto render` (output in `docs/`).
