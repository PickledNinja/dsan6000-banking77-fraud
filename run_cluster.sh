#!/usr/bin/env bash
# Run the full Banking77 pipeline on the HW7 Spark cluster
# (master process on your main EC2 instance + worker EC2 instances).
#
# Prerequisites (= HW7 setup): start-master.sh -h <private-ip> is running, the
# workers are connected (check http://<master>:8080), and the Python env has
# pyspark + pandas (e.g. the HW7 repo's `uv` environment).
#
# Usage, from this project folder on the master EC2 instance:
#   export OUT_BUCKET=s3a://<your-bucket>/banking77   # an S3 bucket you own
#   ./run_cluster.sh                                  # or: PYTHON="uv run --project ~/dsan6000-hw07 python" ./run_cluster.sh
set -euo pipefail
: "${OUT_BUCKET:?set OUT_BUCKET, e.g. export OUT_BUCKET=s3a://my-bucket/banking77}"

export SPARK_MASTER="${SPARK_MASTER:-spark://$(hostname -I | awk '{print $1}'):7077}"
export HADOOP_AWS_VERSION="${HADOOP_AWS_VERSION:-3.5.0}"     # same as the HW7 notebook
export BANKING77_INPUT=s3a://dsan6000-final/banking77/banking77_expanded.csv
export BANKING77_DATA="$OUT_BUCKET"
export PYTHONUNBUFFERED=1
export MODEL_PROFILE="${MODEL_PROFILE:-cluster}"   # A, B, C, G only (D/E/F were run locally)
PY=${PYTHON:-python}

echo "Spark master: $SPARK_MASTER   output: $OUT_BUCKET"
mkdir -p outputs/cluster_logs
echo "step,seconds" > outputs/cluster_logs/timings.csv
for step in 01_ingest 02_eda 03_model 04_gold; do
  echo "=== $step  $(date +%T)"
  start=$(date +%s)
  (cd src && $PY "$step.py") 2>&1 | tee "outputs/cluster_logs/$step.log"
  echo "$step,$(( $(date +%s) - start ))" >> outputs/cluster_logs/timings.csv
done
cat outputs/cluster_logs/timings.csv
# bundle everything the report needs (CSV results + logs) for copying back to the laptop
tar czf cluster_results.tar.gz outputs/cluster_logs outputs/eda outputs/model outputs/gold
echo "Results packed into $(pwd)/cluster_results.tar.gz"
echo "Done. Screenshot http://<master-public-ip>:8080 (workers) and :4040 Executors tab while a step runs."
