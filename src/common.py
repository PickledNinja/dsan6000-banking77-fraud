"""Shared paths + SparkSession factory.

Run locally:  ./.env/bin/python src/01_ingest.py
On a cluster: set BANKING77_INPUT=s3a://dsan6000-final/banking77/banking77_expanded.csv
              and BANKING77_DATA=s3a://<your-bucket>/banking77 before spark-submit.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Use the project-local JDK when running on a laptop.
_jvm = ROOT / ".env" / "lib" / "jvm"
if "JAVA_HOME" not in os.environ and _jvm.exists():
    os.environ["JAVA_HOME"] = str(_jvm)
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYTHONUNBUFFERED", "1")

RAW_CSV = os.environ.get("BANKING77_INPUT", str(ROOT / "data" / "raw" / "banking77_expanded.csv"))
DATA = os.environ.get("BANKING77_DATA", str(ROOT / "data"))
SILVER = f"{DATA}/silver/messages"
GOLD = f"{DATA}/gold"
MODEL_DIR = f"{DATA}/models/intent_lr_combined"
DIM_INTENT_CSV = str(ROOT / "config" / "dim_intent.csv")
OUT = ROOT / "outputs"
FIG = OUT / "figures"

SEED = 6000


def get_spark(app_name: str):
    from pyspark.sql import SparkSession

    builder = SparkSession.builder.appName(app_name)
    if os.environ.get("SPARK_MASTER"):  # HW7-style standalone cluster: spark://<private-ip>:7077
        builder = (builder.master(os.environ["SPARK_MASTER"])
                   .config("spark.jars.packages",
                           f"org.apache.hadoop:hadoop-aws:{os.environ.get('HADOOP_AWS_VERSION', '3.5.0')}")
                   .config("spark.sql.shuffle.partitions", "24")
                   # HW7 cluster: 3 workers x 2 cores, ~2.7 GB per worker
                   .config("spark.executor.memory", os.environ.get("SPARK_EXECUTOR_MEMORY", "2g"))
                   .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "3g")))
    elif "BANKING77_DATA" not in os.environ:  # local mode
        builder = (
            builder.master("local[*]")
            .config("spark.driver.memory", "12g")
            .config("spark.sql.shuffle.partitions", "48")
            .config("spark.ui.showConsoleProgress", "false")
            # bind to loopback: avoids block-fetch failures when the Wi-Fi IP changes
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.shuffle.io.mode", "NIO")   # native kqueue transport fails setsockopt on macOS
            .config("spark.rpc.io.mode", "NIO")
        )
    builder = builder.config("spark.sql.session.timeZone", "UTC")   # same timestamps on laptop and cluster
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_dim_intent(spark):
    """Read the intent -> risk-tier mapping on the driver and distribute it.
    (Works on a cluster without copying the config file to every worker.)"""
    import pandas as pd
    return spark.createDataFrame(pd.read_csv(DIM_INTENT_CSV))
