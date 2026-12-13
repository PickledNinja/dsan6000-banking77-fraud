"""Bronze -> Silver: read the raw OLTP CSV log, clean it, and route rows.

Routing simulation: the expanded CSV is fully labeled, but in production most
messages arrive without an intent. We hide labels on a deterministic 70% of
the synthetic rows (`is_labeled = false`); their true label is kept in a
separate `label_true` column used ONLY for evaluation. All original
(human-written) rows stay labeled.

Arrival times: the data has no timestamps, so `event_ts` is simulated with a
realistic (uneven) daily/weekly pattern and one planted fraud incident; see
timestamps.py.
"""
import time
from pyspark.sql import functions as F, types as T
from common import load_dim_intent, RAW_CSV, SILVER, DIM_INTENT_CSV, SEED, get_spark
from timestamps import add_event_time, SPIKE_INTENTS

UNLABELED_SHARE = 0.70

schema = T.StructType([
    T.StructField("text", T.StringType(), False),
    T.StructField("label", T.IntegerType(), False),
    T.StructField("label_text", T.StringType(), False),
    T.StructField("source", T.StringType(), False),
])

spark = get_spark("banking77-ingest")
t0 = time.time()

raw = (spark.read
       .option("header", True)
       .option("multiLine", True)   # a few messages contain embedded newlines
       .option("quote", '"').option("escape", '"')
       .option("mode", "FAILFAST")
       .schema(schema)
       .csv(RAW_CSV))

dim_intent = load_dim_intent(spark)
valid_ids = [r.intent_id for r in dim_intent.select("intent_id").collect()]

text_clean = F.lower(F.col("text"))
text_clean = F.regexp_replace(text_clean, "[‘’]", "'")
text_clean = F.regexp_replace(text_clean, "[“”]", '"')
text_clean = F.trim(F.regexp_replace(text_clean, r"\s+", " "))

silver = (raw
    .withColumn("msg_id", F.xxhash64("text", "source"))
    .withColumn("is_original", F.col("source").startswith("orig_"))
    .withColumn("text_clean", text_clean)
    .withColumn("n_chars", F.length("text_clean"))
    .withColumn("n_words", F.size(F.split("text_clean", " ")))
    # deterministic pseudo-random draw per message (stable across reruns / clusters)
    .withColumn("_u", (F.abs(F.xxhash64("msg_id", F.lit(SEED))) % 1_000_000) / 1_000_000.0)
    .withColumn("is_labeled", F.col("is_original") | (F.col("_u") >= UNLABELED_SHARE))
    .withColumn("label_true", F.col("label"))
    .withColumn("label", F.when(F.col("is_labeled"), F.col("label")))
    .withColumn("label_text", F.when(F.col("is_labeled"), F.col("label_text")))
    .drop("_u"))

spike_ids = [r.intent_id for r in dim_intent.filter(F.col("intent_name").isin(list(SPIKE_INTENTS))).collect()]
assert len(spike_ids) == len(SPIKE_INTENTS)
silver = add_event_time(spark, silver, spike_ids, SEED)

# Data-quality checks (fail loudly rather than silently corrupt the OLAP layer)
silver = silver.cache()
n = silver.count()
bad = silver.filter(~F.col("label_true").isin(valid_ids) | (F.col("n_chars") == 0)
                   | F.col("event_ts").isNull()).count()
dupes = n - silver.select("msg_id").distinct().count()
assert bad == 0, f"{bad} rows with unknown intent, empty text or no timestamp"
assert dupes == 0, f"{dupes} duplicate msg_ids"

(silver.repartition("source")
       .write.mode("overwrite").partitionBy("source").parquet(SILVER))

print(f"rows={n:,}  bad={bad}  dupes={dupes}  elapsed={time.time()-t0:.1f}s")
silver.groupBy("source", "is_labeled").count().orderBy("source", "is_labeled").show(truncate=False)
silver.agg(F.min("event_ts"), F.max("event_ts"), F.sum(F.col("eval_injected_spike").cast("int")).alias("n_spike")).show(truncate=False)
