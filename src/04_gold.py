"""Silver -> Gold: score unlabeled messages and build the OLAP star schema.

fact_message : one row per message; true label where known (is_labeled), model
               prediction + confidence for every row, routing flag, review flag.
dim_intent   : intent -> risk tier (from config, so tiers can change without code)
dim_source   : source -> original/synthetic
dim_time     : hour-grain calendar (simulated arrival times, see timestamps.py)
Hourly monitoring: high-risk share per hour vs. its trailing 7-day baseline;
hours with z >= ALERT_Z raise an alert.
Also writes example OLAP query results to outputs/gold/.
"""
import time
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from common import load_dim_intent, SILVER, GOLD, DIM_INTENT_CSV, OUT, MODEL_DIR, get_spark

REVIEW_CONF = 0.50   # below this, route the message to a human for labeling
ALERT_Z = 4.0        # hourly high-risk share this many std errors above baseline -> alert
MIN_HISTORY_H = 24   # need at least a day of history before alerting

spark = get_spark("banking77-gold")
t0 = time.time()
G = OUT / "gold"; G.mkdir(parents=True, exist_ok=True)

df = spark.read.parquet(SILVER)
model = PipelineModel.load(MODEL_DIR)
dim_intent = (load_dim_intent(spark))
dim_source = (df.select("source").distinct()
                .withColumn("source_key", F.xxhash64("source"))
                .withColumn("is_original", F.col("source").startswith("orig_"))
                .withColumn("generator", F.when(F.col("source").startswith("orig_"), F.lit("human"))
                                          .otherwise(F.regexp_replace("source", "^synthetic_", ""))))

dim_time = (df.select(F.date_trunc("hour", "event_ts").alias("ts_hour")).distinct()
              .withColumn("time_key", F.date_format("ts_hour", "yyyyMMddHH").cast("int"))
              .withColumn("date", F.to_date("ts_hour"))
              .withColumn("hour", F.hour("ts_hour"))
              .withColumn("weekday", F.date_format("ts_hour", "EEE"))
              .withColumn("is_weekend", F.dayofweek("ts_hour").isin(1, 7)))

scored = model.transform(df.select("msg_id", "source", "text_clean", "label", "label_true", "is_labeled", "n_words",
                                   "event_ts", "eval_injected_spike"))
fact = (scored
    .withColumn("pred_intent_id", F.col("prediction").cast("int"))
    .withColumn("pred_conf", F.array_max(vector_to_array("probability")))
    .select("msg_id", F.xxhash64("source").alias("source_key"),
            "event_ts", F.date_format("event_ts", "yyyyMMddHH").cast("int").alias("time_key"),
            F.col("label").alias("intent_id"),            # NULL when unlabeled (as in production)
            "pred_intent_id", F.round("pred_conf", 4).alias("pred_conf"),
            "is_labeled", "n_words",
            (F.col("pred_conf") < REVIEW_CONF).alias("needs_review"),
            F.col("label_true").alias("eval_true_intent_id"),   # evaluation only; not available in production
            "eval_injected_spike")                               # evaluation only: row belongs to the planted incident
    .withColumn("final_intent_id", F.coalesce("intent_id", "pred_intent_id")))

fact.write.mode("overwrite").parquet(f"{GOLD}/fact_message")
dim_intent.write.mode("overwrite").parquet(f"{GOLD}/dim_intent")
dim_source.write.mode("overwrite").parquet(f"{GOLD}/dim_source")
dim_time.write.mode("overwrite").parquet(f"{GOLD}/dim_time")

# ---- OLAP queries over the star schema ---------------------------------------
for name in ["fact_message", "dim_intent", "dim_source", "dim_time"]:
    spark.read.parquet(f"{GOLD}/{name}").createOrReplaceTempView(name)

queries = {
 # Q1: risk-tier mix of all traffic, using label if known else model prediction
 "q1_risk_mix": """
   SELECT d.risk_tier, COUNT(*) n, ROUND(100*COUNT(*)/SUM(COUNT(*)) OVER (),2) pct,
          ROUND(AVG(CASE WHEN f.is_labeled THEN 0 ELSE 1 END)*100,1) pct_from_model
   FROM fact_message f JOIN dim_intent d ON f.final_intent_id = d.intent_id
   GROUP BY d.risk_tier ORDER BY n DESC""",
 # Q2: human-review queue: unlabeled messages the model is unsure about, by predicted tier
 "q2_review_queue": """
   SELECT d.risk_tier, COUNT(*) n_unlabeled,
          SUM(CAST(f.needs_review AS INT)) n_review,
          ROUND(100*AVG(CAST(f.needs_review AS INT)),2) pct_review
   FROM fact_message f JOIN dim_intent d ON f.pred_intent_id = d.intent_id
   WHERE NOT f.is_labeled GROUP BY d.risk_tier ORDER BY d.risk_tier""",
 # Q3: high-risk volume by intent and generator (what a fraud team dashboard shows)
 "q3_high_risk_by_intent": """
   SELECT d.intent_name, s.generator, COUNT(*) n
   FROM fact_message f JOIN dim_intent d ON f.final_intent_id = d.intent_id
   JOIN dim_source s ON f.source_key = s.source_key
   WHERE d.risk_tier = 'high' GROUP BY 1,2 ORDER BY 1,2""",
 # Q4: production accuracy check on unlabeled rows (possible only because this is a simulation)
 "q4_unlabeled_accuracy": """
   SELECT s.generator, COUNT(*) n,
          ROUND(AVG(CAST(f.pred_intent_id = f.eval_true_intent_id AS INT)),4) accuracy,
          ROUND(AVG(f.pred_conf),4) mean_conf
   FROM fact_message f JOIN dim_source s ON f.source_key = s.source_key
   WHERE NOT f.is_labeled GROUP BY 1 ORDER BY 1""",
 # Q5: what the review threshold does on REAL (human-written test) traffic
 "q5_review_on_human": """
   SELECT CASE WHEN f.pred_conf < 0.3 THEN 'a <0.3' WHEN f.pred_conf < 0.5 THEN 'b 0.3-0.5'
               WHEN f.pred_conf < 0.7 THEN 'c 0.5-0.7' WHEN f.pred_conf < 0.9 THEN 'd 0.7-0.9' ELSE 'e >=0.9' END conf_band,
          COUNT(*) n, ROUND(AVG(CAST(f.pred_intent_id = f.eval_true_intent_id AS INT)),4) accuracy
   FROM fact_message f JOIN dim_source s ON f.source_key = s.source_key
   WHERE s.source = 'orig_test' GROUP BY 1 ORDER BY 1""",
 # Q6: hourly fraud monitor. Uses only what production would know: the label if a
 # human gave one, otherwise the model's prediction (final_intent_id).
 # Baseline = high-risk share over the trailing 7 days (168 h, current hour excluded);
 # z = binomial z-score of this hour's share against that baseline.
 "q6_hourly_monitor": f"""
   WITH h AS (
     SELECT t.time_key, t.ts_hour, t.date, t.hour, t.weekday, t.is_weekend,
            COUNT(*) n_total,
            SUM(CAST(d.risk_tier = 'high' AS INT)) n_high,
            SUM(CAST(f.eval_injected_spike AS INT)) n_injected
     FROM fact_message f
     JOIN dim_time t   ON f.time_key = t.time_key
     JOIN dim_intent d ON f.final_intent_id = d.intent_id
     GROUP BY 1,2,3,4,5,6),
   b AS (
     SELECT *, n_high / n_total share_high,
            SUM(n_high)  OVER w base_high,
            SUM(n_total) OVER w base_total,
            COUNT(*)     OVER w n_hist
     FROM h WINDOW w AS (ORDER BY ts_hour ROWS BETWEEN 168 PRECEDING AND 1 PRECEDING))
   SELECT time_key, DATE_FORMAT(ts_hour, 'yyyy-MM-dd HH:mm') ts_hour, CAST(date AS STRING) date,
          hour, weekday, is_weekend, n_total, n_high, n_injected,
          ROUND(share_high, 4) share_high,
          ROUND(base_high / base_total, 4) baseline_share,
          ROUND((share_high - base_high / base_total)
                / SQRT((base_high / base_total) * (1 - base_high / base_total) / n_total), 2) z,
          n_hist >= {MIN_HISTORY_H}
            AND (share_high - base_high / base_total)
                / SQRT((base_high / base_total) * (1 - base_high / base_total) / n_total) >= {ALERT_Z} AS alert
   FROM b ORDER BY ts_hour""",
 # Q7: traffic shape by weekday x hour (average messages per hour)
 "q7_weekday_hour": """
   SELECT t.weekday, t.hour, ROUND(COUNT(*) / COUNT(DISTINCT t.date), 1) avg_msgs
   FROM fact_message f JOIN dim_time t ON f.time_key = t.time_key
   GROUP BY 1,2 ORDER BY 1,2""",
}
for name, q in queries.items():
    pdf = spark.sql(q).toPandas(); pdf.to_csv(G / f"{name}.csv", index=False)
    if name == "q6_hourly_monitor":   # 672 rows: print the alerts only
        pdf = pdf[pdf.alert.fillna(False)]
    print(f"== {name}\n{pdf.to_string(index=False)}")

# Q8: drill-down for alert hours: which intents are above their normal share?
import pandas as pd   # read on the driver (works on a cluster too)
mon = pd.read_csv(G / "q6_hourly_monitor.csv")
alert_keys = mon.loc[mon.alert.astype(str) == "True", "time_key"].astype(int).tolist()
print("alert hours:", alert_keys)
if alert_keys:
    q8 = f"""
      WITH base AS (SELECT final_intent_id, COUNT(*) / SUM(COUNT(*)) OVER () base_share
                    FROM fact_message GROUP BY 1),
           a AS (SELECT final_intent_id, COUNT(*) n, COUNT(*) / SUM(COUNT(*)) OVER () alert_share
                 FROM fact_message WHERE time_key IN ({",".join(map(str, alert_keys))}) GROUP BY 1)
      SELECT d.intent_name, d.risk_tier, a.n, ROUND(a.alert_share, 4) alert_share,
             ROUND(b.base_share, 4) base_share, ROUND(a.alert_share / b.base_share, 2) lift
      FROM a JOIN base b USING (final_intent_id) JOIN dim_intent d ON a.final_intent_id = d.intent_id
      ORDER BY lift DESC LIMIT 10"""
    pdf = spark.sql(q8).toPandas(); pdf.to_csv(G / "q8_alert_drilldown.csv", index=False)
    print(f"== q8_alert_drilldown\n{pdf.to_string(index=False)}")
print(f"gold done in {time.time()-t0:.1f}s")
