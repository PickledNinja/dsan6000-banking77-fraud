"""EDA with Spark SQL / DataFrame API. Writes small summary tables to outputs/eda/."""
import time
from pyspark.sql import functions as F, Window
from common import load_dim_intent, SILVER, DIM_INTENT_CSV, OUT, get_spark

spark = get_spark("banking77-eda")
t0 = time.time()
EDA = OUT / "eda"
EDA.mkdir(parents=True, exist_ok=True)

df = spark.read.parquet(SILVER).cache()
dim = load_dim_intent(spark)
df.createOrReplaceTempView("messages"); dim.createOrReplaceTempView("dim_intent")

def save(sdf, name):
    pdf = sdf.toPandas(); pdf.to_csv(EDA / f"{name}.csv", index=False); return pdf

# 1. Volume by source ------------------------------------------------------
save(spark.sql("""
  SELECT source, COUNT(*) n, SUM(CAST(is_labeled AS INT)) n_labeled,
         ROUND(AVG(n_chars),1) mean_chars, ROUND(AVG(n_words),1) mean_words,
         percentile_approx(n_words, 0.5) median_words, MAX(n_words) max_words
  FROM messages GROUP BY source ORDER BY n DESC"""), "by_source")

# 2. Length distribution (histogram of word counts, by original vs synthetic)
save(spark.sql("""
  SELECT CASE WHEN is_original THEN 'original' ELSE 'synthetic' END kind,
         LEAST(n_words, 80) n_words, COUNT(*) n
  FROM messages GROUP BY 1, 2"""), "length_hist")

# 3. Intent balance, by risk tier and original/synthetic --------------------
save(spark.sql("""
  SELECT d.intent_id, d.intent_name, d.risk_tier,
         SUM(CAST(m.is_original AS INT)) n_original,
         SUM(CAST(NOT m.is_original AS INT)) n_synthetic
  FROM messages m JOIN dim_intent d ON m.label_true = d.intent_id
  GROUP BY 1,2,3 ORDER BY 1"""), "by_intent")

# 4. Boilerplate: split into sentences; a sentence used across many intents
#    carries no intent information (filler added by the generator).
sent = (df.select("msg_id", "is_original", "label_true",
                  F.explode(F.split("text_clean", r"(?<=[.?!])\s+")).alias("s"))
          .withColumn("s", F.trim(F.regexp_replace("s", r"[^a-z0-9' ]", " ")))
          .withColumn("s", F.regexp_replace("s", r"\s+", " "))
          .filter(F.length("s") > 0))
sent_stats = (sent.filter(~F.col("is_original")).groupBy("s")
              .agg(F.count("*").alias("n"), F.countDistinct("label_true").alias("n_intents")))
filler = sent_stats.filter(F.col("n_intents") >= 40).cache()  # in >= 40 of 77 intents
save(filler.orderBy(F.desc("n")).limit(25), "top_filler_sentences")

syn_sent = sent.filter(~F.col("is_original")).join(filler.select("s"), "s", "left_semi")
n_syn_sent = sent.filter(~F.col("is_original")).count()
per_msg = (sent.filter(~F.col("is_original"))
           .join(filler.select("s", F.lit(1).alias("is_filler")), "s", "left")
           .groupBy("msg_id").agg(F.count("*").alias("n_sent"),
                                  F.sum(F.coalesce("is_filler", F.lit(0))).alias("n_filler")))
filler_summary = per_msg.agg(
    F.avg("n_sent").alias("mean_sentences"), F.avg("n_filler").alias("mean_filler_sentences"),
    F.avg((F.col("n_filler") > 0).cast("int")).alias("share_msgs_with_filler"))
fs = save(filler_summary, "filler_summary")
fs["n_distinct_filler_sentences"] = filler.count()
fs["share_sentences_filler"] = syn_sent.count() / n_syn_sent
fs.to_csv(EDA / "filler_summary.csv", index=False)

# 4b. Diversity of the intent-bearing "core" sentences (non-filler)
core = (sent.filter(~F.col("is_original")).join(filler.select("s"), "s", "left_anti"))
save(core.groupBy("label_true").agg(F.countDistinct("s").alias("n_core_distinct"),
                                    F.count("*").alias("n_core")), "core_diversity")
save(core.groupBy("s", "label_true").count().orderBy(F.desc("count")).limit(30), "top_core_sentences")

# 5. Vocabulary overlap and test-set leakage --------------------------------
tok = df.select("source", "is_original",
                F.explode(F.split(F.regexp_replace("text_clean", r"[^a-z0-9' ]", " "), r"\s+")).alias("w")) \
        .filter(F.length("w") > 0)
vocab = tok.groupBy("w").agg(
    F.max(F.when(F.col("source") == "orig_train", 1).otherwise(0)).alias("in_train"),
    F.max(F.when(F.col("source") == "orig_test", 1).otherwise(0)).alias("in_test"),
    F.max(F.when(~F.col("is_original"), 1).otherwise(0)).alias("in_syn"))
vocab.createOrReplaceTempView("vocab")
save(spark.sql("""
  SELECT SUM(in_train) v_train, SUM(in_test) v_test, SUM(in_syn) v_syn,
         SUM(in_train*in_syn) v_train_and_syn,
         SUM(in_test*(1-in_train)) test_oov_vs_train,
         SUM(in_test*(1-in_syn)) test_oov_vs_syn,
         SUM(in_syn*(1-in_train)*(1-in_test)) syn_only
  FROM vocab"""), "vocab_overlap")

# Leakage: does a normalised orig_test message appear verbatim as a sentence
# (or whole message) inside any synthetic message?
norm = lambda c: F.trim(F.regexp_replace(F.regexp_replace(c, r"[^a-z0-9' ]", " "), r"\s+", " "))
test_norm = df.filter("source = 'orig_test'").select(norm(F.col("text_clean")).alias("s")).distinct()
train_norm = df.filter("source = 'orig_train'").select(norm(F.col("text_clean")).alias("s")).distinct()
syn_s = sent.filter(~F.col("is_original")).select("s").distinct()
save(spark.createDataFrame([(
    test_norm.count(), test_norm.join(syn_s, "s", "left_semi").count(),
    train_norm.count(), train_norm.join(syn_s, "s", "left_semi").count())],
    "n_test long, n_test_found_in_syn long, n_train long, n_train_found_in_syn long"), "leakage")

# 6. Distinctive words per high-risk intent (original data only, lift vs overall)
w = (df.filter("is_original").select("label_true",
        F.explode(F.array_distinct(F.split(norm(F.col("text_clean")), " "))).alias("w")))
tot = df.filter("is_original").count()
wc = w.groupBy("w").agg(F.count("*").alias("n_w"))
ic = df.filter("is_original").groupBy("label_true").agg(F.count("*").alias("n_i"))
lift = (w.groupBy("label_true", "w").agg(F.count("*").alias("n_iw"))
        .join(wc, "w").join(ic, "label_true")
        .withColumn("lift", (F.col("n_iw") / F.col("n_i")) / (F.col("n_w") / F.lit(tot)))
        .filter("n_iw >= 8")
        .join(dim.filter("risk_tier = 'high'").withColumnRenamed("intent_id", "label_true"), "label_true")
        .withColumn("r", F.row_number().over(Window.partitionBy("label_true").orderBy(F.desc("lift")))))
save(lift.filter("r <= 6").select("intent_name", "w", "n_iw", F.round("lift", 1).alias("lift")), "high_risk_keywords")

print(f"EDA done in {time.time()-t0:.1f}s")
