"""Spark MLlib intent classifier + fraud-risk evaluation.

Experiments (all evaluated on the human-written orig_test set):
  A  original-only      : orig_train
  B  synthetic-only     : labeled synthetic rows (after routing)
  C  combined           : A + B
  D  synthetic, filler-stripped : B with intent-agnostic filler sentences removed
                                  (applied to both train and test text)
Also: a held-out random 10% of labeled synthetic rows for an in-distribution score,
and a novelty experiment (train C without one high-risk intent).
"""
import json, os, time
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from common import load_dim_intent, SILVER, DIM_INTENT_CSV, OUT, SEED, MODEL_DIR, get_spark
from pipeline import make_pipeline

# MODEL_PROFILE=cluster runs only A, B, C and G (the small HW7 cluster has 6 cores;
# D/E/F were already run locally and do not change the production model choice).
PROFILE = os.environ.get("MODEL_PROFILE", "full")
spark = get_spark("banking77-model")
M = OUT / "model"; M.mkdir(parents=True, exist_ok=True)

df = spark.read.parquet(SILVER)
dim = (load_dim_intent(spark)
       .select(F.col("intent_id").cast("int"), "intent_name", "risk_tier"))

# ---- filler list (same definition as EDA: sentence in >= 40 of 77 intents) --
split_re = r"(?<=[.?!])\s+"
norm = lambda c: F.trim(F.regexp_replace(F.regexp_replace(c, r"[^a-z0-9' ]", " "), r"\s+", " "))
sent = (df.filter("is_labeled AND NOT is_original")
          .select("label", F.explode(F.split("text_clean", split_re)).alias("s"))
          .withColumn("s", norm(F.col("s"))))
filler = [r.s for r in sent.groupBy("s").agg(F.countDistinct("label").alias("k"))
                          .filter("k >= 40").select("s").collect()]
print("filler sentences:", len(filler))
filler_arr = F.array(*[F.lit(x) for x in filler])

df = (df.withColumn("sents", F.transform(F.split("text_clean", split_re), lambda s: norm(s)))
        .withColumn("text_core", F.array_join(F.array_except("sents", filler_arr), " "))
        .withColumn("text_core", F.when(F.length("text_core") > 0, F.col("text_core"))
                                  .otherwise(F.col("text_clean")))
        .drop("sents"))

df = df.select("msg_id", "source", "is_original", "is_labeled", "label", "text_clean", "text_core")
labeled = df.filter("is_labeled")
test = labeled.filter("source = 'orig_test'").coalesce(4).cache()
orig_train = labeled.filter("source = 'orig_train'").coalesce(4).cache()
syn = labeled.filter("NOT is_original")
syn_train, syn_hold = syn.randomSplit([0.9, 0.1], seed=SEED)
syn_train = syn_train.repartition(12).cache(); syn_hold = syn_hold.coalesce(4).cache()
print("rows: orig_train", orig_train.count(), "syn_train", syn_train.count(),
      "syn_hold", syn_hold.count(), "test", test.count())


def evaluate(pred, name):
    p = (pred.select("label", F.col("prediction").cast("int").alias("pred"),
                     F.array_max(vector_to_array("probability")).alias("conf"))
             .join(dim.withColumnRenamed("intent_id", "label").withColumnRenamed("risk_tier", "tier"), "label")
             .join(dim.select(F.col("intent_id").alias("pred"), F.col("risk_tier").alias("pred_tier")), "pred"))
    p = p.cache()
    n = p.count()
    acc = p.filter("label = pred").count() / n
    per = (p.groupBy("label").agg(F.sum((F.col("label") == F.col("pred")).cast("int")).alias("tp"),
                                  F.count("*").alias("support"))
             .join(p.groupBy(F.col("pred").alias("label")).agg(F.count("*").alias("npred")), "label", "left")
             .fillna(0)
             .withColumn("prec", F.when(F.col("npred") > 0, F.col("tp") / F.col("npred")).otherwise(0.0))
             .withColumn("rec", F.col("tp") / F.col("support"))
             .withColumn("f1", F.when(F.col("prec") + F.col("rec") > 0,
                                      2 * F.col("prec") * F.col("rec") / (F.col("prec") + F.col("rec"))).otherwise(0.0)))
    macro_f1 = per.agg(F.avg("f1")).first()[0]
    # Binary "high-risk" alert: does predicted tier == high when true tier == high?
    hr = p.agg(F.sum(((F.col("tier") == "high") & (F.col("pred_tier") == "high")).cast("int")).alias("tp"),
               F.sum((F.col("tier") == "high").cast("int")).alias("pos"),
               F.sum((F.col("pred_tier") == "high").cast("int")).alias("flag")).first()
    res = dict(experiment=name, n_test=n, accuracy=acc, macro_f1=macro_f1,
               high_risk_recall=hr.tp / hr.pos, high_risk_precision=hr.tp / max(hr.flag, 1),
               mean_conf_correct=p.filter("label = pred").agg(F.avg("conf")).first()[0],
               mean_conf_wrong=p.filter("label != pred").agg(F.avg("conf")).first()[0])
    per.join(dim.withColumnRenamed("intent_id", "label"), "label").toPandas() \
       .to_csv(M / f"per_intent_{name}.csv", index=False)
    p.unpersist()
    return res


results = []
def run(name, train, text_col, tests, model_type="nb"):
    train = train.repartition(12).cache(); train.count()
    t0 = time.time()
    model = make_pipeline(text_col, model_type).fit(train)
    fit_s = time.time() - t0
    for tname, tdf in tests:
        r = evaluate(model.transform(tdf), f"{name}__{tname}")
        r.update(model=model_type, train_rows=train.count(), fit_seconds=round(fit_s, 1), text=text_col)
        print(json.dumps(r)); results.append(r)
        import pandas as pd
        pd.DataFrame(results).to_csv(M / f"results{'' if PROFILE == 'full' else '_' + PROFILE}.csv", index=False)
    return model

model_A = run("A_orig_only", orig_train, "text_clean", [("orig_test", test)])
run("B_syn_only", syn_train, "text_clean", [("orig_test", test), ("syn_holdout", syn_hold)])
model_C = run("C_combined", orig_train.unionByName(syn_train), "text_clean", [("orig_test", test)])
if PROFILE == "full":
    run("D_syn_core", syn_train, "text_core", [("orig_test", test), ("syn_holdout", syn_hold)])
    run("E_combined_core", orig_train.unionByName(syn_train), "text_core", [("orig_test", test)])
# Logistic regression on original data only (the strongest model; fair baseline for F)
model_G = run("G_orig_only_LR", orig_train, "text_clean", [("orig_test", test)], model_type="lr")
# Logistic regression comparison on a sample (synthetic data is highly repetitive, see EDA)
model_LR = None
if PROFILE == "full":
    syn_sample = syn_train.sample(60_000 / syn_train.count(), seed=SEED)
    model_LR = run("F_combined_LR_sample", orig_train.unionByName(syn_sample), "text_clean",
                   [("orig_test", test)], model_type="lr")

import pandas as pd
pd.DataFrame(results).to_csv(M / f"results{'' if PROFILE == 'full' else '_' + PROFILE}.csv", index=False)
# production model = best macro-F1 on the human-written test set
# (only models on text_clean are candidates: the gold layer scores raw cleaned text)
cands = [r for r in results if r["experiment"] in
         ("A_orig_only__orig_test", "C_combined__orig_test", "F_combined_LR_sample__orig_test", "G_orig_only_LR__orig_test")]
best = max(cands, key=lambda r: r["macro_f1"])
print("best:", best["experiment"])
chosen = {"A_orig_only": model_A, "C_combined": model_C, "F_combined_LR_sample": model_LR, "G_orig_only_LR": model_G}.get(
    best["experiment"].split("__")[0], model_C)
chosen.write().overwrite().save(MODEL_DIR)
print("done")
