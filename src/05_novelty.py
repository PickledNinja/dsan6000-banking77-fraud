"""New-intent detection: train on original + synthetic data with one high-risk
intent removed entirely, then check whether low prediction confidence separates
messages of the unseen intent from messages of seen intents (orig_test)."""
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from common import load_dim_intent, SILVER, DIM_INTENT_CSV, OUT, SEED, get_spark
from pipeline import make_pipeline

spark = get_spark("banking77-novelty")
df = spark.read.parquet(SILVER)
dim = load_dim_intent(spark)

labeled = df.filter("is_labeled")
test = labeled.filter("source = 'orig_test'").cache()
train_all = labeled.filter("source != 'orig_test'").sample(0.35, seed=SEED)  # keep runtime modest

rows = []
held = [r.intent_id for r in dim.filter("risk_tier = 'high'").select("intent_id").collect()]
names = {r.intent_id: r.intent_name for r in dim.collect()}
for hid in held:
    # relabel to a contiguous id range isn't needed: LR just never sees class hid
    model = make_pipeline("text_clean").fit(train_all.filter(F.col("label") != hid))
    p = (model.transform(test)
         .select(F.col("label") == hid, F.array_max(vector_to_array("probability")).alias("conf"))
         .toDF("is_new", "conf").toPandas())
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(p.is_new, -p.conf)
    for thr in [0.3, 0.5, 0.7]:
        rows.append(dict(held_out=names[hid], threshold=thr, auroc=auc,
                         new_flagged=(p[p.is_new].conf < thr).mean(),
                         seen_flagged=(p[~p.is_new].conf < thr).mean(),
                         new_mean_conf=p[p.is_new].conf.mean(), seen_mean_conf=p[~p.is_new].conf.mean()))
    print(rows[-2])

import pandas as pd
(OUT / "model").mkdir(exist_ok=True, parents=True)
pd.DataFrame(rows).to_csv(OUT / "model" / "novelty.csv", index=False)
