"""Dose-response: how does accuracy on human-written test messages change as more
synthetic data is mixed into the original training set? Also: does down-weighting
synthetic rows recover the original-only performance?  (Naive Bayes, Spark MLlib)"""
import time
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
from common import SILVER, OUT, SEED, get_spark
from pipeline import make_pipeline

spark = get_spark("banking77-dose")
df = spark.read.parquet(SILVER).select("source", "is_original", "is_labeled", "label", "text_clean")
lab = df.filter("is_labeled")
test = lab.filter("source = 'orig_test'").coalesce(4).cache()
orig = lab.filter("source = 'orig_train'").coalesce(4).cache()
syn = lab.filter("NOT is_original").repartition(12).cache()
n_orig, n_syn = orig.count(), syn.count(); test.count()

rows = []
def score(model, label, **meta):
    p = model.transform(test).select("label", "prediction")
    acc = p.filter("label = prediction").count() / test.count()
    rows.append(dict(setting=label, accuracy=acc, **meta)); print(rows[-1], flush=True)

# 1. vary the amount of synthetic data mixed in (ratio = synthetic rows per original row)
for ratio in [0, 0.25, 0.5, 1, 2, 4, 8, 16, 31]:
    n = int(min(ratio * n_orig, n_syn))
    train = orig if n == 0 else orig.unionByName(syn.sample(n / n_syn, seed=SEED))
    t0 = time.time(); m = make_pipeline("text_clean").fit(train)
    score(m, "mix", ratio=ratio, n_syn=n, fit_s=round(time.time() - t0, 1))

# 2. all synthetic rows, but weighted so synthetic total weight = w x original total weight
from pyspark.ml.classification import NaiveBayes
from pyspark.ml import Pipeline
for w in [0.1, 0.25, 0.5, 1.0]:
    wt = w * n_orig / n_syn
    train = orig.withColumn("wt", F.lit(1.0)).unionByName(syn.withColumn("wt", F.lit(wt)))
    stages = make_pipeline("text_clean").getStages()
    stages[-1] = NaiveBayes(featuresCol="features", labelCol="label", modelType="multinomial",
                            smoothing=0.1, weightCol="wt")
    m = Pipeline(stages=stages).fit(train)
    score(m, "weighted", syn_weight=w, n_syn=n_syn)

(OUT / "model").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUT / "model" / "synthetic_dose.csv", index=False)
print("done")
