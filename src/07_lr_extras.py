"""Logistic-regression follow-ups (slower, so kept small):
  G  LR trained on original data only (fair baseline for experiment F)
  novelty with LR: leave one high-risk intent out of orig_train, check confidence
"""
import json, time
import pandas as pd
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from sklearn.metrics import roc_auc_score
from common import load_dim_intent, SILVER, OUT, get_spark
from pipeline import make_pipeline

spark = get_spark("banking77-lr-extras")
M = OUT / "model"
df = spark.read.parquet(SILVER).filter("is_labeled").select("source", "label", "text_clean")
test = df.filter("source = 'orig_test'").coalesce(4).cache()
orig = df.filter("source = 'orig_train'").repartition(8).cache(); orig.count(); test.count()
dim = load_dim_intent(spark).toPandas()
high = set(dim[dim.risk_tier == "high"].intent_id)
names = dict(zip(dim.intent_id, dim.intent_name))

def predict(model):
    return (model.transform(test)
            .select("label", F.col("prediction").cast("int").alias("pred"),
                    F.array_max(vector_to_array("probability")).alias("conf")).toPandas())

# G: LR on original only -------------------------------------------------------
t0 = time.time(); mG = make_pipeline("text_clean", "lr").fit(orig); fit_s = time.time() - t0
p = predict(mG)
from sklearn.metrics import f1_score
res = dict(experiment="G_orig_only_LR__orig_test", n_test=len(p), accuracy=(p.label == p.pred).mean(),
           macro_f1=f1_score(p.label, p.pred, average="macro"),
           high_risk_recall=p[p.label.isin(high)].pred.isin(high).mean(),
           high_risk_precision=p[p.pred.isin(high)].label.isin(high).mean(),
           mean_conf_correct=p[p.label == p.pred].conf.mean(), mean_conf_wrong=p[p.label != p.pred].conf.mean(),
           model="lr", train_rows=orig.count(), fit_seconds=round(fit_s, 1), text="text_clean")
print(json.dumps(res), flush=True)
r = pd.read_csv(M / "results.csv"); r = r[r.experiment != res["experiment"]]
pd.concat([r, pd.DataFrame([res])]).to_csv(M / "results.csv", index=False)

# LR novelty -------------------------------------------------------------------
rows = []
for name in ["compromised_card", "lost_or_stolen_card"]:
    hid = [k for k, v in names.items() if v == name][0]
    m = make_pipeline("text_clean", "lr").fit(orig.filter(F.col("label") != hid))
    p = predict(m); p["is_new"] = p.label == hid
    auc = roc_auc_score(p.is_new, -p.conf)
    for thr in [0.3, 0.5, 0.7]:
        rows.append(dict(model="lr", held_out=name, threshold=thr, auroc=auc,
                         new_flagged=(p[p.is_new].conf < thr).mean(), seen_flagged=(p[~p.is_new].conf < thr).mean(),
                         new_mean_conf=p[p.is_new].conf.mean(), seen_mean_conf=p[~p.is_new].conf.mean()))
    print(rows[-2], flush=True)
pd.DataFrame(rows).to_csv(M / "novelty_lr.csv", index=False)
print("done")
