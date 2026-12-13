"""MLlib text-classification pipelines shared by 03_model.py and 05_novelty.py.

Two classifiers on the same unigram + bigram features:
  * Multinomial Naive Bayes on term counts: one pass over the data (fast, scales
    linearly), the workhorse for all experiments.
  * Multinomial logistic regression on TF-IDF: iterative; MLlib's blockified
    solver multiplies dense (rows x features x 77 classes) blocks every pass, so it
    is trained on a sample and used as a comparison.
"""
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.feature import RegexTokenizer, NGram, CountVectorizer, IDF, VectorAssembler


def _features(text_col, idf: bool):
    tok = RegexTokenizer(inputCol=text_col, outputCol="tok", pattern=r"[^a-z0-9']+", minTokenLength=1)
    bi = NGram(n=2, inputCol="tok", outputCol="bi")
    cv1 = CountVectorizer(inputCol="tok", outputCol="tf1", vocabSize=8000, minDF=2)
    cv2 = CountVectorizer(inputCol="bi", outputCol="tf2", vocabSize=12000, minDF=3)
    stages = [tok, bi, cv1, cv2]
    if idf:
        stages += [IDF(inputCol="tf1", outputCol="x1"), IDF(inputCol="tf2", outputCol="x2")]
        cols = ["x1", "x2"]
    else:
        cols = ["tf1", "tf2"]
    return stages + [VectorAssembler(inputCols=cols, outputCol="features")]


def make_pipeline(text_col: str, model: str = "nb", label_col: str = "label") -> Pipeline:
    if model == "nb":
        clf = NaiveBayes(featuresCol="features", labelCol=label_col, modelType="multinomial", smoothing=0.1)
        return Pipeline(stages=_features(text_col, idf=False) + [clf])
    clf = LogisticRegression(featuresCol="features", labelCol=label_col, family="multinomial",
                             maxIter=30, regParam=1e-3, standardization=False)
    return Pipeline(stages=_features(text_col, idf=True) + [clf])
