"""Fixed development baselines; no independent test access."""
import json
from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from audit_dataset import load_development, ROOT

LABELS = ["permission", "condition", "limitation"]

def main():
    _, train, val = load_development()
    out = ROOT / "results" / "classical_baselines"
    out.mkdir(parents=True, exist_ok=False)
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg": make_pipeline(
            TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True),
            LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
    }
    for name, model in models.items():
        model.fit(train.text, train.label)
        preds = model.predict(val.text)
        metrics = dict(accuracy=accuracy_score(val.label,preds),
            macro_f1=f1_score(val.label,preds,labels=LABELS,average="macro",zero_division=0),
            per_label=classification_report(val.label,preds,labels=LABELS,output_dict=True,zero_division=0),
            confusion_matrix=confusion_matrix(val.label,preds,labels=LABELS).tolist())
        val.assign(prediction=preds).to_csv(out / (name+"_predictions.csv"),index=False)
        (out / (name+"_metrics.json")).write_text(json.dumps(metrics,indent=2))
        print(name, metrics["macro_f1"], metrics["accuracy"])

if __name__ == "__main__":
    main()
