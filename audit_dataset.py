"""Read-only development audit. Never opens data/test.csv."""
from pathlib import Path
import json
import hashlib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
LABELS = {"permission", "condition", "limitation"}

def family(s):
    if s.startswith(("GPL-", "LGPL-", "AGPL-", "SSPL-")): return "copyleft"
    if s.startswith("CC-"): return "creative-commons"
    if s.startswith("Llama-"): return "llama"
    if "OpenRAIL" in s or "DeepSeek" in s: return "rail"
    if s.startswith(("ODbL", "ODC-By")): return "open-data"
    if s.startswith(("BSD-", "0BSD")): return "bsd"
    return s

def load_development(root=ROOT):
    paths = [root / p for p in ("data/train.csv", "results/development_train.csv", "results/validation.csv")]
    full, train, val = [pd.read_csv(p) for p in paths]
    for df, n in zip((full, train, val), (440, 313, 96)):
        if len(df) != n or df.isna().any().any() or not df.sentence_id.is_unique:
            raise ValueError("Unexpected size, missing values or duplicate IDs")
        if set(df.label) != LABELS or not df.text.str.strip().ne("").all():
            raise ValueError("Invalid labels or empty text")
    full = full.assign(family=full.licence.map(family))
    for df in (train, val):
        if not df.family.eq(df.licence.map(family)).all():
            raise ValueError("Family mapping mismatch")
        expected = full.set_index("sentence_id").loc[df.sentence_id, df.columns.drop("sentence_id")].reset_index(drop=True)
        if not expected.equals(df.drop(columns="sentence_id").reset_index(drop=True)):
            raise ValueError("Development rows differ from source")
    for col in ("family", "licence", "sentence_id"):
        if set(train[col]) & set(val[col]):
            raise ValueError("Partition overlap: " + col)
    if set(val.source) != {"real"}:
        raise ValueError("Validation must contain real clauses only")
    if set(train.text.str.strip().str.casefold()) & set(val.text.str.strip().str.casefold()):
        raise ValueError("Exact text overlap")
    return full, train, val

def main():
    full, train, val = load_development()
    # Reproduce original development similarity representation; not the team test audit.
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5)).fit_transform(full.text)
    pos = {s:i for i,s in enumerate(full.sentence_id)}
    sim = (x[[pos[s] for s in val.sentence_id]] @ x[[pos[s] for s in train.sentence_id]].T).toarray()
    report = {}
    for name, df in (("full",full),("train",train),("validation",val)):
        report[name] = dict(rows=len(df), labels=df.label.value_counts().to_dict(), sources=df.source.value_counts().to_dict(), families=sorted(df.family.unique()), licences=sorted(df.licence.unique()))
    report["max_development_similarity"] = float(sim.max())
    report["pairs_at_or_above_0.70"] = int((sim >= .70).sum())
    report["training_duplicate_text_rows"] = int(train.text.str.strip().str.casefold().duplicated().sum())
    report["sha256"] = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ("data/train.csv","results/development_train.csv","results/validation.csv")}
    print(json.dumps(report,indent=2))
    if (sim >= .70).any():
        raise ValueError("Unexpected development overlap")

if __name__ == "__main__":
    main()
