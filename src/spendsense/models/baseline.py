"""TF-IDF + logistic-regression baseline on the narration text.

Trains on the full train split in bounded memory: the vocabulary and idf weights are learned
on a random sample of train rows, features are written to disk in shuffled chunks, and a
one-vs-rest logistic regression is fitted with minibatch SGD. All alphas share one pass over
the chunks. Alpha, epoch and variant are chosen on val only; test scores are just reported.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import scipy.sparse as sp
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from spendsense.config import ARTIFACTS_DIR, CATEGORIES, CONFIGS_DIR, ROOT
from spendsense.data.loading import TRANSACTIONS, labels, load_split
from spendsense.models.evaluate import classification_metrics, top_confusions

_DIGITS = re.compile(r"\d+(?:X+\d+)*")


def normalise(text: str) -> str:
    """Lower-case and mask digit runs (refs, card numbers): they carry no category signal."""
    return _DIGITS.sub("0", text).lower()


def make_vectorizer(spec: dict) -> TfidfVectorizer:
    kw = dict(spec, ngram_range=tuple(spec["ngram_range"]))
    if kw["analyzer"] == "word":
        kw["token_pattern"] = r"[a-z]{2,}"
    return TfidfVectorizer(preprocessor=normalise, sublinear_tf=True, dtype=np.float32, **kw)


@dataclass
class BaselineModel:
    vectorizer: TfidfVectorizer
    classifier: SGDClassifier

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.classifier.predict(self.vectorizer.transform(texts))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.classifier.predict_proba(self.vectorizer.transform(texts))

    def save(self, path: Path) -> None:
        joblib.dump({"vectorizer": self.vectorizer, "classifier": self.classifier}, path,
                    compress=3)

    @classmethod
    def load(cls, path: Path) -> BaselineModel:
        return cls(**joblib.load(path))


# --- featurisation workers: the vectorizer is sent once per process ------------------------
_vec: TfidfVectorizer | None = None


def _init_worker(vec: TfidfVectorizer) -> None:
    global _vec
    _vec = vec


def _featurise(job: tuple[pa.Array, Path]) -> Path:
    texts, out = job
    sp.save_npz(out, _vec.transform(texts.to_pylist()), compressed=False)
    return out


def _featurise_all(ex: ProcessPoolExecutor, texts: pa.Array, order: np.ndarray,
                   slices: list[slice], tmp: Path, prefix: str, window: int) -> list[Path]:
    """Featurise in windows: Executor.map would queue a copy of every chunk up front."""
    files: list[Path] = []
    for w in range(0, len(slices), window):
        jobs = [(texts.take(pa.array(order[s])), tmp / f"{prefix}{w + i}.npz")
                for i, s in enumerate(slices[w : w + window])]
        files.extend(ex.map(_featurise, jobs))
    return files


def _chunks(n: int, size: int) -> list[slice]:
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def train_variant(train: tuple, val: tuple, spec: dict, cfg: dict, tmp: Path, workers: int,
                  log=print) -> tuple[BaselineModel, list[dict]]:
    """Fit one vectorizer and one classifier per alpha; return the best on val plus history."""
    (x_tr, y_tr), (x_va, y_va) = train, val
    rng = np.random.default_rng(cfg["seed"])
    t0 = time.time()

    order = rng.permutation(len(y_tr))  # rows arrive sorted by user
    vec = make_vectorizer(spec)
    vec.fit(x_tr.take(pa.array(order[: cfg["vocab_rows"]])).to_pylist())
    log(f"  vocabulary {len(vec.vocabulary_):,} terms ({time.time() - t0:.0f}s)")

    size = cfg["chunk_rows"]
    tr_slices, va_slices = _chunks(len(y_tr), size), _chunks(len(y_va), size)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(vec,)) as ex:
        tr_files = _featurise_all(ex, x_tr, order, tr_slices, tmp, "tr", workers * 4)
        va_files = _featurise_all(ex, x_va, np.arange(len(y_va)), va_slices, tmp, "va",
                                  workers * 4)
    log(f"  featurised ({time.time() - t0:.0f}s)")

    clfs = {a: SGDClassifier(loss="log_loss", alpha=a, average=True, random_state=cfg["seed"],
                             n_jobs=4) for a in cfg["alphas"]}
    classes = np.arange(len(CATEGORIES))
    history, best, best_f1 = [], None, -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        for i in rng.permutation(len(tr_files)):
            x, y = sp.load_npz(tr_files[i]), y_tr[order[tr_slices[i]]]
            for clf in clfs.values():
                clf.partial_fit(x, y, classes=classes)
        preds = {a: [] for a in clfs}
        for f in va_files:
            x = sp.load_npz(f)
            for a, clf in clfs.items():
                preds[a].append(clf.predict(x))
        for a, clf in clfs.items():
            m = classification_metrics(y_va, np.concatenate(preds[a]))
            history.append({"alpha": a, "epoch": epoch, "val_macro_f1": m["macro_f1"],
                            "val_accuracy": m["accuracy"]})
            log(f"  epoch {epoch} alpha {a:g}: val macro-F1 {m['macro_f1']:.4f} "
                f"({time.time() - t0:.0f}s)")
            if m["macro_f1"] > best_f1:
                best_f1 = m["macro_f1"]
                best = (clf.coef_.copy(), clf.intercept_.copy(), clf)
    coef, intercept, clf = best
    clf.coef_, clf.intercept_ = coef, intercept  # restore the best epoch's weights
    return BaselineModel(vec, clf), history


def predict_chunked(model: BaselineModel, texts: pa.Array, size: int) -> np.ndarray:
    return np.concatenate([model.predict(texts.slice(s.start, s.stop - s.start).to_pylist())
                           for s in _chunks(len(texts), size)])


def _text(table: pa.Table) -> pa.Array:
    col = table["narration"].cast(pa.large_string()).combine_chunks()
    return col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col


def run(cfg: dict, data: Path, workers: int, max_rows: int | None, log=print
        ) -> tuple[BaselineModel, dict]:
    def load(split: str, extra: Sequence[str] = ()) -> pa.Table:
        t = load_split(split, ["narration", "category", *extra], data)
        if max_rows and len(t) > max_rows:  # smoke runs: random rows, not the first users
            idx = np.random.default_rng(cfg["seed"]).choice(len(t), max_rows, replace=False)
            t = t.take(pa.array(np.sort(idx)))
        return t

    tr, va = load("train"), load("val")
    train, val = (_text(tr), labels(tr)), (_text(va), labels(va))
    del tr, va

    models, report = {}, {"config": cfg, "n_train": len(train[1]), "variants": {}}
    for name, spec in cfg["variants"].items():
        log(f"[{name}]")
        with tempfile.TemporaryDirectory(prefix="spendsense_") as tmp:
            models[name], hist = train_variant(train, val, spec, cfg, Path(tmp), workers, log)
        report["variants"][name] = {"history": hist,
                                    "best": max(hist, key=lambda h: h["val_macro_f1"])}
    chosen = max(models, key=lambda n: report["variants"][n]["best"]["val_macro_f1"])
    report["selected"] = chosen
    del train, val

    te = load("test", ["merchant_id"])
    y, x_te = labels(te), _text(te)
    seen = load_split("train", ["merchant_id"], data)["merchant_id"].unique()
    unseen = ~np.asarray(pc.is_in(te["merchant_id"], value_set=seen.combine_chunks()
                                          if isinstance(seen, pa.ChunkedArray) else seen))
    # each transfer payee is private to one user, so "unseen" is only meaningful for merchants
    person = np.asarray(pc.starts_with(te["merchant_id"], "P:"))
    new_merchant = unseen & ~person
    for name, model in models.items():
        pred = predict_chunked(model, x_te, cfg["chunk_rows"])
        entry = report["variants"][name]
        entry["test"] = classification_metrics(y, pred)
        entry["test"]["top_confusions"] = top_confusions(y, pred)
        if new_merchant.any():
            m = classification_metrics(y[new_merchant], pred[new_merchant])
            entry["test_unseen_merchants"] = {k: m[k] for k in ("n", "accuracy", "macro_f1")}
    return models[chosen], report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the TF-IDF + logistic-regression baseline")
    p.add_argument("--config", type=Path, default=CONFIGS_DIR / "baseline.yaml")
    p.add_argument("--data", type=Path, default=TRANSACTIONS)
    p.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "baseline")
    p.add_argument("--report", type=Path, default=ROOT / "reports" / "baseline.json")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-rows", type=int, help="cap rows per split (smoke runs)")
    a = p.parse_args(argv)
    t0 = time.time()
    model, report = run(yaml.safe_load(a.config.read_text()), a.data, a.workers, a.max_rows,
                        log=lambda s: print(s, flush=True))
    a.out.mkdir(parents=True, exist_ok=True)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out / "model.joblib")
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    for name, v in report["variants"].items():
        t = v["test"]
        print(f"{name}: test macro-F1 {t['macro_f1']:.4f}, accuracy {t['accuracy']:.4f} "
              f"on {t['n']:,} rows")
    print(f"selected {report['selected']} on val ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    # Re-import so the pickled vectorizer references this module by name, not ``__main__``;
    # otherwise the artefact only loads inside this script.
    from spendsense.models.baseline import main as _main

    _main()
