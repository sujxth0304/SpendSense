import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from spendsense.config import CATEGORIES, CATEGORY_TO_ID
from spendsense.data.generator import GenConfig, generate
from spendsense.data.loading import labels, load_split
from spendsense.models.baseline import BaselineModel, normalise, run
from spendsense.models.evaluate import classification_metrics, top_confusions

CFG = {
    "seed": 0, "vocab_rows": 5000, "chunk_rows": 2000, "epochs": 2, "alphas": [1e-6, 1e-5],
    "variants": {"word": {"analyzer": "word", "ngram_range": [1, 2], "min_df": 2,
                          "max_features": 20000}},
}


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    tx, _ = generate(GenConfig(n_users=60, seed=7))
    path = tmp_path_factory.mktemp("data") / "tx.parquet"
    tx.to_parquet(path, index=False)
    return path


def test_normalise_masks_numbers_but_keeps_words():
    assert normalise("POS 4821XXXXXXXX6372 NETFLIX") == "pos 0 netflix"
    assert normalise("AXIS XEROX") == "axis xerox"
    assert normalise("MAX365 FASHION") == "max0 fashion"


def test_labels_match_category_column(parquet):
    t = load_split("val", ["category", "split"], parquet)
    raw = pq.read_table(parquet).to_pandas()
    raw = raw[raw["split"] == "val"]
    assert labels(t).tolist() == [CATEGORY_TO_ID[c] for c in raw["category"]]


def test_metrics_on_known_predictions():
    y, p = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    m = classification_metrics(y, p)
    assert m["accuracy"] == 0.75
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert top_confusions(y, p) == [{"true": CATEGORIES[0], "pred": CATEGORIES[1], "n": 1}]


def test_end_to_end_beats_majority_class_and_restores_best_epoch(parquet):
    model, report = run(CFG, parquet, workers=1, max_rows=None, log=lambda s: None)
    assert report["variants"]["word"]["test"]["macro_f1"] > 0.4
    val = load_split("val", ["narration", "category"], parquet)
    pred = model.predict(val["narration"].to_pylist())
    best = report["variants"]["word"]["best"]["val_macro_f1"]
    assert classification_metrics(labels(val), pred)["macro_f1"] == pytest.approx(best)
    proba = model.predict_proba(["UPI/DR/123/SWIGGY/HDFC/swiggy@ybl/"])
    assert proba.shape == (1, 18)
    assert proba.sum() == pytest.approx(1.0)


def test_cli_artifact_loads_in_another_process(parquet, tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(CFG))
    subprocess.run([sys.executable, "-m", "spendsense.models.baseline", "--config", str(cfg),
                    "--data", str(parquet), "--out", str(tmp_path), "--workers", "1",
                    "--report", str(tmp_path / "r.json")], check=True)
    model = BaselineModel.load(tmp_path / "model.joblib")
    assert model.predict(["POS 4821XXXXXXXX6372 NETFLIX"]).shape == (1,)
