import pandas as pd
import pytest

from spendsense.config import CATEGORIES
from spendsense.data.generator import GenConfig, generate


@pytest.fixture(scope="module")
def data():
    return generate(GenConfig(n_users=60, seed=7, workers=1))


def test_schema_and_labels(data):
    tx, _ = data
    assert {"txn_id", "user_id", "ts", "amount", "channel", "narration", "category", "split",
            "merchant_id", "is_recurring", "duplicate_of"} <= set(tx.columns)
    assert set(tx["category"].unique()) <= set(CATEGORIES)
    assert tx["category"].nunique() >= 16
    assert tx["txn_id"].is_unique
    assert (tx["amount"] > 0).all()
    assert tx["narration"].str.len().min() > 0


def test_deterministic():
    a, _ = generate(GenConfig(n_users=5, seed=3))
    b, _ = generate(GenConfig(n_users=5, seed=3))
    pd.testing.assert_frame_equal(a, b)


def test_user_level_split_has_no_leakage(data):
    tx, _ = data
    assert (tx.groupby("user_id", observed=True)["split"].nunique() == 1).all()


def test_duplicates_point_to_same_user_merchant_amount(data):
    tx, _ = data
    dups = tx[tx["duplicate_of"] >= 0]
    assert len(dups) > 0
    orig = tx.set_index("txn_id").loc[dups["duplicate_of"]]
    assert (orig["user_id"].values == dups["user_id"].values).all()
    assert (orig["merchant_id"].values == dups["merchant_id"].values).all()
    assert (orig["amount"].values == dups["amount"].values).all()
    gap = (dups["ts"].values - orig["ts"].values).astype("timedelta64[s]").astype(int)
    assert ((gap > 0) & (gap <= 7200)).all()


def test_recurring_events_match_transactions(data):
    tx, events = data
    rec = events[events["event_type"] == "recurring"]
    assert len(rec) > 0
    for _, ev in rec.head(20).iterrows():
        hits = tx[(tx.user_id == ev.user_id) & (tx.merchant_id == ev.merchant_id) & tx.is_recurring]
        assert len(hits) >= ev.n_charges  # >= because a charge may also be duplicated


def test_spikes_raise_category_volume(data):
    tx, events = data
    spikes = events[events["event_type"] == "spike"]
    assert len(spikes) > 0
    tx = tx.assign(month=tx.ts.dt.to_period("M"))
    lifts = []
    for _, ev in spikes.iterrows():
        u = tx[(tx.user_id == ev.user_id) & (tx.category == ev.category) & ~tx.is_recurring]
        monthly = u.groupby("month").size()
        m = pd.Period(ev.start, "M")
        if m in monthly.index and len(monthly) > 2:
            lifts.append(monthly[m] / monthly.drop(m).mean())
    assert sum(lifts) / len(lifts) > 1.8
