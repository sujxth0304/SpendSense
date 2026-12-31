"""User-level synthetic bank-transaction simulator.

Each simulated user has a home city, a bank (which fixes the narration format family),
an income tier, an activity level, idiosyncratic category preferences and a set of
favourite merchants (so merchant frequency is a meaningful feature). On top of one-off
spending we plant three kinds of *ground-truth events* that the insights layer must
later recover:

  * recurring charges — subscriptions, telecom plans (monthly or 28-day), utilities,
    rent (to an app or a landlord), society maintenance, insurance premiums, fees
  * category spikes   — one month where a discretionary category jumps 2.5-4x
  * duplicate charges — the same merchant + amount charged again seconds/minutes later

Outputs (``data/raw``):
  transactions.parquet  one row per debit, with label, split, and ground-truth columns
  events.parquet        recurring and spike ground truth
"""

from __future__ import annotations

import argparse
import calendar
import math
import random
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from spendsense.config import CATEGORIES, DATA_DIR
from spendsense.data.catalog import (
    AGGREGATOR_RATE,
    AGGREGATOR_RATE_DEFAULT,
    AGGREGATORS,
    CATEGORY_SPECS,
    CITIES,
    PERSON_FIRST,
    PERSON_LAST,
    Brand,
    CategorySpec,
)
from spendsense.data.narration import maybe_space_noise, noisify_merchant, render

DISCRETIONARY = ("dining", "food_delivery", "shopping_online", "shopping_retail",
                 "entertainment", "travel", "transport", "groceries", "health")
LOCAL_POOL_SIZE = 300  # local merchants per (category, city)


@dataclass
class GenConfig:
    n_users: int = 10_000
    start: str = "2025-01-01"
    months: int = 12
    txns_per_user_month: float = 10.8  # mean one-off debits per user-month
    dup_rate: float = 0.004
    spike_user_rate: float = 0.35
    seed: int = 42
    workers: int = 1


@dataclass(frozen=True)
class Merchant:
    merchant_id: str
    category: str
    brand: Brand | None
    local_name: str | None = None


# ---------------------------------------------------------------------------------------
# merchant pools (deterministic across processes)
# ---------------------------------------------------------------------------------------
def _stable_seed(*parts: str) -> int:
    return zlib.crc32("|".join(parts).encode())


@lru_cache(maxsize=None)
def local_pool(category: str, city: str) -> tuple[Merchant, ...]:
    spec = CATEGORY_SPECS[category]
    if not spec.local_cores:
        return ()
    rng = random.Random(_stable_seed("local", category, city))
    names: set[str] = set()
    tries = 0
    while len(names) < LOCAL_POOL_SIZE and tries < LOCAL_POOL_SIZE * 20:
        tries += 1
        core = rng.choice(spec.local_cores)
        r = rng.random()
        if r < 0.45:
            name = f"{rng.choice(spec.local_prefixes)} {core}"
        elif r < 0.65:
            name = f"{rng.choice(PERSON_FIRST)} {core}"
        elif r < 0.80:
            name = f"{rng.choice(spec.local_prefixes)} {rng.choice(PERSON_FIRST)} {core}"
        else:
            name = f"{rng.choice(PERSON_LAST)} {core}"
        if rng.random() < 0.15:
            name += rng.choice((" AND SONS", " ENTERPRISES", " AND CO", " BROTHERS"))
        names.add(name)
    return tuple(Merchant(f"L:{category}:{city}:{n}", category, None, n) for n in sorted(names))


@lru_cache(maxsize=None)
def brand_merchants(category: str) -> tuple[tuple[Merchant, ...], np.ndarray]:
    spec = CATEGORY_SPECS[category]
    ms = tuple(Merchant(f"B:{category}:{b.name}", category, b) for b in spec.brands)
    w = np.array([b.popularity for b in spec.brands], dtype=float)
    return ms, (w / w.sum() if len(w) else w)


# ---------------------------------------------------------------------------------------
# per-user simulation
# ---------------------------------------------------------------------------------------
class UserSim:
    def __init__(self, uid: int, cfg: GenConfig):
        self.uid = uid
        self.cfg = cfg
        seed = cfg.seed * 1_000_003 + uid
        self.rng = random.Random(seed)
        self.np = np.random.default_rng(seed)
        r = self.rng
        self.city = r.choice(CITIES)
        self.style = r.randrange(3)
        self.income = r.choices((0.6, 1.0, 1.8), (0.35, 0.45, 0.20))[0]
        self.activity = float(self.np.lognormal(0.0, 0.45)) * cfg.txns_per_user_month
        shares = np.array([CATEGORY_SPECS[c].share for c in CATEGORIES])
        w = shares * self.np.lognormal(0.0, 0.6, size=len(shares))
        self.cat_w = dict(zip(CATEGORIES, w / w.sum(), strict=True))
        self.contacts = [self._person() for _ in range(r.randint(4, 15))]
        self.contact_w = [1 / (i + 1) for i in range(len(self.contacts))]
        self.favs: dict[str, tuple[list[Merchant], list[float]]] = {}
        self.alias: dict[str, str] = {}
        self.start = datetime.fromisoformat(cfg.start)
        # output columns
        self.rows: list[tuple] = []
        self.events: list[dict] = []

    # --- helpers ----------------------------------------------------------------------
    def _person(self) -> str:
        return f"{self.rng.choice(PERSON_FIRST)} {self.rng.choice(PERSON_LAST)}"

    def _person_display(self, name: str) -> str:
        r = self.rng.random()
        first, last = name.split(" ", 1)
        if r < 0.15:
            return f"{first} {last[0]}"
        if r < 0.25:
            return f"MR {name}" if self.rng.random() < 0.5 else f"{last} {first}"
        if r < 0.35:
            return name[: self.rng.randint(6, 12)]
        if r < 0.40:
            return name.lower()
        return name

    def _month_start(self, m: int) -> datetime:
        y = self.start.year + (self.start.month - 1 + m) // 12
        mo = (self.start.month - 1 + m) % 12 + 1
        return datetime(y, mo, 1)

    def _hour(self, spec: CategorySpec, channel: str) -> float:
        if channel == "AUTOPAY":
            return self.rng.uniform(1.0, 6.5)
        centres, sds, ws = zip(*spec.hours, strict=True)
        k = self.rng.choices(range(len(ws)), ws)[0]
        return min(max(self.rng.gauss(centres[k], sds[k]), 0.0), 23.99)

    def _ts(self, day: datetime, hour: float) -> datetime:
        return day + timedelta(seconds=int(hour * 3600) + self.rng.randrange(60))

    def _pick_merchant(self, cat: str) -> Merchant | None:
        spec = CATEGORY_SPECS[cat]
        if not spec.brands and not spec.local_cores:
            return None
        if cat not in self.favs:
            favs: list[Merchant] = []
            brands, bw = brand_merchants(cat)
            if brands:
                k = min(len(brands), self.rng.randint(1, 4))
                idx = self.np.choice(len(brands), size=k, replace=False, p=bw)
                favs += [brands[i] for i in idx]
            pool = local_pool(cat, self.city)
            if pool and spec.local_share > 0:
                k = self.np.binomial(5, min(1.0, spec.local_share * 1.5))
                favs += self.rng.sample(pool, k)
            self.rng.shuffle(favs)
            self.favs[cat] = (favs, [1 / (i + 1) ** 1.1 for i in range(len(favs))])
        favs, fw = self.favs[cat]
        if favs and self.rng.random() < 0.8:
            return self.rng.choices(favs, fw)[0]
        pool = local_pool(cat, self.city)
        brands, bw = brand_merchants(cat)
        if pool and (not brands or self.rng.random() < spec.local_share):
            return self.rng.choice(pool)
        return brands[int(self.np.choice(len(brands), p=bw))]

    def _base_display(self, m: Merchant) -> str:
        if m.brand is None:
            return m.local_name or ""
        if m.merchant_id not in self.alias:  # banks print a stable descriptor per merchant
            self.alias[m.merchant_id] = self.rng.choice(m.brand.aliases)
        if self.rng.random() < 0.15:
            return self.rng.choice(m.brand.aliases)
        return self.alias[m.merchant_id]

    def _display(self, m: Merchant, channel: str) -> str:
        disp = noisify_merchant(self._base_display(m), self.rng, self.city)
        rate = AGGREGATOR_RATE.get(m.category, AGGREGATOR_RATE_DEFAULT)
        if channel in ("UPI", "CARD_ONLINE", "NETBANKING") and self.rng.random() < rate:
            agg = self.rng.choice(AGGREGATORS)
            if self.rng.random() < 0.5:
                return agg  # merchant fully hidden behind the gateway
            return f"{agg}*{disp}" if self.rng.random() < 0.6 else f"{agg} {disp}"
        return disp

    def _amount(self, spec: CategorySpec, m: Merchant | None, mult: float = 1.0) -> float:
        r = self.rng
        if m is not None and m.brand is not None and m.brand.price_points:
            return float(r.choice(m.brand.price_points))
        if spec.price_points:
            return float(r.choice(spec.price_points))
        scale = m.brand.amount_scale if (m is not None and m.brand is not None) else 1.0
        amt = math.exp(r.gauss(math.log(spec.median * self.income * scale * mult), spec.sigma))
        return self._round(amt, spec)

    def _round(self, amt: float, spec: CategorySpec) -> float:
        if spec.round_to:
            return float(max(spec.round_to, round(amt / spec.round_to) * spec.round_to))
        amt = max(amt, 5.0)
        return float(round(amt)) if self.rng.random() < 0.6 else round(amt, 2)

    def _emit(self, ts, amount, channel, narration, cat, merchant_id, recurring, display, kind):
        self.rows.append((self.uid, ts, amount, channel, maybe_space_noise(narration, self.rng),
                          cat, merchant_id, recurring, -1, display, kind))

    # --- one-off spending -------------------------------------------------------------
    def one_offs(self, spike: dict | None):
        cfg = self.cfg
        for m in range(cfg.months):
            m0 = self._month_start(m)
            ndays = calendar.monthrange(m0.year, m0.month)[1]
            seasonal = 1.15 if m0.month in (10, 11, 12) else 1.0  # festive season
            for cat in CATEGORIES:
                spec = CATEGORY_SPECS[cat]
                cmult = amult = 1.0
                if spike and spike["category"] == cat and spike["month_idx"] == m:
                    cmult, amult = spike["count_mult"], spike["amount_mult"]
                lam = self.activity * self.cat_w[cat] * seasonal
                if cmult > 1.0:
                    lam = max(lam * cmult, lam + 4.0)  # a spike adds at least ~4 extra txns
                n = int(self.np.poisson(lam))
                if n == 0:
                    continue
                dw = [spec.weekend_boost if (m0 + timedelta(d)).weekday() >= 5 else 1.0
                      for d in range(ndays)]
                ch_names, ch_w = zip(*spec.channels.items(), strict=True)
                for _ in range(n):
                    day = m0 + timedelta(days=self.rng.choices(range(ndays), dw)[0])
                    channel = self.rng.choices(ch_names, ch_w)[0]
                    if channel == "AUTOPAY" and cat != "transport":
                        channel = ch_names[0]
                    merchant = self._pick_merchant(cat)
                    if cat == "transfers":
                        name = self.rng.choices(self.contacts, self.contact_w)[0]
                        disp, kind, mid = self._person_display(name), "person", f"P:{self.uid}:{name}"
                    elif cat == "cash_withdrawal":
                        disp, kind, mid = "", "atm", "ATM"
                    else:
                        if cat == "transport" and merchant.brand and merchant.brand.name == "FASTag":
                            channel = self.rng.choice(("AUTOPAY", "UPI"))
                        disp, kind, mid = self._display(merchant, channel), "merchant", merchant.merchant_id
                    amount = self._amount(spec, merchant, amult)
                    narr = render(channel, disp, self.rng, style=self.style, city=self.city, kind=kind)
                    self._emit(self._ts(day, self._hour(spec, channel)), amount, channel, narr,
                               cat, mid, False, disp, kind)

    # --- recurring --------------------------------------------------------------------
    def _schedule(self, period: str, day: int, start_m: int, end_m: int) -> list[datetime]:
        dates = []
        if period == "28d":
            d = self._month_start(start_m) + timedelta(days=day - 1)
            end = self._month_start(end_m)
            while d < end:
                dates.append(d)
                d += timedelta(days=28)
            return dates
        step = {"monthly": 1, "bimonthly": 2, "quarterly": 3}[period]
        for m in range(start_m, end_m, step):
            m0 = self._month_start(m)
            ndays = calendar.monthrange(m0.year, m0.month)[1]
            jitter = self.rng.choice((0, 0, 0, 0, 1, 2, -1))
            dates.append(m0 + timedelta(days=min(max(day + jitter, 1), ndays) - 1))
        return dates

    def _add_recurring(self, cat: str, merchant: Merchant | None, amount: float, period: str,
                       channel: str, *, variable: float = 0.0, person: str | None = None,
                       seasonal_util: bool = False, hike_p: float = 0.0):
        r = self.rng
        months = self.cfg.months
        start_m = 0 if r.random() < 0.65 else r.randint(1, months - 4)
        end_m = months if r.random() < 0.85 else r.randint(start_m + 3, months)
        day = r.randint(1, 5) if cat == "rent_housing" else r.randint(1, 28)
        dates = self._schedule(period, day, start_m, end_m)
        if len(dates) < 2:
            return
        spec = CATEGORY_SPECS[cat]
        if person:
            kind, mid = "rent_person", f"P:{self.uid}:{person}"
            fixed_disp = self._person_display(person)
        else:
            kind, mid = "merchant", merchant.merchant_id
            fixed_disp = self._display(merchant, channel)
        hike_at = r.randrange(1, len(dates)) if r.random() < hike_p else None
        amt = amount
        for i, d in enumerate(dates):
            if hike_at is not None and i == hike_at:
                amt = round(amount * r.choice((1.1, 1.15, 1.2, 1.25)))
            a = amt
            if variable:
                sf = 1.5 if (seasonal_util and d.month in (4, 5, 6)) else 1.0
                a = self._round(amt * sf * math.exp(r.gauss(0, variable)), spec)
            disp = fixed_disp if r.random() < 0.9 else (
                self._person_display(person) if person else self._display(merchant, channel))
            narr = render(channel, disp, r, style=self.style, city=self.city, kind=kind)
            self._emit(self._ts(d, self._hour(spec, channel)), a, channel, narr, cat, mid, True,
                       disp, kind)
        self.events.append({
            "event_type": "recurring", "user_id": self.uid, "category": cat, "merchant_id": mid,
            "period": period, "amount": float(amount), "n_charges": len(dates),
            "start": dates[0], "end": dates[-1], "month_idx": -1, "count_mult": np.nan,
        })

    def recurring(self):
        r = self.rng
        # subscriptions (OTT, music, cloud, gym, AI tools…)
        brands, bw = brand_merchants("subscriptions")
        n_sub = r.choices(range(6), (0.18, 0.30, 0.25, 0.15, 0.08, 0.04))[0]
        for i in self.np.choice(len(brands), size=n_sub, replace=False, p=bw):
            b = brands[i]
            ch = r.choices(("AUTOPAY", "CARD_ONLINE", "UPI"), (0.55, 0.40, 0.05))[0]
            self._add_recurring("subscriptions", b, float(r.choice(b.brand.price_points)),
                                "monthly", ch, hike_p=0.1)
        # telecom: mobile (prepaid 28-day or postpaid monthly) + broadband
        tb, tw = brand_merchants("telecom")
        mobile = [m for m in tb if m.brand.amount_scale == 1.0]
        fibre = [m for m in tb if m.brand.amount_scale > 1.0]
        if r.random() < 0.9:
            mb = r.choices(mobile, [m.brand.popularity for m in mobile])[0]
            period = "28d" if r.random() < 0.6 else "monthly"
            ch = r.choices(("UPI", "AUTOPAY", "CARD_ONLINE"), (0.6, 0.25, 0.15))[0]
            self._add_recurring("telecom", mb, float(r.choice((199, 239, 299, 349, 399, 479, 599))),
                                period, ch, hike_p=0.08)
        if r.random() < 0.4:
            fb = r.choice(fibre)
            self._add_recurring("telecom", fb, float(r.choice((499, 589, 699, 799, 999, 1199))),
                                "monthly", r.choice(("AUTOPAY", "UPI", "NETBANKING")))
        # utilities: electricity (variable, summer-heavy), piped gas or LPG
        ub, _ = brand_merchants("utilities")
        elec = [m for m in ub if m.brand.amount_scale == 1.0 and not m.brand.price_points]
        if r.random() < 0.85:
            self._add_recurring("utilities", r.choice(elec), 1400 * self.income, "monthly",
                                r.choice(("NETBANKING", "UPI", "AUTOPAY")), variable=0.2,
                                seasonal_util=True)
        if r.random() < 0.3:
            gas = [m for m in ub if m.brand.amount_scale < 1.0]
            self._add_recurring("utilities", r.choice(gas), 700 * self.income, "bimonthly",
                                r.choice(("UPI", "NETBANKING")), variable=0.15)
        elif r.random() < 0.4:
            lpg = [m for m in ub if m.brand.price_points]
            b = r.choice(lpg)
            self._add_recurring("utilities", b, float(b.brand.price_points[0]), "bimonthly", "UPI")
        # rent: landlord via NEFT/UPI, or a rent-pay app; plus society maintenance
        if r.random() < 0.45:
            amount = max(5000.0, round(math.exp(r.gauss(math.log(18000 * self.income), 0.35)) / 500) * 500)
            if r.random() < 0.55:
                self._add_recurring("rent_housing", None, amount, "monthly",
                                    r.choice(("NEFT_IMPS", "UPI")), person=self._person())
            else:
                apps = [m for m in brand_merchants("rent_housing")[0] if m.brand.amount_scale == 1.0]
                self._add_recurring("rent_housing", r.choice(apps), amount, "monthly",
                                    r.choice(("CARD_ONLINE", "UPI")))
        if r.random() < 0.35:
            pool = local_pool("rent_housing", self.city)
            apps = [m for m in brand_merchants("rent_housing")[0] if m.brand.amount_scale < 1.0]
            m = r.choice(pool) if r.random() < 0.5 else r.choice(apps)
            amt = float(round(r.uniform(1500, 6000) * self.income / 100) * 100)
            period = r.choice(("monthly", "quarterly"))
            self._add_recurring("rent_housing", m, amt * (3 if period == "quarterly" else 1),
                                period, r.choice(("UPI", "NETBANKING")))
        # insurance premiums
        if r.random() < 0.35:
            ib, iw = brand_merchants("insurance")
            b = ib[int(self.np.choice(len(ib), p=iw))]
            period = "monthly" if r.random() < 0.55 else "quarterly"
            amt = round(math.exp(r.gauss(math.log(2500 * self.income), 0.6)))
            self._add_recurring("insurance", b, float(amt * (3 if period == "quarterly" else 1)),
                                period, r.choices(("AUTOPAY", "NETBANKING", "UPI"), (0.6, 0.25, 0.15))[0])
        # education: coaching (monthly) or school fees (quarterly)
        if r.random() < 0.12:
            pool = local_pool("education", self.city)
            period = r.choice(("monthly", "quarterly"))
            amt = round(math.exp(r.gauss(math.log(3500 * self.income), 0.5)) / 100) * 100
            self._add_recurring("education", r.choice(pool), float(amt * (3 if period == "quarterly" else 1)),
                                period, r.choice(("NETBANKING", "UPI")))

    # --- spikes & duplicates ----------------------------------------------------------
    def plan_spike(self) -> dict | None:
        if self.rng.random() >= self.cfg.spike_user_rate:
            return None
        spike = {
            "event_type": "spike", "user_id": self.uid,
            # spike a category the user actually uses, otherwise it drowns in Poisson noise
            "category": self.rng.choices(DISCRETIONARY, [self.cat_w[c] for c in DISCRETIONARY])[0],
            "month_idx": self.rng.randint(3, self.cfg.months - 1),
            "count_mult": round(self.rng.uniform(2.5, 4.0), 2),
            "amount_mult": round(self.rng.uniform(1.0, 1.6), 2),
        }
        ev = dict(spike)
        ev.pop("amount_mult")
        ev.update(merchant_id="", period="", amount=np.nan, n_charges=0,
                  start=self._month_start(spike["month_idx"]), end=self._month_start(spike["month_idx"]))
        self.events.append(ev)
        return spike

    def duplicates(self):
        n = len(self.rows)
        for i in range(n):
            row = self.rows[i]
            channel, kind = row[3], row[10]
            if channel == "ATM" or self.rng.random() >= self.cfg.dup_rate:
                continue
            r = self.rng.random()
            gap = self.rng.uniform(5, 600) if r < 0.7 else self.rng.uniform(600, 7200)
            narr = render(channel, row[9], self.rng, style=self.style, city=self.city, kind=kind)
            self.rows.append((self.uid, row[1] + timedelta(seconds=gap), row[2], channel, narr,
                              row[5], row[6], row[7], i, row[9], kind))

    def run(self) -> tuple[list[tuple], list[dict]]:
        spike = self.plan_spike()
        self.one_offs(spike)
        self.recurring()
        self.duplicates()
        return self.rows, self.events


COLUMNS = ["user_id", "ts", "amount", "channel", "narration", "category", "merchant_id",
           "is_recurring", "dup_local", "_display", "_kind"]


def _simulate_chunk(args: tuple[list[int], GenConfig]) -> tuple[pd.DataFrame, list[dict]]:
    uids, cfg = args
    frames, events = [], []
    for uid in uids:
        rows, ev = UserSim(uid, cfg).run()
        df = pd.DataFrame(rows, columns=COLUMNS)
        df["local_idx"] = np.arange(len(df))
        frames.append(df)
        events.extend(ev)
    return pd.concat(frames, ignore_index=True), events


def generate(cfg: GenConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    uids = list(range(cfg.n_users))
    n_chunks = max(1, cfg.workers * 4)
    chunks = [(uids[i::n_chunks], cfg) for i in range(n_chunks) if uids[i::n_chunks]]
    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            results = list(ex.map(_simulate_chunk, chunks))
    else:
        results = [_simulate_chunk(c) for c in chunks]
    tx = pd.concat([r[0] for r in results], ignore_index=True)
    events = pd.DataFrame([e for r in results for e in r[1]])

    # global ids, sorted chronologically within user
    tx = tx.sort_values(["user_id", "ts", "local_idx"], kind="stable").reset_index(drop=True)
    tx["txn_id"] = np.arange(len(tx), dtype=np.int64)
    key = tx["user_id"].astype(np.int64) * 10_000_000 + tx["local_idx"]
    id_of = pd.Series(tx["txn_id"].values, index=key.values)
    dup_key = tx["user_id"].astype(np.int64) * 10_000_000 + tx["dup_local"]
    tx["duplicate_of"] = np.where(tx["dup_local"] >= 0, id_of.reindex(dup_key.values).values, -1)
    tx["duplicate_of"] = tx["duplicate_of"].astype(np.int64)

    # user-level split (no user appears in two splits)
    perm = np.random.default_rng(cfg.seed).permutation(cfg.n_users)
    split = np.empty(cfg.n_users, dtype=object)
    n_tr, n_va = int(0.8 * cfg.n_users), int(0.1 * cfg.n_users)
    split[perm[:n_tr]], split[perm[n_tr : n_tr + n_va]], split[perm[n_tr + n_va :]] = "train", "val", "test"
    tx["split"] = split[tx["user_id"].values]

    tx["amount"] = tx["amount"].astype(np.float64)
    tx = tx[["txn_id", "user_id", "ts", "amount", "channel", "narration", "category", "split",
             "merchant_id", "is_recurring", "duplicate_of"]]
    for c in ("channel", "category", "split"):
        tx[c] = tx[c].astype("category")
    return tx, events


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate synthetic SpendSense transactions")
    p.add_argument("--n-users", type=int, default=GenConfig.n_users)
    p.add_argument("--months", type=int, default=GenConfig.months)
    p.add_argument("--txns-per-user-month", type=float, default=GenConfig.txns_per_user_month)
    p.add_argument("--seed", type=int, default=GenConfig.seed)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=DATA_DIR / "raw")
    a = p.parse_args(argv)
    cfg = GenConfig(n_users=a.n_users, months=a.months, txns_per_user_month=a.txns_per_user_month,
                    seed=a.seed, workers=a.workers)
    t0 = time.time()
    tx, events = generate(cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    tx.to_parquet(a.out / "transactions.parquet", index=False)
    events.to_parquet(a.out / "events.parquet", index=False)
    pd.Series(asdict(cfg)).to_json(a.out / "gen_config.json", indent=2)
    print(f"generated {len(tx):,} transactions for {cfg.n_users:,} users "
          f"({(tx.duplicate_of >= 0).sum():,} duplicates, {len(events):,} events) "
          f"in {time.time() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
