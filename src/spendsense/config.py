"""Project-wide paths and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
CONFIGS_DIR = ROOT / "configs"

SEED = 42

CATEGORIES: list[str] = [
    "groceries",
    "dining",
    "food_delivery",
    "transport",
    "fuel",
    "shopping_online",
    "shopping_retail",
    "utilities",
    "telecom",
    "subscriptions",
    "entertainment",
    "travel",
    "health",
    "education",
    "rent_housing",
    "insurance",
    "transfers",
    "cash_withdrawal",
]
assert len(CATEGORIES) == 18

CATEGORY_TO_ID = {c: i for i, c in enumerate(CATEGORIES)}
