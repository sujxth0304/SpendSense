from spendsense.config import CATEGORIES, CATEGORY_TO_ID


def test_eighteen_unique_categories():
    assert len(CATEGORIES) == 18
    assert len(set(CATEGORIES)) == 18
    assert CATEGORY_TO_ID["groceries"] == 0
