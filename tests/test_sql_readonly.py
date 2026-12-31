import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from database.connection import valider_select  # noqa: E402


def test_select_accepted():
    assert valider_select("SELECT * FROM articles;") == "SELECT * FROM articles"


@pytest.mark.parametrize("sql", [
    "DELETE FROM articles", "SELECT 1; DROP TABLE articles",
    "SELECT * FROM articles INTO OUTFILE '/tmp/x'", "SELECT SLEEP(10)",
])
def test_dangerous_query_rejected(sql):
    with pytest.raises(ValueError):
        valider_select(sql)
