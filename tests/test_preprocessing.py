import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing import clean_text  # noqa: E402


def test_hyphenation_and_ligatures():
    assert clean_text("trans-\nformer eﬃcient") == "transformer efficient"


def test_arxiv_stamp_and_page_number_removed():
    raw = "Intro text\narXiv:1706.03762v7 [cs.CL] 2 Aug 2023\n3\nMore text"
    out = clean_text(raw)
    assert "arXiv" not in out and "3" not in out.split()
    assert "Intro text More text" == out


def test_single_newline_joined_paragraph_kept():
    assert clean_text("a\nb\n\nc") == "a b\n\nc"
