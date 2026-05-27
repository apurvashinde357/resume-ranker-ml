from src.preprocess import clean, make_pairs


def test_clean_lowercases_and_strips_punct():
    assert clean("Python, C++ and Go!") == "python c++ and go"


def test_make_pairs_uses_sep_token():
    pairs = make_pairs(["resume A"], ["jd B"])
    assert len(pairs) == 1
    assert "[SEP]" in pairs[0]
    assert "resume a" in pairs[0]
    assert "jd b" in pairs[0]
