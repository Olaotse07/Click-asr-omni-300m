"""Unit tests for lightweight Inverse Text Normalization (ITN)."""

from click_asr.eval.itn import apply_itn, normalize_english_numbers


def test_glued_and_spaced_tens():
    assert (
        normalize_english_numbers("lag behind by twentyfive to thirty years")
        == "lag behind by 25 to 30 years"
    )
    assert normalize_english_numbers("twenty five people") == "25 people"


def test_hundreds_and_thousands():
    assert normalize_english_numbers("one hundred and fifty rand") == "150 rand"
    assert normalize_english_numbers("two thousand and twenty six") == "2026"


def test_preserves_single_digits_and_prose():
    assert normalize_english_numbers("one of the best days") == "one of the best days"
    assert normalize_english_numbers("two three four") == "two three four"
    assert normalize_english_numbers("a hundred reasons") == "a hundred reasons"


def test_lang_gating_keeps_non_english_safe():
    assert apply_itn("unami twentyfive", lang="eng") == "unami 25"
    assert apply_itn("die son het twintig", lang="afr") == "die son het twintig"
    assert apply_itn("ngizizwa kahle", lang="zul") == "ngizizwa kahle"
