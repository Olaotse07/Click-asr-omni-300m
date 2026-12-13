"""Unit tests for WER, CER, and Click-Consonant CER (Nguni, Sesotho, Khoekhoegowab)."""

import pytest

from click_asr.eval.metrics import (
    compute_click_metrics,
    evaluate_predictions,
    extract_click_tokens,
    format_eval_markdown,
)


def test_extract_nguni_click_clusters_and_places():
    text = "ukuchaza ingcwele ngqondo ukuxoxa igqirha inkcazelo"
    clusters = extract_click_tokens(text, "xho", mode="cluster")
    places = extract_click_tokens(text, "xho", mode="place")
    assert clusters == ["ch", "ngc", "ngq", "x", "x", "gq", "nkc"]
    assert places == ["c", "c", "q", "x", "x", "q", "c"]


def test_extract_sesotho_only_q_clicks():
    # `c` and `x` are not Sesotho clicks; only `q` clusters count
    text = "qala qhanolla nqoba ngqola center"
    assert extract_click_tokens(text, "sot", mode="cluster") == ["q", "qh", "nq", "ngq"]
    assert extract_click_tokens(text, "sot", mode="place") == ["q", "q", "q", "q"]


def test_extract_khoekhoegowab_20_click_phonemes():
    text = "ǃgâi ǀkhom ǁnā ǂhūb ǃa"
    clusters = extract_click_tokens(text, "naq", mode="cluster")
    places = extract_click_tokens(text, "naq", mode="place")
    assert clusters == ["ǃg", "ǀkh", "ǁn", "ǂh", "ǃ"]
    assert places == ["ǃ", "ǀ", "ǁ", "ǂ", "ǃ"]


def test_click_metrics_perfect_prediction():
    refs = ["ngicela ukuxoxa ngqondo"]
    hyps = ["ngicela ukuxoxa ngqondo"]
    res = compute_click_metrics(refs, hyps, "zul")
    assert res["is_click_language"] is True
    assert res["click_cluster_cer"] == 0.0
    assert res["click_place_cer"] == 0.0
    assert res["click_recall"] == 1.0
    assert res["click_precision"] == 1.0
    assert res["ref_clicks"] == 4


def test_click_metrics_distinguishes_aspiration_error_from_place_error():
    # Reference has `ch` and `gc`; hypothesis drops aspiration/voicing (`c`, `c`).
    # Place of articulation is still right (click_place_cer == 0.0),
    # while cluster fidelity fails (click_cluster_cer == 1.0)!
    refs = ["ukuchaza igceke"]
    hyps = ["ukucaza iceke"]
    res = compute_click_metrics(refs, hyps, "zul")
    assert res["click_place_cer"] == 0.0
    assert res["click_cluster_cer"] == pytest.approx(1.0)
    assert res["click_recall"] == 0.0


def test_click_metrics_khoekhoegowab_deletion_and_confusion():
    refs = ["ǃgâi ǀkhom ǁnā ǂkhî"]
    # Drops ǂkh, confuses ǀkh -> ǀg
    hyps = ["ǃgâi ǀgom ǁnā kî"]
    res = compute_click_metrics(refs, hyps, "naq")
    # 4 ref clicks: ǃg (hit), ǀkh->ǀg (sub), ǁn (hit), ǂkh-><DEL> (del) => 2/4 = 0.5
    assert res["click_cluster_cer"] == pytest.approx(0.5)
    assert res["click_recall"] == pytest.approx(0.5)
    # Place: ǃ (hit), ǀ (hit), ǁ (hit), ǂ (del) => 1/4 = 0.25
    assert res["click_place_cer"] == pytest.approx(0.25)
    conf_pairs = {(c["ref"], c["hyp"]) for c in res["top_confusions"]}
    assert ("ǀkh", "ǀg") in conf_pairs
    assert ("ǂkh", "<DEL>") in conf_pairs


def test_non_click_language_returns_none_click_cer():
    res = compute_click_metrics(["dit is 'n mooi dag"], ["dit is 'n mooi dag"], "afr")
    assert res["is_click_language"] is False
    assert res["click_cluster_cer"] is None


def test_evaluate_predictions_and_markdown_table():
    refs = ["[sigh] Ngicela amanzi!", "ǃgâi tsēs ǀkhom", "dit is 'n goeie dag"]
    hyps = ["ngicela amanzi", "ǃgâi tsēs ǀkhom", "dit is 'n goeie dak"]
    langs = ["zul", "naq", "afr"]
    tel = [True, False, True]

    report = evaluate_predictions(refs, hyps, langs, is_telephony=tel)
    assert report["macro"]["num_languages"] == 3
    assert report["per_language"]["zul"]["wer"] == 0.0
    assert report["per_language"]["naq"]["click_cluster_cer"] == 0.0
    assert report["per_language"]["afr"]["click_cluster_cer"] is None
    assert "telephony_8k" in report and report["telephony_8k"]["num_utterances"] == 2

    md = format_eval_markdown(report, title="Synthetic Sanity Check")
    assert "| `naq` (Khoekhoegowab) |" in md
    assert "8 kHz Telephony Subset" in md
