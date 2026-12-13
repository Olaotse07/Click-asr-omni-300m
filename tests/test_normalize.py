"""Unit tests for text normalization, cue stripping, diacritics, and click hygiene."""

import unicodedata

from click_asr.data.normalize import (
    NormalizationConfig,
    find_oov_characters,
    is_valid_utterance,
    normalize_text,
    strip_non_speech_cues,
)


def test_strip_bracket_cues_basis_emotion_single():
    raw = "[tongue click] Sawubona! [sigh] Ngicela amanzi [laugh] manje."
    assert strip_non_speech_cues(raw) == "Sawubona! Ngicela amanzi manje."
    assert normalize_text(raw, lang="zul") == "sawubona ngicela amanzi manje"


def test_strip_multiple_cues_and_angle_tags():
    raw = "[scoff] <noise> Molo, [pause] unjani? <unk>"
    assert normalize_text(raw, lang="xho") == "molo unjani"


def test_preserve_venda_and_sa_diacritics_nfc():
    # Build decomposed (NFD) Venda + Afrikaans + Sepedi characters to verify NFC normalization
    venda_nfd = unicodedata.normalize("NFD", "Ḓuvha ḽi khou fhisa ṋama ṱhoho ṅwana!")
    out_ven = normalize_text(venda_nfd, lang="ven")
    assert out_ven == unicodedata.normalize("NFC", "ḓuvha ḽi khou fhisa ṋama ṱhoho ṅwana")
    for ch in ("ḓ", "ḽ", "ṋ", "ṱ", "ṅ"):
        assert ch in out_ven

    sepedi = normalize_text("Šoma tšhelete bošego!", lang="nso")
    assert sepedi == "šoma tšhelete bošego"


def test_preserve_afrikaans_apostrophe_n_and_diacritics():
    raw = "Goeiemôre, dit is ’n baie mooi reën-dag in Suid-Afrika — s’n!"
    out = normalize_text(raw, lang="afr")
    assert out == "goeiemôre dit is 'n baie mooi reën dag in suid afrika s'n"


def test_preserve_khoekhoegowab_unicode_clicks():
    raw = "ǃGâi tsēs! ǀKhom ǁnā ǂkhî?"
    out = normalize_text(raw, lang="naq")
    assert out == "ǃgâi tsēs ǀkhom ǁnā ǂkhî"
    for click in ("ǀ", "ǁ", "ǂ", "ǃ"):
        assert click in out


def test_normalize_khoekhoegowab_ascii_clicks_when_enabled():
    cfg = NormalizationConfig(normalize_naq_ascii_clicks=True)
    raw = "!Gâi tsēs! |Khom ||nā ≠khî //goa /nam #hanub!"
    out = normalize_text(raw, lang="naq", config=cfg)
    assert out == "ǃgâi tsēs ǀkhom ǁnā ǂkhî ǁgoa ǀnam ǂhanub"
    assert "!" not in out


def test_utterance_duration_and_char_rate_outlier_filter():
    ok, reason = is_valid_utterance(3.0, "sawubona unjani ngiyaphila")
    assert ok and reason == "ok"

    ok_short, _ = is_valid_utterance(0.3, "molo")
    assert not ok_short

    ok_long, _ = is_valid_utterance(25.0, "sawubona " * 20)
    assert not ok_long

    # Extreme low CPS (10s audio with 3 chars -> likely misaligned/unspoken prompt)
    ok_low_cps, _ = is_valid_utterance(10.0, "hey")
    assert not ok_low_cps

    # Extreme high CPS (1s audio with 80 chars -> truncated audio / bad alignment)
    ok_high_cps, _ = is_valid_utterance(1.0, "a" * 80)
    assert not ok_high_cps


def test_find_oov_characters_handles_word_delimiter():
    vocab = set("abcdefghijklmnopqrstuvwxyz|")
    oov = find_oov_characters(["sawubona", "ǃgâi ḓuvha"], vocab, word_delimiter_token="|")
    assert oov["ǃ"] == 1
    assert oov["â"] == 1
    assert oov["ḓ"] == 1
    assert " " not in oov
