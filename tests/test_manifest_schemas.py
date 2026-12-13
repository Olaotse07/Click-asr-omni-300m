"""Unit tests validating verified HF schema mappings in prepare_manifests.py."""

import importlib.util
from pathlib import Path

from click_asr import TARGET_LANGUAGES, canonicalize_lang
from click_asr.data.normalize import normalize_text

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_manifests.py"
_SPEC = importlib.util.spec_from_file_location("prepare_manifests", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_basis_scripted_configs_cover_5_click_langs_without_conversation():
    configs = _MOD.BASIS_SCRIPTED_CONFIGS
    assert len(configs) == 13
    parts = {part for _, part, _ in configs}
    langs = {lang for _, _, lang in configs}
    assert parts == {"read", "emotion-series", "emotion-single"}
    assert "conversation" not in parts
    assert langs == {"zul", "xho", "ssw", "nde", "naq"}
    assert all(cfg_name.startswith(f"{part}-") for cfg_name, part, _ in configs)


def test_nchlt_and_swivuriso_configs_are_canonical_target_languages():
    assert len(_MOD.NCHLT_LANG_CONFIGS) == 10
    assert len(_MOD.SWIVURISO_LANGS) == 7
    for iso in (*_MOD.NCHLT_LANG_CONFIGS, *_MOD.SWIVURISO_LANGS):
        assert iso in TARGET_LANGUAGES


def test_lwazi_languages_and_speaker_path_extraction():
    lwazi_langs = [
        "isindebele",
        "isixhosa",
        "isizulu",
        "sepedi",
        "sesotho",
        "setswana",
        "siswati",
        "tshivenda",
        "xitsonga",
    ]
    mapped = {canonicalize_lang(x) for x in lwazi_langs}
    assert mapped == {"nbl", "xho", "zul", "nso", "sot", "tsn", "ssw", "ven", "tso"}

    spk = _MOD.parse_lwazi_speaker_id(
        "ASR.Lwazi.Nbl.1.0/audio/isindebele_001/isindebele_001_01.wav", "nbl"
    )
    assert spk == "lwazi:isindebele_001"

    # Lwazi transcripts contain `[n]` noise tags which must be stripped cleanly
    assert normalize_text("[n] ematjhumi amabili nantathu.", lang="nbl") == (
        "ematjhumi amabili nantathu"
    )
