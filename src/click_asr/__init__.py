"""click-asr: Multilingual Southern African & Click ASR (13 languages, CPU-ONNX)."""

__version__ = "0.1.0"

# Canonical 13 target languages (ISO 639-3).
# South African isiNdebele (`nbl`) and Zimbabwean Northern Ndebele (`nde`) are
# explicitly kept distinct throughout manifests, training, and evaluation.
TARGET_LANGUAGES: dict[str, dict[str, object]] = {
    "zul": {"name": "isiZulu", "iso639_1": "zu", "click": True, "family": "nguni"},
    "xho": {"name": "isiXhosa", "iso639_1": "xh", "click": True, "family": "nguni"},
    "ssw": {"name": "siSwati", "iso639_1": "ss", "click": True, "family": "nguni"},
    "nde": {
        "name": "Northern / Zimbabwean Ndebele",
        "iso639_1": "nd",
        "click": True,
        "family": "nguni",
    },
    "naq": {
        "name": "Khoekhoegowab",
        "iso639_1": None,
        "click": True,
        "family": "khoe",
    },
    "nbl": {
        "name": "isiNdebele (South African)",
        "iso639_1": "nr",
        "click": True,
        "family": "nguni",
    },
    "afr": {"name": "Afrikaans", "iso639_1": "af", "click": False, "family": "germanic"},
    "eng": {
        "name": "South African English",
        "iso639_1": "en",
        "click": False,
        "family": "germanic",
    },
    "nso": {
        "name": "Sepedi (Northern Sotho)",
        "iso639_1": None,
        "click": False,
        "family": "sotho_tswana",
    },
    "sot": {
        "name": "Sesotho (Southern Sotho)",
        "iso639_1": "st",
        "click": True,
        "family": "sotho_tswana",
    },
    "tsn": {"name": "Setswana", "iso639_1": "tn", "click": False, "family": "sotho_tswana"},
    "tso": {"name": "Xitsonga", "iso639_1": "ts", "click": False, "family": "tsonga"},
    "ven": {"name": "Tshivenda", "iso639_1": "ve", "click": False, "family": "venda"},
}

# Normalization map from common dataset aliases to canonical ISO 639-3 codes.
LANG_ALIAS_TO_ISO3: dict[str, str] = {
    # Canonical ISO 639-3
    "zul": "zul",
    "xho": "xho",
    "ssw": "ssw",
    "nde": "nde",
    "naq": "naq",
    "nbl": "nbl",
    "afr": "afr",
    "eng": "eng",
    "nso": "nso",
    "sot": "sot",
    "tsn": "tsn",
    "tso": "tso",
    "ven": "ven",
    # ISO 639-1 / basis-click-speech / NCHLT / FLEURS / Lwazi variants
    "zu": "zul",
    "zu_za": "zul",
    "zulu": "zul",
    "isizulu": "zul",
    "xh": "xho",
    "xh_za": "xho",
    "xhosa": "xho",
    "isixhosa": "xho",
    "ss": "ssw",
    "ss_za": "ssw",
    "swati": "ssw",
    "siswati": "ssw",
    "nd": "nde",
    "nd_zw": "nde",
    "zimbabwean_ndebele": "nde",
    "northern_ndebele": "nde",
    "nama": "naq",
    "damara": "naq",
    "khoekhoe": "naq",
    "khoekhoegowab": "naq",
    "nr": "nbl",
    "nr_za": "nbl",
    "nbl_za": "nbl",
    "isindebele": "nbl",
    "southern_ndebele": "nbl",
    "af": "afr",
    "af_za": "afr",
    "afrikaans": "afr",
    "en": "eng",
    "en_za": "eng",
    "en-za": "eng",
    "eng_za": "eng",
    "eng-za": "eng",
    "en_us": "eng",
    "english": "eng",
    "nso_za": "nso",
    "sepedi": "nso",
    "northern_sotho": "nso",
    "pedi": "nso",
    "st": "sot",
    "st_za": "sot",
    "sot_za": "sot",
    "sesotho": "sot",
    "southern_sotho": "sot",
    "tn": "tsn",
    "tn_za": "tsn",
    "tsn_za": "tsn",
    "set": "tsn",  # odyssey-sa-voice-corpus-v0.1 uses `set` for Setswana
    "setswana": "tsn",
    "tswana": "tsn",
    "ts": "tso",
    "ts_za": "tso",
    "tso_za": "tso",
    "xitsonga": "tso",
    "tsonga": "tso",
    "ve": "ven",
    "ve_za": "ven",
    "ven_za": "ven",
    "tshivenda": "ven",
    "venda": "ven",
}


def canonicalize_lang(code: str) -> str:
    """Normalize a language code or name to one of the 13 canonical ISO 639-3 codes."""
    key = code.strip().lower().replace(" ", "_")
    if key in LANG_ALIAS_TO_ISO3:
        return LANG_ALIAS_TO_ISO3[key]
    raise ValueError(
        f"Unknown language code {code!r}. Expected one of {sorted(TARGET_LANGUAGES)} "
        f"or a recognized alias."
    )
