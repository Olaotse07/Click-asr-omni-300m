"""Inspect base omniASR-CTC model architecture and 13-language CTC vocabulary coverage.

Runs locally (CPU, $0 GPU spend) to verify BEFORE training:
1. Exact `transformers` model & processor classes for `hf-audio/omniasr-ctc-300m-v2`.
2. Special tokens (`pad`, `unk`, `word_delimiter`, `blank`) and total vocab size.
3. Zero-OOV coverage across all 13 target Southern African language orthographies,
   especially Khoekhoegowab clicks (`ǀ ǁ ǃ ǂ` and ASCII forms) and Venda/Sotho/Afrikaans
   diacritics (`ḓ ḽ ṋ ṱ ṅ š ê ë ï ô ö ü`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

from click_asr.data.normalize import NormalizationConfig, normalize_text

# Representative orthographic probes for all 13 target languages
LANGUAGE_ORTHOGRAPHY_PROBES: dict[str, list[str]] = {
    "zul": [
        "sawubona unjani ngicela amanzi",
        "iqanda ixoxo ukuchaza ingcwele ngqondo ngxoxo",
    ],
    "xho": [
        "molo unjani ndiyakuthanda ukuxoxa",
        "iqhude igqirha ingxaki inkcazelo ukucela ukugxotha",
    ],
    "ssw": [
        "sawubona unjani ngiyabonga kakhulu",
        "licembu kucela kucoca kuchaza",
    ],
    "nde": [
        "salibonani linjani ngiyabonga kakhulu",
        "iqiniso ixoxo ukucela ingqondo ukuxoxa",
    ],
    "naq": [
        # Official Unicode Khoekhoegowab click letters + nasalized vowels
        "ǃgâi tsēs ǀkhom ǁnā ǂkhî ǃnâs ǀgôas ǁkhab ǂûb",
        "ǃgâise ǁgoa ǀnam ǂhanub ǃhūb",
    ],
    "nbl": [
        "lotjhani ninjani ngiyathokoza khulu",
        "iqiniso ukucabanga ukuxoxa ingqondo",
    ],
    "afr": [
        "goeiemôre dit is 'n baie mooi dag in suid afrika",
        "geëet reën geïnteresseerd môre wêreld s'n",
    ],
    "eng": [
        "good morning howzit from johannesburg and cape town",
        "we're testing south african english telephony audio",
    ],
    "nso": [
        "thobela le kae ke a leboga kudu",
        "šoma tšhelete bošego go fšega",
    ],
    "sot": [
        "dumela o phela jwang ke a leboha",
        "qala qetella nqoba qhanolla ngqola",
    ],
    "tsn": [
        "dumela o tsogile jang ke a leboga",
        "tšhelete šoma go bua setswana",
    ],
    "tso": [
        "avuxeni mi pfukile njhani ndza khensa swinene",
        "xitsonga ku vulavula swa kahle",
    ],
    "ven": [
        "ndaa ndi matsheloni ri khou livhuwa nga maanda",
        "ḓuvha ḽi khou fhisa ṋama ṱhoho ṅwana",
    ],
}

KHOEKHOE_PROBES_RAW = {
    "unicode_clicks": ["ǀ", "ǁ", "ǂ", "ǃ"],
    "ascii_clicks": ["|", "||", "/", "//", "!", "#", "≠"],
    "venda_diacritics": ["ḓ", "ḽ", "ṋ", "ṱ", "ṅ"],
    "sepedi_sotho_afr": ["š", "ê", "ë", "ï", "ô", "ö", "ü", "á", "é", "â", "î", "û", "ā", "ē", "ī", "ō", "ū", "'"],
}


def inspect_model_vocab(model_id: str, output_json: Path | None = None) -> dict[str, object]:
    config = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    vocab: dict[str, int] = tokenizer.get_vocab()

    unk_id = getattr(tokenizer, "unk_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    word_delim = getattr(tokenizer, "word_delimiter_token", None)

    # Probe exact tokenizer encoding (not just single-char lookup, since SentencePiece/char
    # tokenizers may split or decompose characters differently!)
    probe_results: dict[str, dict[str, object]] = {}
    norm_cfg = NormalizationConfig(normalize_naq_ascii_clicks=True)

    for lang, samples in LANGUAGE_ORTHOGRAPHY_PROBES.items():
        lang_unk_chars: list[str] = []
        roundtrips: list[dict[str, object]] = []
        for s in samples:
            norm = normalize_text(s, lang=lang, config=norm_cfg)
            encoded = tokenizer(norm)
            ids = encoded["input_ids"]
            decoded = tokenizer.decode(ids, skip_special_tokens=False, group_tokens=False)
            n_unk = sum(1 for i in ids if unk_id is not None and i == unk_id)

            # Check per-character encoding so we pinpoint the exact missing glyph(s)
            for ch in set(norm):
                if ch == " ":
                    continue
                ch_ids = tokenizer(ch)["input_ids"]
                if not ch_ids or (unk_id is not None and all(i == unk_id for i in ch_ids)):
                    if ch not in lang_unk_chars:
                        lang_unk_chars.append(ch)

            roundtrips.append(
                {
                    "normalized": norm,
                    "decoded": decoded,
                    "num_tokens": len(ids),
                    "num_unk": n_unk,
                }
            )
        probe_results[lang] = {
            "missing_chars": sorted(lang_unk_chars),
            "zero_unk": len(lang_unk_chars) == 0 and all(r["num_unk"] == 0 for r in roundtrips),
            "samples": roundtrips,
        }

    special_char_support: dict[str, dict[str, object]] = {}
    for group_name, chars in KHOEKHOE_PROBES_RAW.items():
        group_map: dict[str, object] = {}
        for ch in chars:
            ids = tokenizer(ch)["input_ids"]
            in_direct_vocab = ch in vocab
            maps_to_unk = (not ids) or (unk_id is not None and all(i == unk_id for i in ids))
            group_map[ch] = {
                "codepoint": f"U+{ord(ch):04X}" if len(ch) == 1 else "multi",
                "in_vocab": in_direct_vocab,
                "token_ids": ids,
                "tokens": tokenizer.convert_ids_to_tokens(ids) if ids else [],
                "maps_to_unk": maps_to_unk,
            }
        special_char_support[group_name] = group_map

    report: dict[str, object] = {
        "model_id": model_id,
        "model_type": getattr(config, "model_type", None),
        "architectures": getattr(config, "architectures", None),
        "tokenizer_class": type(tokenizer).__name__,
        "vocab_size": len(vocab),
        "config_vocab_size": getattr(config, "vocab_size", None),
        "special_tokens": {
            "blank_token_id": getattr(config, "blank_token_id", None),
            "pad_token": getattr(tokenizer, "pad_token", None),
            "pad_token_id": pad_id,
            "unk_token": getattr(tokenizer, "unk_token", None),
            "unk_token_id": unk_id,
            "word_delimiter_token": word_delim,
            "bos_token": getattr(tokenizer, "bos_token", None),
            "eos_token": getattr(tokenizer, "eos_token", None),
        },
        "all_13_langs_zero_unk": all(v["zero_unk"] for v in probe_results.values()),
        "special_char_support": special_char_support,
        "per_language_probes": probe_results,
    }

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect omniASR-CTC model & 13-lang vocab coverage.")
    parser.add_argument("--model-id", default="hf-audio/omniasr-ctc-300m-v2")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/baselines/vocab_audit_omniasr_300m_v2.json"),
    )
    args = parser.parse_args()

    report = inspect_model_vocab(args.model_id, output_json=args.output_json)
    print(f"Model:           {report['model_id']}")
    print(f"Model Type:      {report['model_type']}")
    print(f"Architectures:   {report['architectures']}")
    print(f"Tokenizer:       {report['tokenizer_class']}")
    print(f"Vocab Size:      {report['vocab_size']} (config={report['config_vocab_size']})")
    print(f"Special Tokens:  {report['special_tokens']}")
    print(f"All 13 Zero-UNK: {report['all_13_langs_zero_unk']}")
    print("\nSpecial character probe:")
    special: dict[str, dict[str, dict[str, object]]] = report["special_char_support"]  # type: ignore[assignment]
    for group, mapping in special.items():
        missing = [ch for ch, info in mapping.items() if info["maps_to_unk"]]
        ok = [ch for ch, info in mapping.items() if not info["maps_to_unk"]]
        print(f"  {group:18s}: OK={ok} | UNK={missing}")

    print("\nPer-language probe:")
    probes: dict[str, dict[str, object]] = report["per_language_probes"]  # type: ignore[assignment]
    for lang, info in probes.items():
        status = "PASS" if info["zero_unk"] else f"MISSING={info['missing_chars']}"
        print(f"  {lang}: {status}")
    print(f"\nSaved full report -> {args.output_json}")


if __name__ == "__main__":
    main()
