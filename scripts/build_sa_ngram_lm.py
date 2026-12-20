"""Build a compact, leak-free multilingual South African word N-gram LM.

Streams full-sentence text exclusively from ``wikimedia/wikipedia`` (20231101)
for 10 South African languages — ``af, en, nso, ss, st, tn, ts, ve, xh, zu`` —
with zero overlap against ``FLEURS`` or ``AfriSwitch`` test sets.

Outputs:
- ``.json.gz`` compact Stupid-Backoff LM (works zero-dependency via
  ``click_asr.eval.beam_decode.CompactBackoffNGramLM``).
- Optional ``.arpa`` text file (for optional ``kenlm`` ``build_binary`` usage).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from click_asr.data.normalize import NormalizationConfig, normalize_text

# Wiki code -> canonical ISO 639-3 + default max articles to stream
DEFAULT_WIKI_LIMITS: dict[str, tuple[str, int]] = {
    "af": ("afr", 3500),
    "en": ("eng", 4000),
    "zu": ("zul", 4000),
    "xh": ("xho", 3000),
    "nso": ("nso", 3000),
    "st": ("sot", 2500),
    "tn": ("tsn", 2500),
    "ts": ("tso", 2500),
    "ve": ("ven", 2000),
    "ss": ("ssw", 2000),
}

_SENT_SPLIT_RE = re.compile(r"[.!?\n]+")
_VALID_WORD_RE = re.compile(r"^[a-zà-öø-ÿāēīōūḓḽṋṱṅšǀǁǂǃ']+$")


def iter_clean_sentences(wiki_code: str, iso_lang: str, max_articles: int, max_words: int):
    """Stream normalized full sentences from ``wikimedia/wikipedia``."""
    cfg = NormalizationConfig(strip_punctuation=True, lowercase=True, keep_apostrophes=True)
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{wiki_code}", split="train", streaming=True)
    words_seen = 0
    for art_idx, ex in enumerate(ds):
        if art_idx >= max_articles or words_seen >= max_words:
            break
        raw = str(ex.get("text") or "")
        for chunk in _SENT_SPLIT_RE.split(raw):
            norm = normalize_text(chunk, lang=iso_lang, config=cfg)
            toks = [t for t in norm.split() if len(t) <= 32 and _VALID_WORD_RE.match(t)]
            if len(toks) < 4:
                continue
            words_seen += len(toks)
            yield toks
            if words_seen >= max_words:
                break


def build_lm(
    *,
    max_words_per_lang: int = 250_000,
    min_unigram_count: int = 2,
    min_bigram_count: int = 3,
    min_trigram_count: int = 3,
    max_unigrams: int = 120_000,
    max_ngrams: int = 250_000,
    backoff_alpha: float = 0.4,
    out_json_gz: Path,
    out_arpa: Path | None = None,
) -> None:
    unigrams: Counter[str] = Counter()
    bigrams: Counter[str] = Counter()
    trigrams: Counter[str] = Counter()

    for wiki_code, (iso_lang, max_articles) in DEFAULT_WIKI_LIMITS.items():
        lang_words = 0
        lang_sents = 0
        try:
            for toks in iter_clean_sentences(wiki_code, iso_lang, max_articles, max_words_per_lang):
                lang_sents += 1
                lang_words += len(toks)
                padded = ["<s>", *toks]
                for w in toks:
                    unigrams[w] += 1
                for a, b in zip(padded, padded[1:], strict=False):
                    bigrams[f"{a} {b}"] += 1
                for a, b, c in zip(padded, padded[1:], padded[2:], strict=False):
                    trigrams[f"{a} {b} {c}"] += 1
            print(f"  [{iso_lang} / {wiki_code}] {lang_sents:>6} sents, {lang_words:>7} words", flush=True)
        except Exception as exc:
            print(f"  [WARN {iso_lang} / {wiki_code}] {type(exc).__name__}: {exc}", flush=True)

    # Filter & prune
    kept_uni = dict(
        sorted(
            ((w, c) for w, c in unigrams.items() if c >= min_unigram_count),
            key=lambda kv: kv[1],
            reverse=True,
        )[:max_unigrams]
    )
    total_uni = float(sum(kept_uni.values()))
    uni_logp = {w: round(math.log(c / total_uni), 4) for w, c in kept_uni.items()}
    unk_logp = round(math.log(1.0 / (total_uni + len(kept_uni) + 1.0)) - 2.0, 4)

    # Compute conditional log-probs for bigrams & trigrams (Stupid Backoff)
    bi_kept = sorted(
        ((k, c) for k, c in bigrams.items() if c >= min_bigram_count),
        key=lambda kv: kv[1],
        reverse=True,
    )
    tri_kept = sorted(
        ((k, c) for k, c in trigrams.items() if c >= min_trigram_count),
        key=lambda kv: kv[1],
        reverse=True,
    )
    # Allocate budget ~60% bigrams / ~40% trigrams
    max_bi = int(max_ngrams * 0.6)
    max_tri = max_ngrams - max_bi
    ngram_logp: dict[str, float] = {}

    bos_count = max(sum(c for k, c in bigrams.items() if k.startswith("<s> ")), 1)
    for k, c in bi_kept[:max_bi]:
        a, b = k.split(" ", 1)
        if b not in kept_uni:
            continue
        denom = bos_count if a == "<s>" else unigrams.get(a, 0)
        if denom <= 0:
            continue
        ngram_logp[k] = round(math.log(c / denom), 4)

    for k, c in tri_kept[:max_tri]:
        a, b, d = k.split(" ", 2)
        if d not in kept_uni:
            continue
        denom = bigrams.get(f"{a} {b}", 0)
        if denom <= 0:
            continue
        ngram_logp[k] = round(math.log(c / denom), 4)

    payload = {
        "order": 3,
        "source": "wikimedia/wikipedia 20231101 (af,en,nso,ss,st,tn,ts,ve,xh,zu)",
        "unk_logp": unk_logp,
        "backoff_alpha": backoff_alpha,
        "unigrams": uni_logp,
        "ngrams": ngram_logp,
    }
    out_json_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_json_gz, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    size_mb = out_json_gz.stat().st_size / (1024 * 1024)
    print(
        f"Saved compact LM -> {out_json_gz} ({size_mb:.2f} MB | "
        f"{len(uni_logp)} unigrams | {len(ngram_logp)} bi/trigrams)",
        flush=True,
    )

    if out_arpa is not None:
        ln10 = math.log(10.0)
        bi_items = [(k, v) for k, v in ngram_logp.items() if k.count(" ") == 1]
        tri_items = [(k, v) for k, v in ngram_logp.items() if k.count(" ") == 2]
        out_arpa.parent.mkdir(parents=True, exist_ok=True)
        with out_arpa.open("w", encoding="utf-8") as fh:
            fh.write("\n\\data\\\n")
            fh.write(f"ngram 1={len(uni_logp) + 2}\n")
            fh.write(f"ngram 2={len(bi_items)}\n")
            fh.write(f"ngram 3={len(tri_items)}\n\n")
            fh.write("\\1-grams:\n")
            fh.write(f"{unk_logp / ln10:.4f}\t<unk>\n")
            fh.write("-99.0000\t<s>\t0.0000\n")
            for w, lp in uni_logp.items():
                fh.write(f"{lp / ln10:.4f}\t{w}\t{math.log10(backoff_alpha):.4f}\n")
            fh.write("\n\\2-grams:\n")
            for k, lp in bi_items:
                fh.write(f"{lp / ln10:.4f}\t{k}\t{math.log10(backoff_alpha):.4f}\n")
            fh.write("\n\\3-grams:\n")
            for k, lp in tri_items:
                fh.write(f"{lp / ln10:.4f}\t{k}\n")
            fh.write("\n\\end\\\n")
        print(f"Saved ARPA LM -> {out_arpa}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean SA multilingual word 3-gram LM.")
    parser.add_argument("--max-words-per-lang", type=int, default=250_000)
    parser.add_argument("--max-unigrams", type=int, default=120_000)
    parser.add_argument("--max-ngrams", type=int, default=250_000)
    parser.add_argument(
        "--out-json-gz",
        type=Path,
        default=Path("lm/sa_multilingual_3gram.json.gz"),
    )
    parser.add_argument("--out-arpa", type=Path, default=None)
    args = parser.parse_args()
    build_lm(
        max_words_per_lang=args.max_words_per_lang,
        max_unigrams=args.max_unigrams,
        max_ngrams=args.max_ngrams,
        out_json_gz=args.out_json_gz,
        out_arpa=args.out_arpa,
    )


if __name__ == "__main__":
    main()
