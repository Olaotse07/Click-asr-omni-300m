"""Text normalization, non-speech cue stripping, and orthography/vocab hygiene.

Designed specifically for the 13 target Southern African languages:
- 11 official SA languages (zul, xho, ssw, nbl, afr, eng, nso, sot, tsn, tso, ven)
- Khoekhoegowab (naq) with 4 primary click symbols (ǀ, ǁ, ǃ, ǂ)
- Northern / Zimbabwean Ndebele (nde)
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

# Official IPA / Khoekhoegowab Unicode click letters:
#   U+01C0 LATIN LETTER DENTAL CLICK       (ǀ)
#   U+01C1 LATIN LETTER LATERAL CLICK      (ǁ)
#   U+01C2 LATIN LETTER ALVEOLAR CLICK     (ǂ)  [palatal in Khoekhoe orthography]
#   U+01C3 LATIN LETTER RETROFLEX CLICK    (ǃ)  [alveolar in Khoekhoe orthography]
KHOEKHOE_CLICK_CHARS: frozenset[str] = frozenset({"\u01c0", "\u01c1", "\u01c2", "\u01c3"})

# Language-critical diacritics across Venda, Afrikaans, Sotho-Tswana, and Khoekhoegowab
SA_DIACRITIC_CHARS: frozenset[str] = frozenset(
    # Tshivenda (under-dots / circumflex-below / over-dot)
    "ḓḽṋṱṅ"
    # Sepedi / Sesotho / Setswana
    "šêô"
    # Afrikaans & Khoekhoegowab vowels (circumflex, diaeresis, acute, grave, macron)
    "áàâäéèêëíìîïóòôöúùûüāēīōū"
)

# Bracketed non-speech cues in basis-click-speech (`emotion-single`) and similar corpora,
# e.g. [sigh], [scoff], [tongue click], [laugh], [pause], <noise>, <unk>.
_BRACKET_CUE_RE = re.compile(r"\[[^\[\]]*\]")
_ANGLE_TAG_RE = re.compile(r"<[^<>]*>")
_WHITESPACE_RE = re.compile(r"\s+")

# Typographic quotes / apostrophes to normalize to ASCII apostrophe
_APOSTROPHE_MAP = str.maketrans(
    {
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u02bc": "'",  # modifier letter apostrophe
        "\u0060": "'",  # grave accent used as apostrophe
        "\u00b4": "'",  # acute accent used as apostrophe
    }
)

# Dashes that act as word separators
_DASH_MAP = str.maketrans(
    {
        "\u2010": " ",  # hyphen
        "\u2011": " ",  # non-breaking hyphen
        "\u2012": " ",  # figure dash
        "\u2013": " ",  # en dash
        "\u2014": " ",  # em dash
        "\u2212": " ",  # minus sign
        "-": " ",
    }
)

# Punctuation to strip (explicitly EXCLUDES Khoekhoe click letters ǀ ǁ ǃ ǂ and apostrophe ')
_PUNCT_STRIP_RE = re.compile(
    r'["“”„‟«»()\{\}.,;:?¡¿…/\\|@#$%^&*_+=~`]+'
)

# Standalone exclamation mark (trailing sentence punctuation) vs Khoekhoegowab word-initial/medial `!`
_TRAILING_EXCL_RE = re.compile(r"(?<!\S)!+(?!\S)|(?<=\w)!+(?=\s|$)")


@dataclass(frozen=True)
class NormalizationConfig:
    """Configuration controlling text normalization for training and evaluation."""

    lowercase: bool = True
    strip_bracket_cues: bool = True
    strip_angle_tags: bool = True
    strip_punctuation: bool = True
    replace_hyphens_with_space: bool = True
    keep_apostrophes: bool = True
    # Map ASCII Khoekhoegowab click fallbacks (||, |, //, /, ≠, #, word-attached !) to
    # Unicode click letters (ǁ, ǀ, ǂ, ǃ) when lang == "naq".
    # Keep False by default unless confirmed necessary for the model's tokenizer vocab.
    normalize_naq_ascii_clicks: bool = False


def strip_non_speech_cues(
    text: str,
    *,
    strip_brackets: bool = True,
    strip_angles: bool = True,
) -> str:
    """Remove bracketed stage/paralinguistic cues like `[sigh]` or `[tongue click]`."""
    cleaned = text
    if strip_brackets:
        cleaned = _BRACKET_CUE_RE.sub(" ", cleaned)
    if strip_angles:
        cleaned = _ANGLE_TAG_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_naq_ascii_clicks(text: str) -> str:
    """Convert common ASCII Khoekhoegowab click transcriptions to Unicode click letters.

    Mappings (applied in order to avoid partial matches):
    - `||` or `//` -> `ǁ` (U+01C1 lateral click)
    - `|` or `/`   -> `ǀ` (U+01C0 dental click)
    - `≠` or `#`   -> `ǂ` (U+01C2 palatal click)
    - `!` followed by a letter/vowel (e.g. `!gâi`, `k!o`) -> `ǃ` (U+01C3 alveolar click)
    """
    out = text.replace("||", "\u01c1").replace("//", "\u01c1")
    out = out.replace("|", "\u01c0").replace("/", "\u01c0")
    out = out.replace("≠", "\u01c2").replace("#", "\u01c2")
    # Convert `!` when directly preceding a word character (click onset), leaving
    # sentence-final exclamation marks untouched.
    out = re.sub(r"!(?=[A-Za-zÀ-ÖØ-öø-ÿāēīōū])", "\u01c3", out)
    return out


def normalize_text(
    text: str,
    *,
    lang: str | None = None,
    config: NormalizationConfig | None = None,
) -> str:
    """Normalize a transcript deterministically while preserving SA diacritics and clicks.

    Rules:
    1. Unicode NFC normalization (composes diacritics canonically).
    2. Strip bracketed cues (`[sigh]`, `[tongue click]`, etc.) & optional `<tags>`.
    3. Normalize typographic apostrophes to ASCII `'`.
    4. Optionally convert ASCII Khoekhoegowab click markers to Unicode (`ǀ ǁ ǃ ǂ`) when `lang == "naq"`.
    5. Preserve Unicode click letters (`ǀ ǁ ǃ ǂ`) and all SA diacritics (`ḓ ḽ ṋ ṱ ṅ š ê ô ...`).
    6. Strip punctuation cleanly without destroying Afrikaans `'n` or word-internal apostrophes.
    7. Lowercase (if enabled) and collapse whitespace.
    """
    if not text:
        return ""

    cfg = config or NormalizationConfig()

    # 1. Canonical Unicode NFC
    out = unicodedata.normalize("NFC", text)

    # 2. Strip bracketed non-speech cues and angle tags
    out = strip_non_speech_cues(
        out,
        strip_brackets=cfg.strip_bracket_cues,
        strip_angles=cfg.strip_angle_tags,
    )

    # 3. Normalize apostrophes
    out = out.translate(_APOSTROPHE_MAP)

    # 4. Optional Khoekhoegowab ASCII click canonicalization BEFORE punctuation stripping
    is_naq = (lang or "").strip().lower() in {"naq", "nama", "damara", "khoekhoegowab"}
    if is_naq and cfg.normalize_naq_ascii_clicks:
        out = normalize_naq_ascii_clicks(out)

    # 5. Hyphen handling
    if cfg.replace_hyphens_with_space:
        out = out.translate(_DASH_MAP)

    # 6. Punctuation stripping (careful to preserve Khoekhoe clicks!)
    if cfg.strip_punctuation:
        if is_naq:
            # In Khoekhoegowab, if ASCII `!` wasn't converted, preserve word-onset `!`
            # (e.g. `!gâi`) and only strip trailing/standalone `!`.
            out = _TRAILING_EXCL_RE.sub(" ", out)
            if not cfg.normalize_naq_ascii_clicks:
                # Preserve `/` and `|` and `≠` in case dataset uses ASCII click orthography
                out = re.sub(r'["“”„‟«»()\{\}.,;:?¡¿…\\@$%^&*_+=~`]+', " ", out)
            else:
                out = _PUNCT_STRIP_RE.sub(" ", out)
                out = out.replace("!", " ")
        else:
            out = _PUNCT_STRIP_RE.sub(" ", out)
            out = out.replace("!", " ")

        if not cfg.keep_apostrophes:
            out = out.replace("'", "")
        else:
            # Remove stray standalone apostrophes not attached to a word, while keeping
            # contractions (`don't`, `s'n`) and Afrikaans `'n`.
            out = re.sub(r"(?<!\S)'+(?!\S)", " ", out)
            # Collapse repeated apostrophes (e.g. ''word'') to single or strip quotes
            out = re.sub(r"'{2,}", " ", out)

    # 7. Lowercase & collapse whitespace (NFC again after lowercasing for safety)
    if cfg.lowercase:
        out = out.lower()

    out = unicodedata.normalize("NFC", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def is_valid_utterance(
    duration_sec: float,
    normalized_text: str,
    *,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 20.0,
    min_chars: int = 1,
    min_chars_per_sec: float = 1.5,
    max_chars_per_sec: float = 35.0,
) -> tuple[bool, str]:
    """Validate audio duration and transcript length/rate to catch noisy outliers.

    Particularly important for `basis-click-speech` where `given_line` is an
    instructed prompt (ASR-screened for gross deviations) rather than 100%
    human post-transcribed text.

    Returns:
        `(is_valid, reason)` where `reason` is `"ok"` if valid.
    """
    if duration_sec < min_duration_sec:
        return False, f"too_short ({duration_sec:.2f}s < {min_duration_sec}s)"
    if duration_sec > max_duration_sec:
        return False, f"too_long ({duration_sec:.2f}s > {max_duration_sec}s)"

    text = normalized_text.strip()
    n_chars = len(text)
    if n_chars < min_chars:
        return False, "empty_text"

    cps = n_chars / duration_sec
    if cps < min_chars_per_sec:
        return False, f"low_char_rate ({cps:.2f} cps < {min_chars_per_sec})"
    if cps > max_chars_per_sec:
        return False, f"high_char_rate ({cps:.2f} cps > {max_chars_per_sec})"

    return True, "ok"


def find_oov_characters(
    texts: Iterable[str],
    vocab_tokens: set[str] | Iterable[str],
    *,
    word_delimiter_token: str = "|",
) -> Counter[str]:
    """Count characters in `texts` that are absent from `vocab_tokens`.

    Note: Many Wav2Vec2/OmniASR CTC vocabularies encode space as `|` or `▁`.
    If space `" "` is represented by `word_delimiter_token` in the vocab, spaces
    are treated as in-vocabulary.
    """
    vocab = set(vocab_tokens)
    has_space = (" " in vocab) or (word_delimiter_token in vocab) or ("▁" in vocab)
    oov: Counter[str] = Counter()
    for text in texts:
        for ch in text:
            if ch == " " and has_space:
                continue
            if ch not in vocab:
                oov[ch] += 1
    return oov
