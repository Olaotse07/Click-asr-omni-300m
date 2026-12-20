"""Lightweight rule-based Inverse Text Normalization (ITN) for ASR post-processing.

Focused on deterministic English cardinal number conversion (including glued forms
such as ``twentyfive`` -> ``25`` emitted by CTC decoders) while leaving South
African indigenous words and click orthographies untouched.
"""

from __future__ import annotations

import re

_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

_GLUED_COMPOUND_RE = re.compile(
    r"\b("
    + "|".join(_TENS.keys())
    + r")("
    + "|".join(k for k, v in _UNITS.items() if 1 <= v <= 9)
    + r")\b"
)

_NUMBER_WORDS = set(_UNITS) | set(_TENS) | set(_SCALES)
_SINGLE_AMBIGUOUS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}


def _split_glued_tens(text: str) -> str:
    """Split CTC-fused compounds like ``twentyfive`` -> ``twenty five``."""
    return _GLUED_COMPOUND_RE.sub(r"\1 \2", text)


def _parse_number_span(tokens: list[str]) -> int | None:
    """Parse a validated list of English number words (with optional ``and``) into an int."""
    if not tokens:
        return None
    total = 0
    current = 0
    seen_number = False
    for tok in tokens:
        if tok == "and":
            continue
        if tok in _UNITS:
            current += _UNITS[tok]
            seen_number = True
        elif tok in _TENS:
            current += _TENS[tok]
            seen_number = True
        elif tok == "hundred":
            current = (current or 1) * 100
            seen_number = True
        elif tok in _SCALES:
            scale = _SCALES[tok]
            current = (current or 1) * scale
            total += current
            current = 0
            seen_number = True
        else:
            return None
    if not seen_number:
        return None
    return total + current


def normalize_english_numbers(
    text: str,
    *,
    convert_single_digits: bool = False,
) -> str:
    """Convert spelled-out English cardinal numbers in ``text`` to digits.

    By default keeps isolated single digits (``"one"``, ``"two"``) as words to
    avoid hurting prose (e.g. ``"one of the"``), while always converting multi-word
    numbers (``"twenty five"`` -> ``"25"``, ``"one hundred and fifty"`` -> ``"150"``),
    teens/tens (``"thirty"`` -> ``"30"``), and glued compounds (``"twentyfive"`` -> ``"25"``).
    """
    if not text:
        return text

    prepped = _split_glued_tens(text)
    tokens = prepped.split()
    out: list[str] = []
    i = 0
    n = len(tokens)

    while i < n:
        low = tokens[i].lower()
        if low in _NUMBER_WORDS:
            j = i
            span: list[str] = []
            while j < n:
                t = tokens[j].lower()
                if t in _NUMBER_WORDS:
                    span.append(t)
                    j += 1
                elif t == "and" and j + 1 < n and tokens[j + 1].lower() in _NUMBER_WORDS:
                    # Only bridge `and` after `hundred` / `thousand` / `million`
                    if span and span[-1] in _SCALES:
                        span.append(t)
                        j += 1
                    else:
                        break
                else:
                    break

            # Trim any trailing `and`
            while span and span[-1] == "and":
                span.pop()
                j -= 1

            # Avoid collapsing two adjacent independent single digits like "two three"
            is_single_word = len(span) == 1
            if is_single_word and span[0] in _SINGLE_AMBIGUOUS and not convert_single_digits:
                out.append(tokens[i])
                i += 1
                continue

            # Guard against standalone scale words without multiplier (e.g. "hundred" -> keep)
            if is_single_word and span[0] in _SCALES:
                out.append(tokens[i])
                i += 1
                continue

            # Avoid collapsing "one one" / "two three" into addition
            if len(span) >= 2 and all(t in _UNITS for t in span):
                out.extend(tokens[i:j])
                i = j
                continue

            # Avoid collapsing repeated tens/units like "twenty thirty"
            has_invalid_pair = False
            for a, b in zip(span, span[1:], strict=False):
                if a in _TENS and b in _TENS:
                    has_invalid_pair = True
                    break
                if a in _UNITS and b in _UNITS:
                    has_invalid_pair = True
                    break
            if has_invalid_pair:
                out.extend(tokens[i:j])
                i = j
                continue

            value = _parse_number_span(span)
            if value is not None:
                out.append(str(value))
                i = j
                continue

        out.append(tokens[i])
        i += 1

    return " ".join(out)


def apply_itn(text: str, *, lang: str | None = None) -> str:
    """Apply lightweight Inverse Text Normalization.

    Only applies English cardinal normalization when ``lang`` is ``"eng"`` / ``"en"``
    or unspecified (safe on SA text because English tens/compound regexes do not
    collide with standard Bantu/Afrikaans/Khoekhoe words).
    """
    code = (lang or "").strip().lower()
    if code in {"", "eng", "en", "en_us", "en_za"}:
        return normalize_english_numbers(text)
    return text
