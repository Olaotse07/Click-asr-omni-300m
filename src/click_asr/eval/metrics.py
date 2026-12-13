"""Evaluation metrics: WER, CER, and Southern African Click-Consonant CER.

Computes:
1. Standard corpus-level WER and CER (via `jiwer`, safe on empty edge cases).
2. Signature **Click-Consonant Error Rate (Click-CER)** on click-bearing languages:
   - Nguni (`zul`, `xho`, `ssw`, `nbl`, `nde`): `c`, `q`, `x` and their full
     aspirated/voiced/nasalized clusters (`ngc`, `ngq`, `ngx`, `ch`, `qh`, `xh`,
     `gc`, `gq`, `gx`, `nc`, `nq`, `nx`, `nkc`, `nkq`, `nkx`, etc.).
   - Sesotho (`sot`): `q` and its clusters (`qh`, `nq`, `nqh`, `ngq`, `q`).
   - Khoekhoegowab (`naq`): 4 click influxes (`ǀ`, `ǁ`, `ǃ`, `ǂ`) x 5 effluxes
     (`kh`, `g`, `h`, `n`, plain) = 20 click phonemes.
3. Both **Click-Cluster CER** (exact click + voicing/aspiration/nasalization) and
   **Click-Place CER** (primary click place `c/q/x` or `ǀ/ǁ/ǃ/ǂ`), plus click
   recall, precision, and top click confusion pairs for failure-mode audits.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import jiwer

from click_asr import TARGET_LANGUAGES, canonicalize_lang
from click_asr.data.normalize import NormalizationConfig, normalize_text

# Longest-first regexes for click-cluster extraction per language family
_NGUNI_CLICK_CLUSTER_RE = re.compile(
    r"ngch|ngqh|ngxh|nkc|nkq|nkx|ngc|ngq|ngx|nch|nqh|nxh|"
    r"ch|gc|nc|kc|qh|gq|nq|kq|xh|gx|nx|kx|[cqx]"
)
_NGUNI_CLICK_PLACE_RE = re.compile(r"[cqx]")

_SOTHO_CLICK_CLUSTER_RE = re.compile(r"ngqh|ngq|nqh|qh|nq|q")
_SOTHO_CLICK_PLACE_RE = re.compile(r"q")

# Khoekhoegowab 20 click phonemes: 4 influxes (ǀ, ǁ, ǃ, ǂ) x 5 effluxes (kh, g, h, n, plain)
# Order `kh` before `k`/`h` so greedy match captures the full affricated accompaniment.
_KHOEKHOE_CLICK_CLUSTER_RE = re.compile(r"[\u01c0\u01c1\u01c2\u01c3](?:kh|[ghn])?")
_KHOEKHOE_CLICK_PLACE_RE = re.compile(r"[\u01c0\u01c1\u01c2\u01c3]")

CLICK_LANGUAGES: frozenset[str] = frozenset(
    lang for lang, meta in TARGET_LANGUAGES.items() if meta["click"]
)


@dataclass(frozen=True)
class EditStats:
    """Sequence-level Levenshtein alignment counts."""

    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_len: int
    hyp_len: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float | None:
        if self.ref_len == 0:
            return 0.0 if self.hyp_len == 0 else None
        return self.errors / self.ref_len

    @property
    def recall(self) -> float | None:
        if self.ref_len == 0:
            return None
        return self.hits / self.ref_len

    @property
    def precision(self) -> float | None:
        if self.hyp_len == 0:
            return None
        return self.hits / self.hyp_len


def _align_sequences(
    ref: Sequence[str],
    hyp: Sequence[str],
) -> tuple[EditStats, list[tuple[str, str]]]:
    """Compute exact minimum-edit alignment and substitution/deletion/insertion pairs."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=match/sub, 1=del, 2=ins

    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 2

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            cost_sub = dp[i - 1][j - 1] + (0 if r_tok == hyp[j - 1] else 1)
            cost_del = dp[i - 1][j] + 1
            cost_ins = dp[i][j - 1] + 1
            best = cost_sub
            op = 0
            if cost_del < best:
                best = cost_del
                op = 1
            if cost_ins < best:
                best = cost_ins
                op = 2
            dp[i][j] = best
            bt[i][j] = op

    subs = dels = ins = hits = 0
    confusions: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if i > 0 and j > 0 and op == 0:
            if ref[i - 1] == hyp[j - 1]:
                hits += 1
            else:
                subs += 1
                confusions.append((ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 1):
            dels += 1
            confusions.append((ref[i - 1], "<DEL>"))
            i -= 1
        else:
            ins += 1
            confusions.append(("<INS>", hyp[j - 1]))
            j -= 1

    confusions.reverse()
    return (
        EditStats(
            substitutions=subs,
            deletions=dels,
            insertions=ins,
            hits=hits,
            ref_len=n,
            hyp_len=m,
        ),
        confusions,
    )


def extract_click_tokens(
    text: str,
    lang: str,
    *,
    mode: str = "cluster",
) -> list[str]:
    """Extract ordered click graphemes/clusters from a normalized utterance.

    Args:
        text: Normalized (lowercased, NFC) transcript.
        lang: ISO 639-3 (or alias) language code.
        mode: `"cluster"` for full voicing/aspiration/nasalization click clusters
              (e.g. `ngc`, `xh`, `ǃkh`), or `"place"` for base click symbols
              (`c/q/x` or `ǀ/ǁ/ǃ/ǂ`).
    """
    iso = canonicalize_lang(lang)
    if iso not in CLICK_LANGUAGES:
        return []

    lowered = text.lower()
    if iso == "naq":
        pattern = _KHOEKHOE_CLICK_CLUSTER_RE if mode == "cluster" else _KHOEKHOE_CLICK_PLACE_RE
    elif iso == "sot":
        pattern = _SOTHO_CLICK_CLUSTER_RE if mode == "cluster" else _SOTHO_CLICK_PLACE_RE
    else:
        # Nguni: zul, xho, ssw, nbl, nde
        pattern = _NGUNI_CLICK_CLUSTER_RE if mode == "cluster" else _NGUNI_CLICK_PLACE_RE

    return pattern.findall(lowered)


def compute_wer_cer(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> dict[str, float]:
    """Compute corpus-level WER and CER safely (filtering empty reference pairs)."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses."
        )

    valid_pairs = [
        (r.strip(), h.strip()) for r, h in zip(references, hypotheses, strict=True) if r.strip()
    ]
    if not valid_pairs:
        return {"wer": 0.0, "cer": 0.0, "num_utterances": 0}

    refs, hyps = zip(*valid_pairs, strict=True)
    wer_val = float(jiwer.wer(list(refs), list(hyps)))
    cer_val = float(jiwer.cer(list(refs), list(hyps)))
    return {
        "wer": round(wer_val, 6),
        "cer": round(cer_val, 6),
        "num_utterances": len(valid_pairs),
    }


def compute_click_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
    lang: str,
    *,
    top_k_confusions: int = 10,
) -> dict[str, object]:
    """Compute Click-Cluster CER, Click-Place CER, Click Recall/Precision & confusions."""
    iso = canonicalize_lang(lang)
    if iso not in CLICK_LANGUAGES:
        return {
            "is_click_language": False,
            "click_cluster_cer": None,
            "click_place_cer": None,
            "click_recall": None,
            "click_precision": None,
            "ref_clicks": 0,
            "hyp_clicks": 0,
            "top_confusions": [],
        }

    cluster_subs = cluster_dels = cluster_ins = cluster_hits = 0
    cluster_ref_total = cluster_hyp_total = 0
    place_subs = place_dels = place_ins = place_hits = 0
    place_ref_total = place_hyp_total = 0
    confusion_counter: Counter[tuple[str, str]] = Counter()

    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_clusters = extract_click_tokens(ref, iso, mode="cluster")
        hyp_clusters = extract_click_tokens(hyp, iso, mode="cluster")
        c_stats, c_confs = _align_sequences(ref_clusters, hyp_clusters)
        cluster_subs += c_stats.substitutions
        cluster_dels += c_stats.deletions
        cluster_ins += c_stats.insertions
        cluster_hits += c_stats.hits
        cluster_ref_total += c_stats.ref_len
        cluster_hyp_total += c_stats.hyp_len
        confusion_counter.update(c_confs)

        ref_places = extract_click_tokens(ref, iso, mode="place")
        hyp_places = extract_click_tokens(hyp, iso, mode="place")
        p_stats, _ = _align_sequences(ref_places, hyp_places)
        place_subs += p_stats.substitutions
        place_dels += p_stats.deletions
        place_ins += p_stats.insertions
        place_hits += p_stats.hits
        place_ref_total += p_stats.ref_len
        place_hyp_total += p_stats.hyp_len

    c_total_stats = EditStats(
        substitutions=cluster_subs,
        deletions=cluster_dels,
        insertions=cluster_ins,
        hits=cluster_hits,
        ref_len=cluster_ref_total,
        hyp_len=cluster_hyp_total,
    )
    p_total_stats = EditStats(
        substitutions=place_subs,
        deletions=place_dels,
        insertions=place_ins,
        hits=place_hits,
        ref_len=place_ref_total,
        hyp_len=place_hyp_total,
    )

    top_confusions = [
        {"ref": r, "hyp": h, "count": cnt}
        for (r, h), cnt in confusion_counter.most_common(top_k_confusions)
    ]

    return {
        "is_click_language": True,
        "click_cluster_cer": (
            round(c_total_stats.error_rate, 6) if c_total_stats.error_rate is not None else None
        ),
        "click_place_cer": (
            round(p_total_stats.error_rate, 6) if p_total_stats.error_rate is not None else None
        ),
        "click_recall": (
            round(c_total_stats.recall, 6) if c_total_stats.recall is not None else None
        ),
        "click_precision": (
            round(c_total_stats.precision, 6) if c_total_stats.precision is not None else None
        ),
        "ref_clicks": cluster_ref_total,
        "hyp_clicks": cluster_hyp_total,
        "click_errors": {
            "substitutions": cluster_subs,
            "deletions": cluster_dels,
            "insertions": cluster_ins,
        },
        "top_confusions": top_confusions,
    }


def evaluate_predictions(
    references: Sequence[str],
    hypotheses: Sequence[str],
    langs: Sequence[str],
    *,
    is_telephony: Sequence[bool] | None = None,
    norm_config: NormalizationConfig | None = None,
) -> dict[str, object]:
    """Compute complete multilingual, click-consonant, and telephony evaluation summary."""
    n = len(references)
    if len(hypotheses) != n or len(langs) != n:
        raise ValueError("references, hypotheses, and langs must have identical lengths.")
    if is_telephony is not None and len(is_telephony) != n:
        raise ValueError("is_telephony must match length of references.")

    tel_flags = list(is_telephony) if is_telephony is not None else [False] * n
    cfg = norm_config or NormalizationConfig()

    norm_refs: list[str] = []
    norm_hyps: list[str] = []
    canon_langs: list[str] = []

    by_lang: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    clean_pairs: tuple[list[str], list[str]] = ([], [])
    tel_pairs: tuple[list[str], list[str]] = ([], [])

    for ref, hyp, lang, tel in zip(references, hypotheses, langs, tel_flags, strict=True):
        iso = canonicalize_lang(lang)
        n_ref = normalize_text(ref, lang=iso, config=cfg)
        n_hyp = normalize_text(hyp, lang=iso, config=cfg)
        norm_refs.append(n_ref)
        norm_hyps.append(n_hyp)
        canon_langs.append(iso)

        by_lang[iso][0].append(n_ref)
        by_lang[iso][1].append(n_hyp)
        if tel:
            tel_pairs[0].append(n_ref)
            tel_pairs[1].append(n_hyp)
        else:
            clean_pairs[0].append(n_ref)
            clean_pairs[1].append(n_hyp)

    overall = compute_wer_cer(norm_refs, norm_hyps)

    per_language: dict[str, dict[str, object]] = {}
    wers_for_macro: list[float] = []
    cers_for_macro: list[float] = []
    click_cers_for_macro: list[float] = []

    for iso in sorted(by_lang):
        l_refs, l_hyps = by_lang[iso]
        base = compute_wer_cer(l_refs, l_hyps)
        click = compute_click_metrics(l_refs, l_hyps, iso)
        merged: dict[str, object] = {**base, **click}
        per_language[iso] = merged
        if base["num_utterances"] > 0:
            wers_for_macro.append(base["wer"])
            cers_for_macro.append(base["cer"])
        if isinstance(click["click_cluster_cer"], float):
            click_cers_for_macro.append(click["click_cluster_cer"])

    macro = {
        "macro_wer": round(sum(wers_for_macro) / len(wers_for_macro), 6) if wers_for_macro else 0.0,
        "macro_cer": round(sum(cers_for_macro) / len(cers_for_macro), 6) if cers_for_macro else 0.0,
        "macro_click_cluster_cer": (
            round(sum(click_cers_for_macro) / len(click_cers_for_macro), 6)
            if click_cers_for_macro
            else None
        ),
        "num_languages": len(per_language),
    }

    report: dict[str, object] = {
        "overall": overall,
        "macro": macro,
        "per_language": per_language,
    }
    if clean_pairs[0]:
        report["clean_16k"] = compute_wer_cer(clean_pairs[0], clean_pairs[1])
    if tel_pairs[0]:
        report["telephony_8k"] = compute_wer_cer(tel_pairs[0], tel_pairs[1])

    return report


def format_eval_markdown(report: dict[str, object], *, title: str = "Evaluation Summary") -> str:
    """Format an `evaluate_predictions` report dict as a clean GitHub Markdown table."""
    lines = [
        f"## {title}",
        "",
        "| Language | Utterances | WER (%) | CER (%) | Click-Cluster CER (%) | Click-Place CER (%) | Click Recall (%) | Ref Clicks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    per_lang: dict[str, dict[str, object]] = report["per_language"]  # type: ignore[assignment]
    for iso in sorted(per_lang):
        row = per_lang[iso]
        name = TARGET_LANGUAGES.get(iso, {}).get("name", iso)
        wer_pct = f"{float(row['wer']) * 100:.2f}"
        cer_pct = f"{float(row['cer']) * 100:.2f}"
        c_cer = (
            f"{float(row['click_cluster_cer']) * 100:.2f}"
            if row.get("click_cluster_cer") is not None
            else "—"
        )
        p_cer = (
            f"{float(row['click_place_cer']) * 100:.2f}"
            if row.get("click_place_cer") is not None
            else "—"
        )
        c_rec = (
            f"{float(row['click_recall']) * 100:.2f}"
            if row.get("click_recall") is not None
            else "—"
        )
        ref_clicks = int(row.get("ref_clicks", 0))
        lines.append(
            f"| `{iso}` ({name}) | {row['num_utterances']} | {wer_pct} | {cer_pct} | "
            f"{c_cer} | {p_cer} | {c_rec} | {ref_clicks} |"
        )

    macro: dict[str, object] = report["macro"]  # type: ignore[assignment]
    overall: dict[str, object] = report["overall"]  # type: ignore[assignment]
    m_click = (
        f"{float(macro['macro_click_cluster_cer']) * 100:.2f}"
        if macro.get("macro_click_cluster_cer") is not None
        else "—"
    )
    lines.append(
        f"| **Macro Average ({macro['num_languages']} langs)** | {overall['num_utterances']} | "
        f"**{float(macro['macro_wer']) * 100:.2f}** | **{float(macro['macro_cer']) * 100:.2f}** | "
        f"**{m_click}** | — | — | — |"
    )

    if "telephony_8k" in report:
        tel: dict[str, object] = report["telephony_8k"]  # type: ignore[assignment]
        lines.extend(
            [
                "",
                f"- **8 kHz Telephony Subset (`n={tel['num_utterances']}`):** "
                f"WER `{float(tel['wer']) * 100:.2f}%` | CER `{float(tel['cer']) * 100:.2f}%`",
            ]
        )

    return "\n".join(lines) + "\n"
