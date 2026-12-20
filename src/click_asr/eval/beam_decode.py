"""CTC Prefix Beam Search with optional compact N-gram LM (zero C++ build required).

Supports two scoring backends:
1. Compact JSON/gzipped word N-gram LM built by ``scripts/build_sa_ngram_lm.py``
   (Stupid Backoff log-probabilities — pure Python, fast, cross-platform).
2. Optional ``kenlm`` ``.binary`` / ``.arpa`` model if ``kenlm`` is installed.

Designed specifically for large multilingual character/subword CTC vocabularies
(e.g., OmniASR's 10,288 tokens): per frame, only the top ``token_top_k`` tokens
plus ``blank_id`` and ``space_id`` are expanded, keeping CPU decode latency low.
"""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Protocol

import numpy as np

NEG_INF = -1e18
_SPECIAL_TOKENS = frozenset({"<pad>", "<s>", "</s>", "<unk>", "<blk>"})


def _log_add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a <= NEG_INF / 2:
        return b
    if b <= NEG_INF / 2:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute row-wise log-softmax in float32."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


class WordLMScorer(Protocol):
    """Protocol for incremental word-level language model scoring."""

    @property
    def order(self) -> int: ...

    def score_word(self, context: tuple[str, ...], word: str) -> float:
        """Return log10-like (or natural-log) score for ``word`` given previous ``context``."""
        ...

    def score_end(self, context: tuple[str, ...]) -> float:
        """Optional end-of-utterance bonus/penalty (0.0 for default backoff)."""
        ...


class CompactBackoffNGramLM:
    """Pure-Python Stupid-Backoff word N-gram LM loaded from ``.json.gz`` or ``.json``.

    Stores natural-log probabilities (``log P``) for unigrams, bigrams, and trigrams.
    For an unseen n-gram, backs off with penalty ``log(backoff_alpha)`` (default ``0.4``).
    """

    def __init__(
        self,
        *,
        order: int,
        unigrams: dict[str, float],
        ngrams: dict[str, float],
        unk_logp: float = -12.0,
        backoff_alpha: float = 0.4,
    ) -> None:
        self._order = order
        self.unigrams = unigrams
        self.ngrams = ngrams
        self.unk_logp = unk_logp
        self.log_backoff = math.log(backoff_alpha)

    @property
    def order(self) -> int:
        return self._order

    def score_word(self, context: tuple[str, ...], word: str) -> float:
        if not word:
            return 0.0
        ctx = context[-(self._order - 1) :] if self._order > 1 else ()
        penalty = 0.0
        for start in range(len(ctx)):
            key = " ".join((*ctx[start:], word))
            val = self.ngrams.get(key)
            if val is not None:
                return val + penalty
            penalty += self.log_backoff
        uni = self.unigrams.get(word)
        if uni is not None:
            return uni + penalty
        return self.unk_logp + penalty

    def score_end(self, context: tuple[str, ...]) -> float:
        del context
        return 0.0

    @classmethod
    def from_file(cls, path: str | Path) -> CompactBackoffNGramLM:
        p = Path(path)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(
            order=int(data["order"]),
            unigrams={k: float(v) for k, v in data["unigrams"].items()},
            ngrams={k: float(v) for k, v in data.get("ngrams", {}).items()},
            unk_logp=float(data.get("unk_logp", -12.0)),
            backoff_alpha=float(data.get("backoff_alpha", 0.4)),
        )


class KenLMWrapper:
    """Optional wrapper around ``kenlm.Model`` when installed."""

    def __init__(self, path: str | Path) -> None:
        import kenlm  # type: ignore[import-not-found]

        self._model = kenlm.Model(str(path))
        self._ln10 = math.log(10.0)

    @property
    def order(self) -> int:
        return int(self._model.order)

    def score_word(self, context: tuple[str, ...], word: str) -> float:
        # Score only the incremental final word using full_scores
        sent = " ".join((*context, word))
        last_log10 = 0.0
        for log10_p, _, _ in self._model.full_scores(sent, bos=True, eos=False):
            last_log10 = log10_p
        return last_log10 * self._ln10

    def score_end(self, context: tuple[str, ...]) -> float:
        del context
        return 0.0


def load_ngram_lm(path: str | Path | None) -> WordLMScorer | None:
    """Load either a compact ``.json(.gz)`` n-gram LM or a KenLM ``.binary``/``.arpa`` file."""
    if path is None:
        return None
    p = Path(path)
    if p.name.endswith((".json.gz", ".json")):
        return CompactBackoffNGramLM.from_file(p)
    if p.suffix in {".binary", ".bin", ".klm", ".arpa"}:
        return KenLMWrapper(p)
    raise ValueError(f"Unsupported LM file extension: {p}")


def _extract_word_context(prefix_text: str, max_words: int) -> tuple[tuple[str, ...], str]:
    """Split prefix into (completed words context up to max_words, partial current word)."""
    if not prefix_text:
        return ("<s>",) if max_words > 0 else (), ""
    ends_space = prefix_text.endswith(" ")
    parts = prefix_text.split()
    if ends_space:
        ctx = ("<s>", *parts)
        return ctx[-max_words:] if max_words > 0 else (), ""
    if len(parts) == 1:
        return ("<s>",) if max_words > 0 else (), parts[0]
    ctx = ("<s>", *parts[:-1])
    return (ctx[-max_words:] if max_words > 0 else ()), parts[-1]


def ctc_prefix_beam_decode(
    logits: np.ndarray,
    id_to_token: dict[int, str],
    *,
    blank_id: int = 0,
    space_token: str = " ",
    beam_width: int = 16,
    token_top_k: int = 10,
    lm: WordLMScorer | None = None,
    lm_alpha: float = 0.15,
    lm_beta: float = 2.4,
) -> str:
    """Run pruned CTC prefix beam search with optional word-level N-gram LM fusion.

    Args:
        logits: Raw frame logits of shape ``(T, V)``.
        id_to_token: Mapping from vocabulary token ID to string piece.
        blank_id: CTC blank token ID (``0`` for OmniASR-CTC).
        space_token: Token string representing word boundaries (``" "`` for OmniASR).
        beam_width: Maximum active prefixes retained per frame.
        token_top_k: Top non-blank tokens evaluated per frame (keeps 10k-vocab fast).
        lm: Optional ``WordLMScorer`` (compact backoff LM or KenLM).
        lm_alpha: Language model weight applied at completed word boundaries.
        lm_beta: Per-word insertion bonus to counter LM length bias.

    Returns:
        Decoded normalized text string.
    """
    if logits.ndim != 2 or logits.shape[0] == 0:
        return ""

    log_probs = _log_softmax(logits.astype(np.float32, copy=False))
    num_frames, vocab_size = log_probs.shape

    # Identify space token IDs once
    space_ids: set[int] = set()
    for tid, tok in id_to_token.items():
        if tok == space_token or tok == "▁":
            space_ids.add(tid)

    max_ctx = max(1, (lm.order - 1)) if lm is not None else 0

    # Prefix tuple: (collapsed_text, last_emitted_id) -> (prob_blank, prob_non_blank)
    # Wait: canonical CTC prefix beam search keys by collapsed token sequence (text),
    # tracking last_id only for collapse rule. We key by (text, last_id) for exactness
    # when multiple tokens map to the same char, while keeping beams compact.
    # Actually keying by `text` alone is cleaner for character/subword fusion:
    beams: dict[tuple[str, int], tuple[float, float]] = {("", -1): (0.0, NEG_INF)}

    k = min(max(1, token_top_k), vocab_size)

    for t in range(num_frames):
        frame_lp = log_probs[t]
        blank_lp = float(frame_lp[blank_id])

        # Fast top-k selection on 10k vocab via argpartition
        if k < vocab_size:
            top_idx = np.argpartition(frame_lp, -k)[-k:]
        else:
            top_idx = np.arange(vocab_size)

        cand_ids = set(int(i) for i in top_idx)
        cand_ids.update(sid for sid in space_ids if sid < vocab_size and frame_lp[sid] > -12.0)
        cand_ids.discard(blank_id)

        # Skip nearly-deterministic blank frames quickly (huge speedup on long CTC audio)
        best_non_blank = max((float(frame_lp[i]) for i in cand_ids), default=NEG_INF)
        if blank_lp > -0.05 and best_non_blank < -3.0:
            next_beams: dict[tuple[str, int], tuple[float, float]] = {}
            for key, (pb, pnb) in beams.items():
                next_beams[key] = (_log_add(pb, pnb) + blank_lp, NEG_INF)
            beams = next_beams
            continue

        # Also prune candidate tokens whose frame probability is negligible
        cand_list = [tid for tid in cand_ids if float(frame_lp[tid]) > -8.0]
        if not cand_list:
            next_beams = {}
            for key, (pb, pnb) in beams.items():
                next_beams[key] = (_log_add(pb, pnb) + blank_lp, NEG_INF)
            beams = next_beams
            continue

        next_beams_dd: dict[tuple[str, int], list[float]] = defaultdict(
            lambda: [NEG_INF, NEG_INF]
        )

        for (prefix, last_id), (pb, pnb) in beams.items():
            p_tot = _log_add(pb, pnb)

            # 1. Extend with blank (stays on same prefix)
            nb_key = (prefix, last_id)
            next_beams_dd[nb_key][0] = _log_add(next_beams_dd[nb_key][0], p_tot + blank_lp)

            # 2. Extend with candidate tokens
            for tid in cand_list:
                tok = id_to_token.get(tid, "")
                if not tok or tok in _SPECIAL_TOKENS:
                    continue
                lp = float(frame_lp[tid])
                is_space = tid in space_ids or tok == "▁"
                piece = " " if is_space else tok

                if tid == last_id:
                    # Repeated token without blank stays on same prefix
                    same_entry = next_beams_dd[(prefix, last_id)]
                    same_entry[1] = _log_add(same_entry[1], pnb + lp)
                    # Repeated token after blank appends a new copy
                    if pb > NEG_INF / 2:
                        if is_space and (not prefix or prefix.endswith(" ")):
                            continue
                        ext_text = prefix + piece
                        score = pb + lp
                        if is_space and lm is not None and prefix and not prefix.endswith(" "):
                            ctx, completed = _extract_word_context(prefix, max_ctx)
                            if completed:
                                score += lm_alpha * lm.score_word(ctx, completed) + lm_beta
                        ext_entry = next_beams_dd[(ext_text, tid)]
                        ext_entry[1] = _log_add(ext_entry[1], score)
                else:
                    if is_space and (not prefix or prefix.endswith(" ")):
                        continue
                    ext_text = prefix + piece
                    score = p_tot + lp
                    if is_space and lm is not None and prefix and not prefix.endswith(" "):
                        ctx, completed = _extract_word_context(prefix, max_ctx)
                        if completed:
                            score += lm_alpha * lm.score_word(ctx, completed) + lm_beta
                    ext_entry = next_beams_dd[(ext_text, tid)]
                    ext_entry[1] = _log_add(ext_entry[1], score)

        # Prune to top beam_width hypotheses
        ranked = sorted(
            next_beams_dd.items(),
            key=lambda kv: _log_add(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beams = {k_: (v[0], v[1]) for k_, v in ranked}

    # Final LM scoring for the last unterminated word
    best_text = ""
    best_score = NEG_INF
    for (prefix, _), (pb, pnb) in beams.items():
        score = _log_add(pb, pnb)
        if lm is not None and prefix and not prefix.endswith(" "):
            ctx, last_word = _extract_word_context(prefix, max_ctx)
            if last_word:
                score += lm_alpha * lm.score_word(ctx, last_word) + lm_beta
                score += lm_alpha * lm.score_end((*ctx, last_word)[-max_ctx:])
        if score > best_score:
            best_score = score
            best_text = prefix

    return " ".join(best_text.replace("▁", " ").split())
