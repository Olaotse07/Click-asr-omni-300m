"""Unit tests for pruned CTC prefix beam search + compact backoff N-gram LM."""

import math

import numpy as np

from click_asr.eval.beam_decode import CompactBackoffNGramLM, ctc_prefix_beam_decode


def _make_logits(seq_probs: list[dict[int, float]], vocab_size: int = 8) -> np.ndarray:
    """Build (T, V) log-prob-like logits from per-frame probability dicts."""
    logits = np.full((len(seq_probs), vocab_size), -10.0, dtype=np.float32)
    for t, mapping in enumerate(seq_probs):
        for tid, p in mapping.items():
            logits[t, tid] = math.log(max(p, 1e-6))
    return logits


def test_beam_search_matches_greedy_without_lm():
    id_to_token = {0: "<s>", 1: "<pad>", 2: "a", 3: "b", 4: " "}
    logits = _make_logits(
        [
            {2: 0.9, 3: 0.1},
            {2: 0.9, 0: 0.1},  # repeated 'a' collapses
            {0: 0.95},
            {4: 0.9},
            {3: 0.9},
            {0: 0.9},
            {2: 0.9},
        ],
        vocab_size=5,
    )
    assert ctc_prefix_beam_decode(logits, id_to_token, blank_id=0, beam_width=4) == "a ba"


def test_beam_search_uses_lm_to_fix_ambiguous_character():
    # Acoustic model slightly prefers "kat" (0.52) over "cat" (0.48),
    # while the word LM strongly prefers "cat".
    id_to_token = {0: "<s>", 1: "<pad>", 2: "k", 3: "c", 4: " ", 5: "a", 6: "t"}
    logits = _make_logits(
        [
            {2: 0.52, 3: 0.48},
            {5: 0.99},
            {6: 0.99},
        ],
        vocab_size=7,
    )
    lm = CompactBackoffNGramLM(
        order=2,
        unigrams={"cat": -1.0, "kat": -8.0},
        ngrams={"<s> cat": -0.5, "<s> kat": -7.5},
        unk_logp=-12.0,
    )
    assert (
        ctc_prefix_beam_decode(
            logits, id_to_token, blank_id=0, beam_width=8, lm=None
        )
        == "kat"
    )
    assert (
        ctc_prefix_beam_decode(
            logits,
            id_to_token,
            blank_id=0,
            beam_width=8,
            lm=lm,
            lm_alpha=0.5,
            lm_beta=0.0,
        )
        == "cat"
    )
