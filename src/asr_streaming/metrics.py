from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np


def _levenshtein(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)

    prev = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        curr = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            substitution = prev[j - 1] + (0 if ref_word == hyp_word else 1)
            insertion = curr[j - 1] + 1
            deletion = prev[j] + 1
            curr.append(min(substitution, insertion, deletion))
        prev = curr
    return prev[-1]


def word_error_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()
    return _levenshtein(ref_words, hyp_words), max(len(ref_words), 1)


def wer_from_counts(total_errors: int, total_words: int) -> float:
    return 100.0 * float(total_errors) / float(max(total_words, 1))


@dataclass
class UtteranceScore:
    utterance_id: str
    errors: int
    words: int


@dataclass
class BootstrapResult:
    delta_mean: float
    ci_low: float
    ci_high: float


def paired_bootstrap_wer_delta(
    baseline: Dict[str, UtteranceScore],
    proposed: Dict[str, UtteranceScore],
    num_samples: int,
    seed: int,
) -> BootstrapResult:
    shared_ids = sorted(set(baseline.keys()) & set(proposed.keys()))
    if not shared_ids:
        return BootstrapResult(delta_mean=0.0, ci_low=0.0, ci_high=0.0)

    base_errors = np.array([baseline[i].errors for i in shared_ids], dtype=np.float64)
    base_words = np.array([baseline[i].words for i in shared_ids], dtype=np.float64)
    prop_errors = np.array([proposed[i].errors for i in shared_ids], dtype=np.float64)
    prop_words = np.array([proposed[i].words for i in shared_ids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    indices = np.arange(len(shared_ids))
    deltas: List[float] = []

    for _ in range(num_samples):
        sampled = rng.choice(indices, size=len(indices), replace=True)
        base_wer = wer_from_counts(int(base_errors[sampled].sum()), int(base_words[sampled].sum()))
        prop_wer = wer_from_counts(int(prop_errors[sampled].sum()), int(prop_words[sampled].sum()))
        deltas.append(prop_wer - base_wer)

    delta_array = np.array(deltas, dtype=np.float64)
    return BootstrapResult(
        delta_mean=float(delta_array.mean()),
        ci_low=float(np.percentile(delta_array, 2.5)),
        ci_high=float(np.percentile(delta_array, 97.5)),
    )


def aggregate_wer(scores: Iterable[UtteranceScore]) -> float:
    total_errors = 0
    total_words = 0
    for score in scores:
        total_errors += score.errors
        total_words += score.words
    return wer_from_counts(total_errors, total_words)
