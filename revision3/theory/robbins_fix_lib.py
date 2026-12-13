"""Corrected empirical Robbins capture for a top-k count-ranking rule.
The rule selects every count above the threshold y*, a fraction of units at y*, and nothing below.
Its expected capture is E[F s(Y-1)] / E[F] (generalized Robbins identity), where s(y) is the rule's selection
share at count y, defined for every y, including counts that no unit has.
The earlier code evaluated s only at observed counts and so dropped units whose count minus one was unobserved."""
import numpy as np

def rule_shares(Y, k):
    """Threshold y*, and the fraction selected at y*, of the rule 'top-k by Y, ties split'."""
    ys, Ny = np.unique(Y, return_counts=True); left = k * len(Y)
    for y, c in zip(ys[::-1], Ny[::-1]):
        if c >= left: return y, left / c
        left -= c
    return ys[0], 1.0

def s_of(y, ystar, frac):
    return np.where(y > ystar, 1.0, np.where(y == ystar, frac, 0.0))

def robbins_capture(Y, F, k):
    """Mixing-distribution-free estimate of expected capture of the next-period target by the rule ranking Y.
    F is the history count of the target (for the own rule F = Y)."""
    ystar, frac = rule_shares(Y, k)
    return float((F * s_of(Y - 1, ystar, frac)).sum() / F.sum())
