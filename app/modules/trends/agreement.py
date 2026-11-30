"""Agreement between the system's trend direction and the doctor's judgement. Pure functions."""
from __future__ import annotations

from collections import Counter


def cohens_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Unweighted Cohen's kappa for (system, doctor) label pairs. None when undefined (no pairs, or both raters used one label)."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def confusion(pairs: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """{system_label: {doctor_label: count}}"""
    out: dict[str, dict[str, int]] = {}
    for a, b in pairs:
        out.setdefault(a, {}).setdefault(b, 0)
        out[a][b] += 1
    return out
