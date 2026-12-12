"""Survival evaluation metrics.

Included:
    * Concordance index (Harrell's C-index)
    * Time-dependent AUC (inverse-probability-of-censoring weighted)
    * Integrated Brier score

All metrics accept numpy arrays and work with discrete-time predictions.
The interface is designed so later extensions (RMST, log-rank, calibration)
slot in naturally.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Concordance index
# ---------------------------------------------------------------------------

def concordance_index(
    event: np.ndarray,
    duration: np.ndarray,
    risk_score: np.ndarray,
) -> float:
    """Harrell's concordance index.

    Parameters
    ----------
    event : (N,) binary event indicator.
    duration : (N,) observed time.
    risk_score : (N,) predicted risk (higher = worse prognosis).

    Returns
    -------
    C-index ∈ [0, 1].
    """
    n = len(event)
    concordant = 0
    discordant = 0
    tied_risk = 0

    for i in range(n):
        if event[i] == 0:
            continue
        for j in range(n):
            if i == j:
                continue
            if duration[j] > duration[i]:
                if risk_score[i] > risk_score[j]:
                    concordant += 1
                elif risk_score[i] < risk_score[j]:
                    discordant += 1
                else:
                    tied_risk += 0.5

    total = concordant + discordant + tied_risk
    if total == 0:
        return 0.5
    return concordant / total


def concordance_index_fast(
    event: np.ndarray,
    duration: np.ndarray,
    risk_score: np.ndarray,
) -> float:
    """Vectorised concordance index (faster for moderate N).

    Uses the same definition as Harrell's C but avoids explicit loops.
    """
    try:
        from lifelines.utils import concordance_index as _lifelines_ci
        return _lifelines_ci(duration, -risk_score, event)
    except ImportError:
        pass

    try:
        from sksurv.metrics import concordance_index_censored
        c_idx, *_ = concordance_index_censored(event.astype(bool), duration, risk_score)
        return c_idx
    except ImportError:
        pass

    # Fallback to pure-python
    return concordance_index(event, duration, risk_score)


# ---------------------------------------------------------------------------
# Time-dependent AUC
# ---------------------------------------------------------------------------

def time_dependent_auc(
    event: np.ndarray,
    duration: np.ndarray,
    survival_probs: np.ndarray,
    bin_edges: np.ndarray,
    eval_times: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """IPCW time-dependent AUC at specified evaluation times.

    Parameters
    ----------
    event, duration : (N,) arrays.
    survival_probs : (N, n_bins) predicted survival probabilities.
    bin_edges : (n_bins+1,) time bin edges.
    eval_times : times at which to evaluate; defaults to bin midpoints.

    Returns
    -------
    (eval_times, auc_values) — arrays of the same length.
    """
    try:
        from sksurv.metrics import cumulative_dynamic_auc
        from sksurv.util import Surv

        structured = Surv.from_arrays(event.astype(bool), duration)
        if eval_times is None:
            midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            # Restrict to range with both events and censored
            min_t = duration[event == 1].min() if event.sum() > 0 else duration.min()
            max_t = duration.max()
            eval_times = midpoints[(midpoints > min_t) & (midpoints < max_t * 0.95)]

        if len(eval_times) == 0:
            return np.array([]), np.array([])

        # Risk score at each eval time: 1 - S(t)
        risks = np.zeros((len(event), len(eval_times)))
        for j, t in enumerate(eval_times):
            bin_idx = np.searchsorted(bin_edges[1:], t)
            bin_idx = min(bin_idx, survival_probs.shape[1] - 1)
            risks[:, j] = 1.0 - survival_probs[:, bin_idx]

        aucs = []
        valid_times = []
        for j, t in enumerate(eval_times):
            try:
                auc_val, _ = cumulative_dynamic_auc(
                    structured, structured, risks[:, j], [t]
                )
                aucs.append(auc_val[0])
                valid_times.append(t)
            except Exception:
                continue

        return np.array(valid_times), np.array(aucs)

    except ImportError:
        logger.warning(
            "scikit-survival not installed. Time-dependent AUC unavailable. "
            "Install with: pip install scikit-survival"
        )
        return np.array([]), np.array([])


# ---------------------------------------------------------------------------
# Integrated Brier Score
# ---------------------------------------------------------------------------

def integrated_brier_score(
    event: np.ndarray,
    duration: np.ndarray,
    survival_probs: np.ndarray,
    bin_edges: np.ndarray,
) -> float:
    """Integrated Brier score (IBS) for discrete-time survival models.

    Parameters
    ----------
    event, duration : (N,) arrays.
    survival_probs : (N, n_bins) predicted survival probabilities.
    bin_edges : (n_bins+1,) time bin edges.

    Returns
    -------
    IBS (lower is better).
    """
    try:
        from sksurv.metrics import integrated_brier_score as _sksurv_ibs
        from sksurv.util import Surv

        structured = Surv.from_arrays(event.astype(bool), duration)
        midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        min_t = duration[event == 1].min() if event.sum() > 0 else duration.min()
        max_t = duration.max()
        valid = (midpoints > min_t) & (midpoints < max_t * 0.95)
        times = midpoints[valid]

        if len(times) < 2:
            return float("nan")

        # Build survival matrix at valid times
        surv_at_times = np.zeros((len(event), len(times)))
        for j, t in enumerate(times):
            bin_idx = np.searchsorted(bin_edges[1:], t)
            bin_idx = min(bin_idx, survival_probs.shape[1] - 1)
            surv_at_times[:, j] = survival_probs[:, bin_idx]

        ibs = _sksurv_ibs(structured, structured, surv_at_times, times)
        return float(ibs)

    except ImportError:
        logger.warning(
            "scikit-survival not installed. IBS unavailable. "
            "Install with: pip install scikit-survival"
        )
        return float("nan")


# ---------------------------------------------------------------------------
# Combined evaluation
# ---------------------------------------------------------------------------

def evaluate_survival(
    event: np.ndarray,
    duration: np.ndarray,
    hazards: np.ndarray,
    survival_probs: np.ndarray,
    bin_edges: np.ndarray,
) -> Dict[str, float]:
    """Run all available survival metrics.

    Parameters
    ----------
    event, duration : (N,) arrays.
    hazards : (N, n_bins) predicted hazards.
    survival_probs : (N, n_bins) predicted survival curves.
    bin_edges : time bin edges.

    Returns
    -------
    Dict of metric_name → value.
    """
    # Risk score for C-index: expected hazard = 1 - S(t_max)
    risk_score = 1.0 - survival_probs[:, -1]

    results: Dict[str, float] = {}
    results["c_index"] = concordance_index_fast(event, duration, risk_score)

    times, aucs = time_dependent_auc(event, duration, survival_probs, bin_edges)
    if len(aucs) > 0:
        results["mean_td_auc"] = float(aucs.mean())
    else:
        results["mean_td_auc"] = float("nan")

    results["ibs"] = integrated_brier_score(event, duration, survival_probs, bin_edges)

    return results
