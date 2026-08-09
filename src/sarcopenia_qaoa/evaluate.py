"""
Evaluation and solver comparison (proposal sections 5.6, 9).

Panels are scored on:
* QUBO objective value (lower is better).
* Discriminative power: cross-validated AUC of a logistic model using only the
  selected genes.
* Ground-truth recovery (synthetic only): how many truly informative genes were
  recovered, and how many redundant duplicates were (undesirably) included.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from .data import ExpressionDataset
from .qubo import QUBO


@dataclass
class PanelScore:
    solver: str
    n_selected: int
    qubo_energy: float
    cv_auc: float
    informative_recovered: Optional[int] = None
    redundant_included: Optional[int] = None
    genes: Optional[list] = None

    def as_dict(self):
        return asdict(self)


def _cv_auc(X: np.ndarray, y: np.ndarray, mask: np.ndarray, seed: int = 0) -> float:
    """Stratified 5-fold CV AUC using only the selected genes."""
    idx = np.where(mask == 1)[0]
    if len(idx) == 0:
        return 0.5
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score
    except Exception:  # pragma: no cover
        return float("nan")

    Xs = X[:, idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(Xs, y):
        clf = LogisticRegression(max_iter=500)
        clf.fit(Xs[tr], y[tr])
        prob = clf.predict_proba(Xs[te])[:, 1]
        try:
            aucs.append(roc_auc_score(y[te], prob))
        except ValueError:
            aucs.append(0.5)
    return float(np.mean(aucs))


def evaluate_panel(
    ds: ExpressionDataset,
    qubo: QUBO,
    x: np.ndarray,
    solver: str,
    seed: int = 0,
) -> PanelScore:
    """Score one selected panel (0/1 array x over ds's genes)."""
    x = np.asarray(x, dtype=int)
    genes = [ds.gene_names[i] for i in np.where(x == 1)[0]]

    info_rec = None
    red_inc = None
    if len(ds.informative) or len(ds.redundant):
        sel = set(np.where(x == 1)[0].tolist())
        info_rec = int(len(sel & set(ds.informative.tolist())))
        red_inc = int(len(sel & set(ds.redundant.tolist())))

    return PanelScore(
        solver=solver,
        n_selected=int(x.sum()),
        qubo_energy=float(qubo.energy(x)),
        cv_auc=_cv_auc(ds.X, ds.y, x, seed=seed),
        informative_recovered=info_rec,
        redundant_included=red_inc,
        genes=genes,
    )


def compare_solvers(scores) -> str:
    """Render a comparison table (list of PanelScore) as plain text."""
    header = f"{'solver':<16}{'#sel':>5}{'QUBO E':>12}{'CV AUC':>9}{'info':>6}{'redun':>7}"
    lines = [header, "-" * len(header)]
    for s in scores:
        ir = "-" if s.informative_recovered is None else str(s.informative_recovered)
        ru = "-" if s.redundant_included is None else str(s.redundant_included)
        lines.append(
            f"{s.solver:<16}{s.n_selected:>5}{s.qubo_energy:>12.4f}"
            f"{s.cv_auc:>9.3f}{ir:>6}{ru:>7}"
        )
    return "\n".join(lines)
