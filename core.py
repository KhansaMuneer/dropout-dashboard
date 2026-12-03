"""Pure logic of the dashboard (no Streamlit): rules, feasibility, input checks and plain-language explanations.

It is kept apart from app.py so that it can be tested automatically (see test_dashboard.py).
"""
import numpy as np
import pandas as pd

THR = 0.30
S2 = "Curricular units 2nd sem"
A, E, V, W, G = (f"{S2} ({s})" for s in ("approved", "enrolled", "evaluations", "without evaluations", "grade"))
FEES, DEBT = "Tuition fees up to date", "Debtor"
ACTIONABLE = [A, V, W, G, FEES, DEBT]
OUTCOME_MAP = {"dropout": 1, "graduate": 0, "enrolled": 0, "1": 1, "0": 0, "yes": 1, "no": 0}


# ------------------------------------------------------------------ data rules R1 to R4
def rules_ok(f):
    """True for every row of `f` that satisfies R1 to R4."""
    return (f[A] <= f[E]) & (f[A] <= f[V]) & ((f[A] > 0) == (f[G] > 0)) & ((f[A] == 0) | (f[G] >= 10))


def rule_flags(r):
    """The four rules for one student, as {name: satisfied}."""
    return {"R1 approved ≤ enrolled": r[A] <= r[E], "R2 approved ≤ evaluations": r[A] <= r[V],
            "R3 grade > 0 only if approved > 0": (r[A] > 0) == (r[G] > 0),
            "R4 grade ≥ 10 when approved > 0": (r[A] == 0) or (r[G] >= 10)}


def feasible_vs(cand, q, feat):
    """Permitted directions + immutable features + data rules, for the rows of `cand` against the original student `q`."""
    imm = [c for c in feat if c not in ACTIONABLE]
    ok = pd.Series(True, index=cand.index)
    for c in imm:
        ok &= cand[c].values == q[c]
    ok &= (cand[A] >= q[A]) & (cand[V] >= q[V]) & (cand[G] >= q[G]) & (cand[W] <= q[W]) & (cand[FEES] >= q[FEES]) & (cand[DEBT] <= q[DEBT])
    return ok & rules_ok(cand)


# ------------------------------------------------------------------ checks on an uploaded file
def check_inputs(data, ref, numeric_cols, categorical_cols, binary_cols):
    """Compare uploaded values with the dataset. Returns {column: (reason, [row positions])}."""
    prob = {}
    for c in numeric_cols:
        lo, hi = float(ref[c].min()), float(ref[c].max())
        bad = data.index[(data[c] < lo) | (data[c] > hi)]
        if len(bad):
            prob[c] = (f"outside the dataset range {lo:g} to {hi:g}", list(bad))
    for c in list(categorical_cols) + list(binary_cols):
        known = set(pd.to_numeric(ref[c]).unique())
        bad = data.index[~data[c].isin(known)]
        if len(bad):
            why = "not a code present in the dataset" if c in categorical_cols else "not one of the dataset values " + ", ".join(f"{v:g}" for v in sorted(known))
            prob[c] = (why, list(bad))
    return prob


def parse_outcome(series):
    """Map an outcome column (Dropout, Graduate, Enrolled, 0/1, yes/no) to 1 = dropout, 0 = not dropout, NaN = unknown."""
    return series.astype(str).str.strip().str.lower().map(OUTCOME_MAP)


# ------------------------------------------------------------------ plain-language explanation of a counterfactual
def _plural(n, word):
    return f"{n:g} {word}{'' if abs(n - 1) < 1e-9 else 's'}"


def _join(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def describe_option(q, r, p_before, p_after, thr=THR):
    """One sentence that says what the student would have to do in option `r`, and what the model then predicts."""
    parts = []
    d = float(r[A]) - float(q[A])
    if d != 0:
        parts.append(f"pass {_plural(d, 'more unit')} in the 2nd semester" if d > 0 else f"pass {_plural(-d, 'unit')} fewer in the 2nd semester")
    d = float(r[V]) - float(q[V])
    if d != 0:
        parts.append(f"take {_plural(d, 'more evaluation')} in the 2nd semester" if d > 0 else f"take {_plural(-d, 'evaluation')} fewer in the 2nd semester")
    d = float(r[W]) - float(q[W])
    if d != 0:
        parts.append(f"reduce the units without evaluation by {d * -1:g}" if d < 0 else f"increase the units without evaluation by {d:g}")
    if float(r[G]) != float(q[G]):
        parts.append(f"{'raise' if float(r[G]) > float(q[G]) else 'lower'} the 2nd semester average grade from {float(q[G]):.1f} to {float(r[G]):.1f}")
    if float(r[FEES]) != float(q[FEES]):
        parts.append("bring the tuition fees up to date" if float(r[FEES]) > float(q[FEES]) else "stop keeping the tuition fees up to date")
    if float(r[DEBT]) != float(q[DEBT]):
        parts.append("clear the outstanding debt" if float(r[DEBT]) < float(q[DEBT]) else "become a debtor")
    named = {A, V, W, G, FEES, DEBT}
    for c in q.index:
        if c not in named and float(r[c]) != float(q[c]):
            parts.append(f"change '{c}' from {float(q[c]):g} to {float(r[c]):g} (a feature a student cannot act on)")
    if not parts:
        return "No change is needed in this option."
    tail = (f"the predicted dropout risk falls from {p_before:.0%} to {p_after:.0%}, below the {thr:.0%} flag threshold."
            if p_after < thr else f"the predicted dropout risk moves from {p_before:.0%} to {p_after:.0%}, which is still above the {thr:.0%} flag threshold.")
    return f"If this student were to {_join(parts)}, {tail}"
