# /// script
# requires-python = ">=3.11"
# dependencies = ["z3-solver==5.5.0"]
# ///
"""Check model invariants with 'uv run --no-project verification/prove.py'.

These are exact arithmetic and transition-system obligations. They do not
model Python floating point, parsing, I/O or the correctness of a judge.
"""

from z3 import And, Bools, If, Implies, Ints, Not, Or, Reals, Solver, sat, unsat


def prove(name, assumptions, claim):
    solver = Solver()
    solver.set(timeout=10000)
    solver.add(*assumptions)
    if solver.check() != sat:
        raise RuntimeError(f"{name}: inconsistent or undecided premises")
    solver.add(Not(claim))
    result = solver.check()
    if result != unsat:
        raise AssertionError((name, solver.model() if result == sat else solver.reason_unknown()))
    print("UNSAT", name)


def clamp(x):
    return If(x < 0, 0, If(x > 1, 1, x))


def rates():
    # Wilson after multiplying center and margin by n + z^2 > 0.
    p, q, n, z, margin = Reals("p q n z margin")
    interval = [p >= 0, p <= 1, n > 0, z >= 0]
    d = n + z * z
    offset = n * p + z * z / 2 - d * p
    m2 = z * z * (n * p * (1 - p) + z * z / 4)
    prove("STAT-1 Wilson center offset fits inside radius", interval, offset**2 <= m2)
    prove(
        "STAT-2 clamped interval contains estimate",
        [*interval, margin >= 0],
        And(
            clamp(p - margin) >= 0,
            clamp(p - margin) <= p,
            p <= clamp(p + margin),
            clamp(p + margin) <= 1,
        ),
    )
    tpr, tnr, inv = Reals("tpr tnr inv")
    slope = tpr + tnr - 1
    calibrated = [
        p >= 0,
        p <= 1,
        tpr >= 0,
        tnr >= 0,
        tpr <= 1,
        tnr <= 1,
        20 * slope > 1,
        inv * slope == 1,
    ]
    # False positives refer to failures: Pr(judge passes | human fails) = 1 - TPR.
    observed = p * tnr + (1 - p) * (1 - tpr)
    prove(
        "STAT-3 calibration recovers true prevalence in the binary model",
        calibrated,
        (observed + tpr - 1) * inv == p,
    )
    prove(
        "STAT-3 clamped correction is monotone",
        [*calibrated, p <= q, q <= 1],
        clamp((p + tpr - 1) * inv) <= clamp((q + tpr - 1) * inv),
    )
    prove(
        "STAT-6 smoothed variance stays positive",
        interval,
        And(2 * p * n + 1 > 0, 2 * p * n + 1 < 2 * (n + 1)),
    )


def decisions():
    human, judge, abstain, skip = Bools("human_pass judge_pass abstain skip")
    scored = And(Not(abstain), Not(skip))
    buckets = [And(scored, human == h, judge == j) for h in (True, False) for j in (True, False)]
    prove(
        "STAT-5 each scored label enters exactly one cell",
        [],
        sum(If(x, 1, 0) for x in buckets) == If(scored, 1, 0),
    )
    old, new = Ints("old new")
    # 0 unassigned, 1 held out, 2 tune. setdefault never replaces a prior pin.
    example, tune, held = Bools("example tune held")
    transition = If(Or(example, tune), 2, If(And(old == 0, held), 1, old))
    prove(
        "LBL-3 Tune is absorbing and examples cannot enter Held-Out",
        [old >= 0, old <= 2, new == transition],
        Implies(Or(old == 2, example, tune), new == 2),
    )
    k, passes = Ints("k passes")
    (baseline,) = Bools("baseline")
    classes = [And(passes > 0, passes < k)]
    classes += [And(baseline == b, passes == count) for b in (True, False) for count in (0, k)]
    prove(
        "RE-5 replay categories partition all vote counts",
        [k >= 1, passes >= 0, passes <= k],
        sum(If(c, 1, 0) for c in classes) == 1,
    )
    # Induction over the non-empty sequence of *joint* per-trial outcomes.
    every, some, vote = Bools("every some vote")
    prove(
        "PAIR-1 reliability implies at least one success (base)",
        [every == vote, some == vote],
        Implies(every, some),
    )
    prove(
        "PAIR-1 reliability implies at least one success (inductive step)",
        [Implies(every, some)],
        Implies(And(every, vote), Or(some, vote)),
    )
    broke, unknown, unverified, flaky, unchanged = Bools("broke unknown unverified flaky unchanged")
    status = If(broke, 3, If(Or(unknown, unverified, flaky), 2, If(unchanged, 1, 0)))
    prove(
        "PAIR-2 a passing comparison has no adverse or unknown evidence",
        [],
        (status == 0) == Not(Or(broke, unknown, unverified, flaky, unchanged)),
    )


if __name__ == "__main__":
    rates()
    decisions()
