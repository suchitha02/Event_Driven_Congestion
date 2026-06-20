"""
optimizer.py
Constrained optimization for multi-event manpower & barricade allocation.

Problem this solves
--------------------
recommendations.py answers "how many officers/barricades does THIS ONE
event need?" in isolation. In reality a control room is juggling several
simultaneous events (a procession, an accident, and a water-logging report
at the same time) against a FIXED city-wide pool of officers and
barricades. Simply adding up each event's independent recommendation can
ask for more resources than exist, with no guidance on what to cut.

This module is the layer that decides who gets what when resources are
scarce: a small Integer Linear Program (ILP), solved with PuLP/CBC, that
maximizes total severity-weighted coverage subject to a hard budget
constraint.

Formulation
-----------
For each event i, the recommender already produces:
  - base_i  = minimum officers (baseline rule-based requirement)
  - ideal_i = recommended officers including peak/priority bonuses (ideal_i >= base_i)

We split the allocation into two integer decision variables:
  - base_alloc_i  in [0, base_i]              -- meeting the bare minimum
  - extra_alloc_i in [0, ideal_i - base_i]     -- topping up beyond minimum

Objective (maximize):
    sum_i severity_weight_i * ( W_BASE * base_alloc_i / base_i
                               + W_EXTRA * extra_alloc_i / max(1, ideal_i - base_i) )

W_BASE >> W_EXTRA (default 10 : 1) encodes the policy "give every active
event its minimum viable coverage before topping up any single event past
that point" -- weighted by severity, so Critical events are prioritized
for both the baseline pass and the top-up pass.

Constraint:
    sum_i (base_alloc_i + extra_alloc_i) <= total_budget

The same formulation is reused independently for manpower and for
barricades, each against its own budget.

If PuLP/CBC isn't available at runtime (e.g. a minimal container image
without the solver binary), a deterministic greedy fallback gives a very
close approximation: allocate baseline needs in severity order, then
allocate remaining budget as top-ups in severity order.
"""

from dataclasses import dataclass, field
from typing import List, Dict

SEVERITY_WEIGHT = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}

try:
    import pulp
    _PULP_AVAILABLE = True
except ImportError:
    _PULP_AVAILABLE = False


@dataclass
class EventResourceRequest:
    event_id: str
    severity: str               # Critical / High / Medium / Low
    base_manpower: int
    ideal_manpower: int
    base_barricades: int
    ideal_barricades: int
    label: str = ""              # human-readable description, optional


@dataclass
class AllocationResult:
    event_id: str
    label: str
    severity: str
    allocated_manpower: int
    ideal_manpower: int
    allocated_barricades: int
    ideal_barricades: int
    manpower_fulfillment_pct: float
    barricade_fulfillment_pct: float
    baseline_met: bool


def _solve_resource_ilp(requests: List[EventResourceRequest], total_budget: int,
                         base_key: str, ideal_key: str, w_base: float = 10.0, w_extra: float = 1.0) -> Dict[str, int]:
    """Solve one resource type's allocation ILP. Returns {event_id: allocated_units}."""
    n = len(requests)
    if n == 0:
        return {}

    bases  = [max(0, getattr(r, base_key)) for r in requests]
    ideals = [max(bases[i], getattr(r, ideal_key)) for i, r in enumerate(requests)]
    extras = [ideals[i] - bases[i] for i in range(n)]
    weights = [SEVERITY_WEIGHT.get(r.severity, 1) for r in requests]

    if not _PULP_AVAILABLE:
        return _greedy_fallback(requests, total_budget, bases, ideals, extras, weights)

    prob = pulp.LpProblem("resource_allocation", pulp.LpMaximize)
    base_vars  = [pulp.LpVariable(f"base_{i}",  0, bases[i],  cat="Integer") for i in range(n)]
    extra_vars = [pulp.LpVariable(f"extra_{i}", 0, extras[i], cat="Integer") for i in range(n)]

    prob += pulp.lpSum(
        weights[i] * (
            w_base  * (base_vars[i]  / bases[i] if bases[i]  > 0 else 0) +
            w_extra * (extra_vars[i] / extras[i] if extras[i] > 0 else 0)
        )
        for i in range(n)
    )
    prob += pulp.lpSum(base_vars) + pulp.lpSum(extra_vars) <= total_budget

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.LpStatus[prob.status] != "Optimal":
        return _greedy_fallback(requests, total_budget, bases, ideals, extras, weights)

    return {
        requests[i].event_id: int(round(base_vars[i].value() + extra_vars[i].value()))
        for i in range(n)
    }


def _greedy_fallback(requests, total_budget, bases, ideals, extras, weights) -> Dict[str, int]:
    n = len(requests)
    order = sorted(range(n), key=lambda i: -weights[i])
    remaining = total_budget
    alloc = [0] * n
    # Pass 1: meet baseline, most severe first
    for i in order:
        give = min(bases[i], remaining)
        alloc[i] += give
        remaining -= give
    # Pass 2: top up toward ideal, most severe first
    for i in order:
        room = ideals[i] - alloc[i]
        give = min(room, remaining)
        alloc[i] += give
        remaining -= give
    return {requests[i].event_id: alloc[i] for i in range(n)}


def optimize_allocation(requests: List[EventResourceRequest],
                         total_manpower: int,
                         total_barricades: int) -> List[AllocationResult]:
    """Given several concurrent events and fixed city-wide resource pools,
    return the severity-weighted optimal allocation for each event."""
    manpower_alloc   = _solve_resource_ilp(requests, total_manpower,   "base_manpower",   "ideal_manpower")
    barricade_alloc  = _solve_resource_ilp(requests, total_barricades, "base_barricades", "ideal_barricades")

    results = []
    for r in requests:
        m_alloc = manpower_alloc.get(r.event_id, 0)
        b_alloc = barricade_alloc.get(r.event_id, 0)
        results.append(AllocationResult(
            event_id=r.event_id,
            label=r.label or r.event_id,
            severity=r.severity,
            allocated_manpower=m_alloc,
            ideal_manpower=r.ideal_manpower,
            allocated_barricades=b_alloc,
            ideal_barricades=r.ideal_barricades,
            manpower_fulfillment_pct=round(100 * m_alloc / max(1, r.ideal_manpower), 1),
            barricade_fulfillment_pct=round(100 * b_alloc / max(1, r.ideal_barricades), 1),
            baseline_met=(m_alloc >= r.base_manpower and b_alloc >= r.base_barricades),
        ))
    # Most severe / least-fulfilled first, so a dispatcher reading top-to-bottom
    # sees what needs attention first.
    results.sort(key=lambda x: (-SEVERITY_WEIGHT.get(x.severity, 1), x.manpower_fulfillment_pct))
    return results


def allocation_summary(results: List[AllocationResult], total_manpower: int, total_barricades: int) -> dict:
    total_ideal_mp = sum(r.ideal_manpower for r in results)
    total_alloc_mp = sum(r.allocated_manpower for r in results)
    unmet = [r.event_id for r in results if not r.baseline_met]
    return {
        "events_count":            len(results),
        "total_manpower_budget":   total_manpower,
        "total_manpower_allocated": total_alloc_mp,
        "total_manpower_ideal_demand": total_ideal_mp,
        "manpower_coverage_pct":  round(100 * total_alloc_mp / max(1, total_ideal_mp), 1),
        "total_barricade_budget": total_barricades,
        "events_below_baseline":  unmet,
        "solver_used":            "PuLP/CBC (ILP)" if _PULP_AVAILABLE else "greedy fallback (PuLP not installed)",
    }
