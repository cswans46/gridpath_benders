from dataclasses import dataclass
from copy import deepcopy
from collections import deque
import contextlib
import os
import math
import time
import logging
import pyomo.environ as pyo
from pyomo.environ import (
    SolverFactory,
    Constraint,
)
from pyomo.opt import TerminationCondition
import multiprocessing as mp
import psutil
from pyomo.core.expr.visitor import identify_variables
from pyomo.repn.standard_repn import generate_standard_repn
# from gridpath.benders.planning import add_approximate_variable_cost, solve_planning_problem
# from gridpath.benders.regularization import solve_int_level_set_problem
# from gridpath.benders.subproblems import solve_subproblem
from gridpath.benders.planning import *
import statistics
from gridpath.benders.master_start import (
    DEFAULT_CAP_FACTOR,
    MAX_CAP_ENLARGEMENTS,
    MAX_REFERENCE_BOUND,
    BOUND_STRATEGIES,
    active_artificial_caps,
    apply_master_interior_point,
    apply_scaled_caps,
    artificial_cap_count,
    enlarge_artificial_caps,
    family_of,
    allocation_share_groups,
    plan_file_path,
    project_onto_master,
    register_artificial_cap,
    resolve_seed_targets,
    save_plan,
    scaled_cap_value,
)
from gridpath.benders.linking_bounds import (
    apply_zero_linking_bounds,
    bounds_cache_path,
    bounds_fingerprint,
    find_free_recession_variables,
    load_bounds_cache,
    parse_zero_linking_rules,
    propagate_upper_bounds,
    save_bounds_cache,
)
from gridpath.benders.regularization import *
from gridpath.benders.subproblems import (
    benders_subproblem_worker,
)
from gridpath.benders.gurobi_benders import (
    create_gurobi_benders_solver,
)
from gridpath.benders.mosek_benders import (
    create_mosek_benders_solver,
)
from gridpath.benders.gams_benders_solver import create_gams_solver
from gridpath.benders.allocation_names import is_signed_performance_standard_allocation

logger = logging.getLogger(__name__)


class BendersMemoryCoordinator:
    """Atomic, shared admission control for persistent and temporary worker memory.

    Reservations are cooperative planning limits, not OS-enforced process limits.
    The shared arrays and condition are passed to the parent and spawned
    workers. A worker may change its reservation whenever its memory phase changes.
    """

    def __init__(self, context, worker_count, budget_bytes, wait_timeout=600):
        self.budget_bytes = int(budget_bytes)
        self.wait_timeout = float(wait_timeout)
        self.persistent = context.Array("q", worker_count, lock=False)
        self.temporary = context.Array("q", worker_count, lock=False)
        self.condition = context.Condition(context.RLock())
        # Heavy Pyomo fallbacks (clone + second MOSEK task) are admitted a few
        # at a time across ALL workers; see _fallback_with_memory_retries.
        self.fallback_slots = context.Semaphore(
            max(1, int(os.getenv("GRIDPATH_BENDERS_FALLBACK_SLOTS", "2")))
        )

    def _overcommit_allowed(self, requested_total, worker_index, reason="after a stalled wait"):
        """True if the OS reports enough free memory to exceed the soft budget."""
        if os.getenv("GRIDPATH_BENDERS_MEMORY_OVERCOMMIT", "1") == "0":
            return False
        try:
            excess = requested_total - self.budget_bytes
            available = psutil.virtual_memory().available
            keep_free = float(
                os.getenv("GRIDPATH_BENDERS_OVERCOMMIT_KEEP_FREE_GB", "16")
            ) * 1024**3
            allowed = available - excess >= keep_free
            if allowed:
                print(
                    "[benders-mem] worker %d admitted %.2f GiB over the soft "
                    "budget %s (OS available %.1f GiB)." % (
                        worker_index, excess / 1024**3, reason, available / 1024**3),
                    flush=True,
                )
            return allowed
        except Exception:
            return False

    def set_reservation(self, worker_index, persistent=None, temporary=None):
        """Atomically replace one worker's reservation, waiting for capacity."""
        worker_index = int(worker_index)
        with self.condition:
            old_persistent = self.persistent[worker_index]
            old_temporary = self.temporary[worker_index]
            new_persistent = old_persistent if persistent is None else max(0, int(persistent))
            new_temporary = old_temporary if temporary is None else max(0, int(temporary))
            requested_total = (
                sum(self.persistent) + sum(self.temporary)
                - old_persistent - old_temporary
                + new_persistent + new_temporary
            )
            if new_persistent + new_temporary > self.budget_bytes:
                raise MemoryError(
                    f"Worker {worker_index} requested "
                    f"{(new_persistent + new_temporary) / 1024**3:.2f} GiB, "
                    f"exceeding the total Benders memory budget "
                    f"({self.budget_bytes / 1024**3:.2f} GiB)."
                )

            deadline = time.monotonic() + self.wait_timeout
            # Waiting in a queue is not a failure while other workers are
            # still taking and releasing memory: the deadline restarts every
            # time the total reserved amount changes. Only a wait during
            # which nothing moved for ``wait_timeout`` seconds is an error.
            last_total = sum(self.persistent) + sum(self.temporary)
            while requested_total > self.budget_bytes:
                # With no other temporary reservations, waiting cannot free
                # capacity: idle workers retain their persistent footprints.
                other_temporary = sum(self.temporary) - self.temporary[worker_index]
                if (
                    other_temporary == 0
                    and os.getenv("GRIDPATH_BENDERS_EARLY_OVERCOMMIT", "0") == "1"
                    and self._overcommit_allowed(
                        requested_total, worker_index,
                        "to avoid an idle-worker deadlock",
                    )
                ):
                    break
                total_now = sum(self.persistent) + sum(self.temporary)
                if total_now != last_total:
                    last_total = total_now
                    deadline = time.monotonic() + self.wait_timeout
                remaining = deadline - time.monotonic()
                if remaining <= 0 and self._overcommit_allowed(
                    requested_total, worker_index
                ):
                    # Nothing moved for ``wait_timeout`` seconds, yet the
                    # machine still has the memory: the budget is a planning
                    # estimate and every resident worker's persistent
                    # reservation had ratcheted up (e.g. after a Phase-I),
                    # which deadlocked all of them. Admit this one.
                    break
                if remaining <= 0:
                    raise MemoryError(
                        f"Worker {worker_index} could not obtain its memory "
                        f"reservation: no reservation changed for "
                        f"{self.wait_timeout:.0f} seconds. "
                        "The resident worker models may collectively exceed "
                        "the configured Benders memory budget."
                    )
                self.condition.wait(timeout=min(remaining, 1.0))
                requested_total = (
                    sum(self.persistent) + sum(self.temporary)
                    - self.persistent[worker_index] - self.temporary[worker_index]
                    + new_persistent + new_temporary
                )

            self.persistent[worker_index] = new_persistent
            self.temporary[worker_index] = new_temporary
            self.condition.notify_all()

    def release(self, worker_index):
        """Release all reservations owned by a worker."""
        with self.condition:
            self.persistent[int(worker_index)] = 0
            self.temporary[int(worker_index)] = 0
            self.condition.notify_all()

    def snapshot(self):
        """Return a consistent snapshot of the current reservations."""
        with self.condition:
            persistent = list(self.persistent)
            temporary = list(self.temporary)
        return {
            "persistent_bytes": sum(persistent),
            "temporary_bytes": sum(temporary),
            "total_reserved_bytes": sum(persistent) + sum(temporary),
            "budget_bytes": self.budget_bytes,
            "workers_with_reservations": sum(
                1 for p, t in zip(persistent, temporary) if p or t
            ),
        }


def _memory_budget_from_system():
    """Calculate the soft Benders budget from physical RAM and environment settings."""
    total = psutil.virtual_memory().total
    fraction = float(os.getenv("GRIDPATH_BENDERS_MEMORY_FRACTION", "0.75"))
    reserve_fraction = float(os.getenv("GRIDPATH_BENDERS_RESERVE_FRACTION", "0.10"))
    minimum_reserve_gb = float(
        os.getenv("GRIDPATH_BENDERS_MINIMUM_RESERVE_GB", "32")
    )
    if not 0 < fraction <= 1:
        raise ValueError("GRIDPATH_BENDERS_MEMORY_FRACTION must be in (0, 1].")
    if not 0 <= reserve_fraction < 1:
        raise ValueError("GRIDPATH_BENDERS_RESERVE_FRACTION must be in [0, 1).")
    if minimum_reserve_gb < 0:
        raise ValueError("GRIDPATH_BENDERS_MINIMUM_RESERVE_GB must be non-negative.")
    reserve = max(reserve_fraction * total, minimum_reserve_gb * 1024**3)
    system_budget = int(min(fraction * total, max(0, total - reserve)))
    # Physical RAM already taken by other processes (leftover workers of a
    # crashed run, browsers, editors) is not available to the workers, so the
    # budget must not exceed what is free now.
    available = psutil.virtual_memory().available
    if os.getenv("GRIDPATH_BENDERS_BUDGET_FROM_AVAILABLE", "1") == "1":
        system_budget = int(min(system_budget, max(0, available - reserve * 0.5)))
    logging.getLogger(__name__).info(
        "Benders memory: total %.1f GiB, available %.1f GiB, worker budget %.1f GiB "
        "(parent RSS %.1f GiB).",
        total / 1024**3, available / 1024**3, system_budget / 1024**3,
        psutil.Process(os.getpid()).memory_info().rss / 1024**3,
    )
    # The parent retains the planning master and is not one of the workers;
    # account for its current RSS before allocating the worker-pool budget.
    master_rss = psutil.Process(os.getpid()).memory_info().rss
    return max(0, system_budget - master_rss)



@dataclass
class BendersResult:
    planning_problem: object
    planning_sol: object
    subop_sol: dict
    LB_hist: list
    UB_hist: list
    gap_hist: list
    termination_status: str
    cpu_time: list
    planning_sol_hist: list
    planning_results: object
    # {ScenarioKey: status dict} from the final-solution export, if run
    final_export_status: dict = None

# ---------------------------------------------------------------------------
# GridPath constraints that can provide implied upper bounds for
# continuous linking variables.
# ---------------------------------------------------------------------------

CAPACITY_BOUND_CONSTRAINTS = (
    "Max_Build_Power_Constraint",
    "Max_Power_Constraint",
    "Max_Build_Stor_Energy_Constraint",
    "Max_Stor_Energy_Constraint",
    "Max_Build_Energy_Constraint",
    "Max_Energy_Constraint",
    "StorNewLin_Max_Duration_Constraint",
    "TxNewLin_Max_Cum_Build_Constraint",
)

def all_variables(model) -> list:
    """Return all variable data objects in the Pyomo model."""
    return list(model.component_data_objects(pyo.Var, descend_into=True))

def _gap_stalled(gap_hist, n_iter, gap_floor):
    """True if the gap is below gap_floor and has not improved for n_iter"""
    if len(gap_hist) <= n_iter:
        return False
    recent = gap_hist[-n_iter:]
    best_before = min(gap_hist[:-n_iter])
    return (
        all(math.isfinite(g) for g in recent)
        and min(recent) <= gap_floor
        and min(recent) >= best_before * (1 - 1e-9)
    )


def _convergence_gaps(ub, lb, relative_tolerance, absolute_tolerance):
    """Return convergence and gaps for a maximization problem.

    The absolute tolerance is a floor for small objectives only: at 1e12 a
    1e-4 gap is below double precision, so the relative tolerance governs.
    """
    if not (math.isfinite(ub) and math.isfinite(lb)):
        return False, math.inf, math.inf
    absolute_gap = abs(ub - lb)
    relative_gap = absolute_gap / max(abs(ub), 1e-10)
    effective_absolute_tolerance = max(
        absolute_tolerance, relative_tolerance * max(abs(ub), abs(lb))
    )
    converged = (
        relative_gap <= relative_tolerance
        and absolute_gap <= effective_absolute_tolerance
        and lb <= ub + relative_tolerance * abs(ub)
    )
    return converged, relative_gap, absolute_gap


def _uncapped_master_upper_bound(instance, optimiser, has_state_cuts=False):
    """Solve a relaxation without artificial caps or cap-dependent theta bounds."""
    if has_state_cuts:
        return None, "state-conditioned cuts may depend on artificial bounds"
    registry = getattr(instance, "_benders_artificial_caps", {})
    sides = {
        "lb": registry.get("lb", {}),
        "ub": registry.get("ub", {}),
    }
    if not any(sides.values()):
        return None, "no artificial caps"

    saved = []
    theta_bounds = getattr(instance, "ThetaLowerBound", None)
    theta_was_active = theta_bounds is not None and theta_bounds.active
    try:
        for side, entries in sides.items():
            for name in entries:
                var = instance.find_component(name)
                if var is None:
                    raise ValueError(f"Artificially capped variable {name!r} is missing")
                if side == "lb":
                    saved.append((var, side, var._lb))
                    var.setlb(None)
                else:
                    saved.append((var, side, var._ub))
                    var.setub(None)
        if theta_was_active:
            theta_bounds.deactivate()
        results = optimiser.solve(instance, tee=False, load_solutions=False)
        termination = results.solver.termination_condition
        if termination != TerminationCondition.optimal:
            return None, f"uncapped master relaxation ended with {termination}"
        try:
            upper_bound = solver_maximization_upper_bound(results)
        except (AttributeError, ValueError):
            return None, "uncapped master solver returned incomplete objective bounds"
        return upper_bound, None
    finally:
        for var, side, bound in reversed(saved):
            if side == "lb":
                var.setlb(bound)
            else:
                var.setub(bound)
        if theta_was_active:
            theta_bounds.activate()


def _get_from_worker(queue, process, key, deadline=None):
    """Blocking queue read that notices a dead worker and stays interruptible."""
    import queue as queue_module

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for Benders worker {key}")
        try:
            timeout = 1.0 if deadline is None else min(1.0, max(0.0, deadline - time.monotonic()))
            return queue.get(timeout=timeout)
        except queue_module.Empty:
            if not process.is_alive():
                try:
                    return queue.get(timeout=1.0)
                except queue_module.Empty:
                    raise RuntimeError(
                        f"Benders worker {key} died "
                        f"(exit code {process.exitcode}); see its traceback above."
                    )

def _light_planning_sol(planning_sol, names):
    """
    Return a PlanningSolution restricted to the variables a worker uses.

    A worker only reads the master values of its own linking variables, so
    sending the full planning solution to every worker every iteration just
    adds pickling time and queue traffic. Names missing from planning_sol are
    left out on purpose: the worker raises its own, more descriptive KeyError.
    """
    return PlanningSolution(
        planning_cost=planning_sol.planning_cost,
        values={n: planning_sol.values[n] for n in names if n in planning_sol.values},
    )


def _dispatch_window(keys, make_message, window, input_queues, output_queues, workers,
                     deadline=None):
    """
    Send one message to each worker in `keys`, keeping at most `window`
    requests in flight, and return {key: result} in the order of `keys`.

    As soon as any worker answers, the next pending key is sent, so one slow
    subproblem no longer holds back the rest of its batch.
    """
    import queue as queue_module
    from collections import deque

    pending = deque(keys)
    in_flight = []
    results = {}

    while pending or in_flight:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {len(in_flight)} Benders worker(s); "
                f"{len(pending)} subproblem(s) had not started."
            )
        while pending and len(in_flight) < window:
            key = pending.popleft()
            input_queues[key].put(make_message(key))
            in_flight.append(key)

        progressed = False
        for key in list(in_flight):
            try:
                result_key, result = output_queues[key].get_nowait()
            except queue_module.Empty:
                if workers[key].is_alive():
                    continue
                # Worker exited: drain anything it managed to send first
                try:
                    result_key, result = output_queues[key].get(timeout=1.0)
                except queue_module.Empty:
                    raise RuntimeError(
                        f"Benders worker {key} died "
                        f"(exit code {workers[key].exitcode}); "
                        f"see its traceback above."
                    )
            results[result_key] = result
            in_flight.remove(key)
            progressed = True

        if not progressed:
            time.sleep(0.005)

    # Deterministic order (sums over subproblems then don't depend on timing)
    return {key: results[key] for key in keys}


@contextlib.contextmanager
def _simplex_master(optimiser):
    """Solve the master with simplex (a vertex, no interior-point noise).

    The interior-point master without crossover returned values 0.03 below a
    zero lower bound, stalled (``trm_stall``) and issued Farkas certificates on
    plain capacity-group rows inside thin trust-region boxes. Simplex returns
    a basic solution that satisfies bounds and rows exactly. Only MOSEK is
    switched; options and the interior-point flag are always restored.
    ``GRIDPATH_BENDERS_TRUST_MASTER_METHOD=interior`` keeps the old behaviour.
    """
    name = str(getattr(optimiser, "name", "")).lower()
    if (
        "mosek" not in name
        or not hasattr(optimiser, "options")
        or os.getenv("GRIDPATH_BENDERS_TRUST_MASTER_METHOD", "simplex").lower()
        == "interior"
    ):
        yield
        return
    keys = ("MSK_IPAR_OPTIMIZER",)
    saved = {k: optimiser.options[k] for k in keys if k in optimiser.options}
    interior_point = getattr(optimiser, "_benders_interior_point", False)
    optimiser.options["MSK_IPAR_OPTIMIZER"] = "MSK_OPTIMIZER_FREE_SIMPLEX"
    optimiser._benders_interior_point = False
    try:
        yield
    finally:
        for k in keys:
            if k in saved:
                optimiser.options[k] = saved[k]
            else:
                optimiser.options.pop(k, None)
        optimiser._benders_interior_point = interior_point


def _solve_trust_region_master(
    planning_problem, planning_variable_names, planning_variables, center,
    radius, optimiser, fallback, required_variables,
):
    """Master solve inside a relative box around the last evaluated plan.

    Used while no violation-free plan exists (LB = -inf). The level-set master
    of Pecci-Jenkins is unavailable then, and the plain master jumps to an
    extreme point of the artificial caps at every iteration (the recourse cost
    of the evaluated plans grew from 1e14 to 1e21 in the Dec 10 run). Each
    continuous planning variable is restricted to ``center +- radius * scale``
    with scale = max(|center|, 1% of the mean |center| of its variable
    family, GRIDPATH_BENDERS_TRUST_MIN_SCALE), so variables at zero can still
    move (a box 1e-6 wide around a centre that satisfies the rows only to
    1e-6 is numerically infeasible). The box is enlarged x4 when the master is
    infeasible in it; bounds and the cap strategy are always restored.
    ``fallback`` is returned if no box works.
    """
    with _simplex_master(optimiser):
        return _solve_trust_region_master_box(
            planning_problem, planning_variable_names, planning_variables,
            center, radius, optimiser, fallback, required_variables,
        )


def _solve_trust_region_master_box(
    planning_problem, planning_variable_names, planning_variables, center,
    radius, optimiser, fallback, required_variables,
):
    log = logging.getLogger(__name__)
    min_scale = float(os.getenv("GRIDPATH_BENDERS_TRUST_MIN_SCALE", "1.0"))
    family_values = {}
    for var in planning_variables:
        value = center.values.get(var.name)
        if value is None or not math.isfinite(value):
            continue
        family_values.setdefault(var.name.split("[")[0], []).append(abs(value))
    family_floor = {
        family: 1e-2 * (sum(values) / len(values))
        for family, values in family_values.items()
    }
    saved = [(var, var.lb, var.ub) for var in planning_variables]
    saved_strategy = getattr(planning_problem, "_benders_cap_strategy", None)
    try:
        # Infeasibility inside the box must not trigger cap enlargement.
        planning_problem._benders_cap_strategy = "trust_region"
        for attempt in range(1, 5):
            for var, lower, upper in saved:
                value = center.values.get(var.name)
                if value is None or not math.isfinite(value):
                    continue
                scale = max(
                    abs(value),
                    family_floor.get(var.name.split("[")[0], 0.0),
                    min_scale,
                )
                new_lower = value - radius * scale
                new_upper = value + radius * scale
                if lower is not None:
                    new_lower = max(new_lower, lower)
                if upper is not None:
                    new_upper = min(new_upper, upper)
                if new_lower > new_upper:  # centre outside the original bounds
                    new_lower = new_upper = (
                        new_lower if upper is None else new_upper
                    )
                var.setlb(new_lower)
                var.setub(new_upper)
            try:
                solution, _obj, _results = solve_planning_problem(
                    planning_problem,
                    planning_variable_names,
                    optimiser,
                    required_variables=required_variables,
                )
                log.info(
                    "Trust-region master solved (radius %.3g, attempt %d).",
                    radius, attempt,
                )
                return solution
            except Exception as error:  # noqa: BLE001 - infeasible in the box
                log.warning(
                    "Trust-region master failed with radius %.3g (%s); "
                    "enlarging the box.", radius, str(error)[:120],
                )
                radius *= 4.0
    finally:
        for var, lower, upper in saved:
            var.setlb(lower)
            var.setub(upper)
        if saved_strategy is None:
            try:
                del planning_problem._benders_cap_strategy
            except AttributeError:
                pass
        else:
            planning_problem._benders_cap_strategy = saved_strategy
    return _damped_step(center, fallback, planning_variables, 0.25)


def _damped_step(center, target, planning_variables, fraction,
                 note="No trust-region master could be solved"):
    """Point ``center + fraction * (target - center)`` for continuous variables.

    Used for the in-out step, and when no trust-region master could be solved:
    the plain master optimum ``target`` is an extreme point of the caps (it
    produced recourse costs of 1e21 and an access violation in the native
    solver), so only a fraction of the step towards it is taken. Both end
    points satisfy the master's rows and bounds, hence so does the result,
    which stays inside the original bounds.
    """
    blended = deepcopy(target)
    log = logging.getLogger(__name__)
    moved = 0
    for var in planning_variables:
        c = center.values.get(var.name)
        t = target.values.get(var.name)
        if c is None or t is None or not (math.isfinite(c) and math.isfinite(t)):
            continue
        value_ = c + fraction * (t - c)
        if var.lb is not None:
            value_ = max(value_, var.lb)
        if var.ub is not None:
            value_ = min(value_, var.ub)
        blended.values[var.name] = value_
        moved += 1
    log.warning(
        "%s; taking %.0f%% of the step "
        "towards the plain master optimum for %d variable(s).",
        note, 100 * fraction, moved,
    )
    return blended


def _terminate_workers(workers):
    """Stop only worker processes created by this Benders run."""
    for process in workers.values():
        if process.is_alive():
            process.terminate()
    for process in workers.values():
        process.join()


def benders(
    planning_problem,
    dynamic_components,
    scenario_directory,
    benders_subproblems,
    linking_vars,
    setup,
    multi_stage,
    parsed_arguments,
    solver_options=None,
):
    """Run Benders and always release the workers created by this run."""
    workers = {}
    discrete_domains = [
        (v, v.domain, v.lb, v.ub)
        for v in all_variables(planning_problem)
        if v.is_binary() or v.is_integer()
    ]
    try:
        return _benders_impl(
            planning_problem, dynamic_components, scenario_directory,
            benders_subproblems, linking_vars, setup, multi_stage,
            parsed_arguments, solver_options, workers,
        )
    finally:
        _terminate_workers(workers)
        for var, domain, lower, upper in discrete_domains:
            var.domain = domain
            var.setlb(lower)
            var.setub(upper)


def _benders_impl(
    planning_problem,
    dynamic_components,
    scenario_directory,
    benders_subproblems,
    linking_vars,
    setup,
    multi_stage,
    parsed_arguments,
    solver_options=None,
    workers=None,
):
    """Run Benders decomposition over the planning master and recourse workers.

    The routine initializes the master, starts one persistent worker per
    operational subproblem, and iterates between recourse solves, cut
    generation, bound updates, and a new master solve. With ``pj_relax``,
    it first solves a continuous master relaxation, then restores master
    integrality. All cuts use the global operational LP relaxation; true MIP
    evaluations provide feasible incumbents. Stabilization only selects the
    next trial point.
    """
    print("Running Benders decomposition...")

    solver_start = time.time()
    # If we expect the subproblem to be feasible, we can skip adding slacks to the subproblem variables.
    add_approximate_variable_cost(
        planning_problem,
        benders_subproblems
    )

    max_iter = setup["MaxIter"]
    conv_tol = setup["ConvTol"]
    abs_gap_tol = setup.get("AbsGapTol", math.inf)
    max_cpu = setup["MaxCpuTime"]
    max_cpu = float(max_cpu)
    if math.isnan(max_cpu) or max_cpu <= 0:
        raise ValueError("MaxCpuTime must be positive.")
    deadline = time.monotonic() + max_cpu if math.isfinite(max_cpu) else None
    gamma = setup["StabParam"]
    stab_dynamic = setup["StabDynamic"]

    master_discrete_method = setup.get(
        "MasterDiscreteMethod",
        "pj_relax",
    )

    operational_discrete_method = setup.get(
        "OperationalDiscreteMethod",
        "fixed_z",
    )

    stabilization_method = setup.get(
        "StabilizationMethod",
        "none",
    )

    valid_master_discrete_methods = {
        "none",
        "pj_relax",
        "linearized",
        "djc",
    }

    valid_operational_discrete_methods = {
        "pj_relax",
        "fixed_z",
    }

    valid_stabilization_methods = {
        "none",
        "l1",
        "l2",
    }

    if master_discrete_method not in valid_master_discrete_methods:
        raise ValueError(
            f"Invalid MasterDiscreteMethod="
            f"{master_discrete_method!r}. "
            f"Expected one of "
            f"{sorted(valid_master_discrete_methods)}."
        )

    if operational_discrete_method not in valid_operational_discrete_methods:
        raise ValueError(
            f"Invalid OperationalDiscreteMethod="
            f"{operational_discrete_method!r}. "
            f"Expected one of "
            f"{sorted(valid_operational_discrete_methods)}."
        )

    if stabilization_method not in valid_stabilization_methods:
        raise ValueError(
            f"Invalid StabilizationMethod="
            f"{stabilization_method!r}. "
            f"Expected one of "
            f"{sorted(valid_stabilization_methods)}."
        )

    if (
            stabilization_method in {"l1", "l2"}
            and abs(gamma) < 1e-12
    ):
        raise ValueError(
            f"StabilizationMethod={stabilization_method!r} "
            "requires a nonzero StabParam."
        )

    term_status = "NONE"

    requested_master_method = master_discrete_method
    solver_interface_name = str(parsed_arguments.solver).lower()
    gams_options = dict(solver_options or {})
    gams_backend_name = str(gams_options.get("solver", "")).lower()
    is_gams = solver_interface_name == "gams"
    is_native_mosek = "mosek" in solver_interface_name and not is_gams
    use_native_djc = (
        requested_master_method != "linearized"
        and is_native_mosek
    )
    if master_discrete_method == "linearized":
        master_discrete_method = "pj_relax"

    # True means the master is currently using its original
    # integer/binary domains.
    master_integrality_restored = (
            master_discrete_method != "pj_relax"
    )

    if requested_master_method in ("djc", "linearized"):
        logger.warning(
            "MasterDiscreteMethod=%r retains its master-domain behavior, but "
            "state-conditioned cuts are disabled; globally valid LP cuts "
            "are used instead.", requested_master_method,
        )
    if requested_master_method == "djc" and setup.get("DjcSeedStates", False):
        raise ValueError(
            "DjcSeedStates is unsupported: enumerated states are not "
            "necessarily feasible master plans. Use a projected SeedPlan."
        )

    planning_constraint_names = {
        component.name
        for component in planning_problem.component_objects(
            Constraint,
            active=True,
        )
    }

    # ---------------------------------------------------------
    # 2. Identify master variables
    # ---------------------------------------------------------

    planning_variables = all_variables(planning_problem)

    planning_variable_names = [
        v.name
        for v in planning_variables
    ]

    binary_vars = [
        v for v in planning_variables
        if v.is_binary()
    ]

    integer_vars = [
        v for v in planning_variables
        if v.is_integer() and not v.is_binary()
    ]
    original_discrete_domains = [
        (v, v.domain, v.lb, v.ub) for v in integer_vars + binary_vars
    ]
    
    # ---------------------------------------------------------
    # P&J-style initialization without a global recourse bound
    # ---------------------------------------------------------

    linking_variable_names = set(linking_vars)

    has_discrete_linking_vars = any(
        var.name in linking_variable_names
        for var in binary_vars + integer_vars
    )

    use_pj_initialization = (
        setup.get("UsePjInitialization", True)
        and not has_discrete_linking_vars
    )

    if (
        setup.get("UsePjInitialization", True)
        and has_discrete_linking_vars
    ):
        logger.warning(
            "UsePjInitialization requested, but discrete linking "
            "variables are present. Retaining the global recourse "
            "bound calculation for this run."
        )

    # "none" assumes continuous linking variables. If discrete ones exist,
    # fall back to P&J (relaxation, then state cuts) instead of failing.
    if master_discrete_method == "none":
        _discrete_linking = {
            var.name
            for var in binary_vars + integer_vars
            if var.name in set(linking_vars)
        }
        if _discrete_linking:
            logger.warning(
                "MasterDiscreteMethod='none' but %d discrete linking "
                "variable(s) exist; falling back to 'pj_relax'.",
                len(_discrete_linking),
            )
            master_discrete_method = "pj_relax"
            use_native_djc = is_native_mosek

    # ---------------------------------------------------------
    # Apply P&J relaxation to the master
    # ---------------------------------------------------------

    if master_discrete_method == "pj_relax":

        for v, _, lower, upper in original_discrete_domains:
            v.domain = pyo.Reals
            v.setlb(lower)
            v.setub(upper)

        master_integrality_restored = False

    elif master_discrete_method == "none":

        linking_variable_names = set(linking_vars)
        discrete_linking_vars = {
            var.name
            for var in binary_vars + integer_vars
            if var.name in linking_variable_names
        }
        if discrete_linking_vars:
            raise ValueError(
                "MasterDiscreteMethod='none' requires continuous "
                "linking variables. Discrete linking variables found: "
                f"{sorted(discrete_linking_vars)[:20]}"
            )

        master_integrality_restored = True

    elif master_discrete_method in {
        "linearized",
        "djc",
    }:
        master_integrality_restored = False

    else:
        raise ValueError(
            f"Unknown BendersDiscreteMethod: "
            f"{master_discrete_method!r}."
        )

    # This calls on mosek benders solver to implement
    # The correct solver for the task (this depends on the stabilisation
    # and binary method requested).

    if is_gams:
        optimiser = create_gams_solver(
            gams_options,
            executable=parsed_arguments.solver_executable,
        )
    elif is_native_mosek:
        optimiser = create_mosek_benders_solver()

        # Apply options from solver_options.csv to the actual
        # native MOSEK Benders solver.
        for option_name, option_value in gams_options.items():
            if option_name not in {"solver", "solver_name"}:
                optimiser.options[option_name] = option_value
    elif "gurobi" in solver_interface_name:
        optimiser = create_gurobi_benders_solver()
    elif parsed_arguments.solver_executable is not None:
        optimiser = SolverFactory(
            parsed_arguments.solver,
            executable=parsed_arguments.solver_executable,
        )
    else:
        optimiser = SolverFactory(parsed_arguments.solver)

    # Mute solver output during Benders iterations. For GAMS, options are
    # written to the underlying optimizer's .opt file by GamsSolverAdapter.
    solver_name = parsed_arguments.solver.lower()
    if "mosek" in solver_name or (is_gams and gams_backend_name.startswith("mosek")):
        optimiser.options["MSK_IPAR_LOG"] = "0"
    elif "gurobi" in solver_name:
        optimiser.options["OutputFlag"] = 0

    # Optional: interior-point master without crossover (independent of the
    # bound strategy and the seeded start).
    if setup.get("MasterInteriorPoint", False):
        if apply_master_interior_point(optimiser, parsed_arguments.solver):
            print(
                "Benders: master solves use the interior-point method "
                "without crossover (--benders_master_interior_point)."
            )
        else:
            logger.warning(
                "--benders_master_interior_point is not supported for "
                "solver %r; ignored.", parsed_arguments.solver,
            )

    bound_strategy = str(setup.get("BoundStrategy", "legacy")).lower()
    if bound_strategy not in BOUND_STRATEGIES:
        raise ValueError(
            "Invalid BoundStrategy=%r. Expected one of %s."
            % (bound_strategy, list(BOUND_STRATEGIES))
        )
    cap_factor = float(setup.get("CapFactor", DEFAULT_CAP_FACTOR))
    if cap_factor <= 1.0:
        raise ValueError("--benders_cap_factor must be greater than 1.")
    planning_problem._benders_cap_strategy = bound_strategy
    planning_problem._benders_cap_factor = cap_factor
    print("Benders: --benders_bound_strategy = %s (cap factor %g)"
          % (bound_strategy, cap_factor))

    # ---------------------------------------------------------
    # Create and Solve Subproblem in assigning processors
    # ---------------------------------------------------------

    # ---------------------------------------------------------
    # Finite bounds for continuous linking variables.
    #
    # Workers solve a global LP relaxation of the recourse problem to get
    # a bound on theta. That LP does not contain the master's capacity /
    # potential constraints or investment costs, so linking variables
    # without an explicit upper bound can drive it unbounded. Derive
    # bounds here, from the master, and hand them to the workers.
    # ---------------------------------------------------------

    linking_var_bounds = None

    # Variables the user declares to be zero (--benders_zero_linking_vars)
    # get bounds [0, 0] in the master. This is applied before any bound is
    # derived, so FBBT and OBBT never see them, and it holds on both the PJ
    # initialisation path and the bounded-first-master path.
    zero_rules = parse_zero_linking_rules(setup.get("ZeroLinkingVars"))
    print(
        "Benders: --benders_zero_linking_vars = %r"
        % (setup.get("ZeroLinkingVars") or "(not set)")
    )
    if zero_rules:
        zeroed = apply_zero_linking_bounds(
            planning_problem, linking_vars, zero_rules
        )
        print(
            "Benders: %d linking variable(s) set to zero by "
            "--benders_zero_linking_vars %s."
            % (len(zeroed), setup.get("ZeroLinkingVars"))
        )

    if not use_pj_initialization:
        linking_var_bounds = compute_linking_variable_bounds(
            planning_problem,
            linking_vars,
            optimiser,
            allow_obbt=setup.get("RecourseBoundOBBT", True),
            use_propagation=setup.get("BoundPropagation", True),
            use_cache=setup.get("BoundsCache", True),
            cache_dir=(
                setup.get("BoundsCacheDir")
                or os.path.join(scenario_directory, "benders_bounds_cache")
            ),
            bound_strategy=bound_strategy,
            cap_factor=cap_factor,
        )

    print("Building subproblems for Benders decomposition...")

    # The native MOSEK task path is integrated in the single worker
    # implementation (subproblems.py) and is controlled by
    # GRIDPATH_BENDERS_NATIVE_TASK / GRIDPATH_BENDERS_TASK_OFFLOAD.  The old
    # GRIDPATH_BENDERS_WORKER_BACKEND switch is accepted for compatibility
    # only ("mosek_task" is the default behaviour for MOSEK solvers).
    worker_backend = os.getenv("GRIDPATH_BENDERS_WORKER_BACKEND", "pyomo").strip().lower()
    if worker_backend not in {"pyomo", "mosek_task"}:
        raise ValueError(
            "GRIDPATH_BENDERS_WORKER_BACKEND must be 'pyomo' or 'mosek_task', "
            f"not {worker_backend!r}."
        )
    worker_target = benders_subproblem_worker
    if worker_backend == "mosek_task":
        os.environ.setdefault("GRIDPATH_BENDERS_NATIVE_TASK", "1")

    ctx = mp.get_context("spawn")

    if workers is None:
        workers = {}
    input_queues = {}
    output_queues = {}

    linking_variables_sub = {}
    linking_variables_sub_by_type = {}
    recourse_cost_lower_bounds = {}
    worker_keys = list(benders_subproblems)
    continuous_linking_variable_names = []
    seen_continuous = set()

    if requested_master_method == "djc" and not is_native_mosek:
        raise ValueError(
            "BendersDiscreteMethod='djc' requires the direct native MOSEK "
            "Benders solver. GAMS + MOSEK supports standard Benders cuts, "
            "but does not expose the native MOSEK DJC interface."
        )

    try:
        worker_batch_size = max(
            1,
            int(parsed_arguments.n_parallel_solve),
        )
    except (AttributeError, TypeError, ValueError):
        worker_batch_size = 1

    startup_semaphore = ctx.Semaphore(worker_batch_size)
    memory_budget_bytes = _memory_budget_from_system()
    memory_coordinator = BendersMemoryCoordinator(
        ctx,
        len(worker_keys),
        memory_budget_bytes,
        wait_timeout=float(
            os.getenv("GRIDPATH_BENDERS_MEMORY_WAIT_TIMEOUT", "600")
        ),
    )
    logger.info(
        'Benders dynamic memory budget: %.1f GiB (physical RAM %.1f GiB).',
        memory_budget_bytes / 1024**3,
        psutil.virtual_memory().total / 1024**3,
    )

    for worker_index, key in enumerate(worker_keys):
        input_queue = ctx.Queue()
        output_queue = ctx.Queue()

        process = ctx.Process(
            target=worker_target,
            args=(
                key,
                planning_constraint_names,
                linking_vars,
                input_queue,
                output_queue,
                scenario_directory,
                multi_stage,
                parsed_arguments,
                gams_options if is_gams else None,
                startup_semaphore,
                linking_var_bounds,
                not use_pj_initialization,
                memory_coordinator,
                worker_index,
            ),
        )

        process.daemon = True
        process.start()

        workers[key] = process
        input_queues[key] = input_queue
        output_queues[key] = output_queue

    # Workers reserve startup memory before building. The coordinator then
    # replaces the startup estimate with measured resident model memory and
    # releases the temporary startup reservation before READY. The semaphore
    # separately limits simultaneous model builds / initial recourse solves.
    for key in worker_keys:
        try:
            result = _get_from_worker(
                output_queues[key], workers[key], key, deadline=deadline
            )
        except (TimeoutError, RuntimeError):
            _terminate_workers(workers)
            raise

        if result["status"] != "READY":
            raise RuntimeError(
                f"Worker {key} failed to initialise."
            )

        linking_variables_sub[key] = (
            result["present_linking_vars"]
        )
        linking_variables_sub_by_type[key] = (
            result["linking_vars_by_type"]
        )

        if result["recourse_upper_bound"] is not None:
            recourse_cost_lower_bounds[key] = -float(
                result["recourse_upper_bound"]
            )

        if requested_master_method in ("djc", "linearized") and (
            requested_master_method == "djc" or use_native_djc
        ):
            integer_linking_vars = (
                linking_variables_sub_by_type[key]["integer"]
            )

            if integer_linking_vars:
                raise NotImplementedError(
                    "Native MOSEK DJC currently supports binary "
                    "linking variables only. "
                    f"Subproblem '{key}' contains integer "
                    f"linking variables: {integer_linking_vars}"
                )

        for name in linking_variables_sub_by_type[key]["continuous"]:
            if name not in seen_continuous:
                continuous_linking_variable_names.append(name)
                seen_continuous.add(name)

    # Only variables actually used by operational subproblems
    # must have values in the master solution.
    # ---------------------------------------------------------
    # Identify all master variables required by operational workers
    # ---------------------------------------------------------

    required_planning_variable_names = {
        name
        for names in linking_variables_sub.values()
        for name in names
    }

    logger.info(
        "Benders master has %d total variables and %d required "
        "linking variables.",
        len(planning_variable_names),
        len(required_planning_variable_names),
    )

    target_variable = "PRM_Shortage_MW[PRM_AB,2030]"

    logger.info(
        "%s is a required linking variable: %s",
        target_variable,
        target_variable in required_planning_variable_names,
    )
    
    # A maximized operational NPV has an LP-relaxation upper bound. Its
    # negative is a valid lower bound for the net-operating-cost theta.
    if not use_pj_initialization:
        set_recourse_cost_lower_bounds(
            planning_problem,
            recourse_cost_lower_bounds,
        )
        # The worker bounds were computed over the current linking-variable
        # box. Expanding it would invalidate both theta bounds and big-M cuts.
        planning_problem._benders_caps_frozen = True

    # ---------------------------------------------------------
    # Initially solve planning problem
    # ---------------------------------------------------------

    # Preserve the original master objective.
    original_master_objective_expr = planning_problem.MasterObjective.expr

    pj_initialization_complete = not use_pj_initialization

    if use_pj_initialization:
        # Keep the planning-only objective active during initialization
        # and any necessary feasibility-restoration iterations.
        planning_problem.MasterObjective.set_value(
            planning_problem.ePlanningNPV
        )

        # The default theta >= 0 constraint is not necessarily valid:
        # net operating costs can be negative when carbon-credit revenue
        # exceeds operating costs. Preserve an explicitly supplied
        # operating-cost lower bound, but remove the default otherwise.
        if not hasattr(planning_problem, "eLowerBoundOperatingCost"):
            planning_problem.ThetaLowerBound.clear()

    if bound_strategy == "scaled_caps":
        # Cap every remaining unbounded continuous master variable with a
        # scaled artificial cap, so the first master is bounded and
        # meaningful. The caps are validated before Benders may stop.
        n_capped = apply_scaled_caps(
            planning_problem, planning_variables, cap_factor
        )
        print(
            "Benders scaled caps: %d further master bound(s) set; %d "
            "artificial bound(s) in total." % (
                n_capped, artificial_cap_count(planning_problem)
            )
        )

    planning_sol, master_obj, planning_results = solve_planning_problem(
        planning_problem,
        planning_variable_names,
        optimiser,
        required_variables=required_planning_variable_names,
    )

    # The planning-only objective is NOT a valid Benders upper bound.
    UB = math.inf if use_pj_initialization else master_obj
    LB = -math.inf

    LB_hist = [LB]
    UB_hist = [UB]
    gap_hist = [math.inf]
    cpu_time = [time.time() - solver_start]

    planning_sol_best = None
    subop_sol_best = None

    planning_sol_hist = [
        [
            planning_sol.values.get(name, math.nan)
            for name in planning_variable_names
        ]
    ]

    stabilization_variables = [
        v
        for v in planning_variables
        if v.name in seen_continuous
    ]
    relaxed_recourse_samples = {
        key: deque(maxlen=32)
        for key in worker_keys
    }

    djc_seeds = []
    planning_problem._benders_dump_dir = scenario_directory
    trust_state = {"best": math.inf, "center": None, "radius": None}
    # Seeded start (--benders_seed_plan): project a sensible plan onto the
    # master's feasible set and evaluate it first, so the first cuts are
    # taken at a meaningful point rather than at a capped optimum.
    seed_setting = setup.get("SeedPlan", "none")
    if str(seed_setting or "none").strip().lower() not in ("", "none"):
        continuous_seed_names = [
            v.name for v in planning_variables
            if not v.is_binary() and not v.is_integer()
            and not v.fixed
            and v.name in required_planning_variable_names
        ]
        seed_targets, seed_note = resolve_seed_targets(
            planning_problem, seed_setting, scenario_directory,
            continuous_seed_names,
        )
        print("Benders seed plan: %s." % seed_note)
        if seed_targets:
            projected, projection_note = project_onto_master(
                planning_problem, optimiser, seed_targets,
                share_groups=allocation_share_groups(planning_problem),
            )
            if projected:
                seed_sol = process_planning_sol(
                    planning_problem,
                    planning_variable_names,
                    required_variables=required_planning_variable_names,
                )
                print("Benders seed plan projected onto the master: %s."
                      % projection_note)
                djc_seeds.insert(0, seed_sol)
            else:
                logger.warning(
                    "Seed plan skipped: %s.", projection_note
                )
    save_plan_enabled = bool(setup.get("SavePlan", True))
    incumbent_plan_path = plan_file_path(scenario_directory)

    n_seeds = len(djc_seeds)
    if djc_seeds:
        planning_sol = djc_seeds.pop(0)
    evaluating_seed = bool(n_seeds)
    if artificial_cap_count(planning_problem):
        logger.warning(
            "Benders bounds and gaps are provisional within artificial caps; "
            "the uncapped master relaxation must be solved before optimality "
            "can be certified."
        )

    workers_terminated = False
    for k in range(max_iter + 1 + n_seeds):
        # ---------------------------------------------------------
        # Send current planning solution to every operational worker
        # ---------------------------------------------------------

        _iteration_planning_sol = planning_sol
        # Relatively complete recourse for the policy allocations. Default
        # ("phase1"): a day that cannot meet its allocation sends a normalised
        # feasibility cut from a Phase-I that relaxes only the allocation rows
        # (a violation is a fraction of the row's own scale). The older
        # "penalty" mode lets those rows be violated at a price in the first
        # iterations; the price made the recourse cost 99.9 % penalty (1e19)
        # and the cuts numerically unusable.
        _allocation_mode = os.getenv(
            "GRIDPATH_BENDERS_ALLOCATION_RECOURSE", "phase1"
        ).lower()
        _elastic_penalty = None
        if (
            setup.get("ElasticAllocations", False)
            and _allocation_mode == "penalty"
            and k < int(setup.get("ElasticIterations", 10))
        ):
            _elastic_penalty = float(setup.get("ElasticPenalty", 1.0)) * (
                float(setup.get("ElasticGrowth", 1.0)) ** k
            )
        _allocation_phase_one = bool(
            setup.get("ElasticAllocations", False)
            and _allocation_mode == "phase1"
        )
        try:
            subop_sol = _dispatch_window(
                worker_keys,
                lambda key: {
                    "planning_sol": _light_planning_sol(
                        _iteration_planning_sol, linking_variables_sub[key]
                    ),
                    # Globally valid cuts require the operational LP
                    # relaxation, including relaxed discrete linking vars.
                    "master_discrete_method": "pj_relax",
                    "operational_discrete_method": "pj_relax",
                    "master_integrality_restored": False,
                    "elastic_penalty": _elastic_penalty,
                    "allocation_phase_one": _allocation_phase_one,
                },
                worker_batch_size,
                input_queues,
                output_queues,
                workers,
                deadline=deadline,
            )
        except TimeoutError as error:
            logger.warning("%s", error)
            _terminate_workers(workers)
            workers_terminated = True
            term_status = "TIMELIMIT"
            break
        except RuntimeError:
            _terminate_workers(workers)
            raise

        # ---------------------------------------------------------
        # Determine Benders phases (from setup dictionary)
        # ---------------------------------------------------------
        # Master-discrete handling concerns investment/linking variables;
        # OperationalDiscreteMethod independently controls recourse vars.

        pj_relaxed_phase = (
                master_discrete_method == "pj_relax"
                and not master_integrality_restored
        )
        mip_keys = [
            key for key, result in subop_sol.items() if result.get("is_mip")
        ]
        if mip_keys and operational_discrete_method == "pj_relax":
            raise ValueError(
                "OperationalDiscreteMethod='pj_relax' cannot certify the "
                "original problem when operational integer variables exist. "
                "Use 'fixed_z' for separate MIP incumbent evaluations."
            )

        # Every trial requests globally valid relaxation cuts. State-specific
        # fixed-z cuts are not valid bounds for integer operational recourse.
        # ---------------------------------------------------------
        # Process subproblem results
        # ---------------------------------------------------------

        for result_key, result in subop_sol.items():

            if (
                result.get("continuous_lambda") is not None
                and result.get("continuous_point") is not None
            ):
                drop_cut = False
                if not result["feasible"]:
                    worst_excluded = 0.0
                    worst_excluded_tol = 0.0
                    for previous_sample in relaxed_recourse_samples[
                        result_key
                    ]:
                        cut_at_sample = float(result.get("cut_cost", result["op_cost"]))
                        cut_scale = max(
                            1.0,
                            abs(float(result["op_cost"])),
                            abs(float(previous_sample["op_cost"])),
                        )

                        for name, dual in result[
                            "continuous_lambda"
                        ].items():
                            previous_point = float(
                                previous_sample["point"][name]
                            )
                            current_point = float(
                                result["continuous_point"][name]
                            )
                            term = float(dual) * (
                                previous_point - current_point
                            )
                            cut_at_sample += term
                            cut_scale += abs(term)

                        violation = max(0.0, cut_at_sample)
                        tolerance = min(
                            abs_gap_tol,
                            5e-4 * cut_scale,
                        )
                        if violation > tolerance and violation > worst_excluded:
                            worst_excluded = violation
                            worst_excluded_tol = tolerance
                    if worst_excluded > 0.0:
                        # The cut is not valid at a point that was feasible
                        # (inexact restoration duals on a badly scaled LP).
                        # Do not stop the run: lower the cut's constant term
                        # by the worst excess so that every previous feasible
                        # sample satisfies it again. The weakened cut is valid
                        # at those samples and still cuts the current plan off
                        # whenever the restoration slack exceeds the excess.
                        base_cost = float(result.get("cut_cost", result["op_cost"]))
                        repaired = base_cost - worst_excluded * (1.0 + 1e-6)
                        logging.getLogger(__name__).warning(
                            "Relaxed Benders feasibility cut for %s excluded a "
                            "previously feasible LP sample by %.6g (tolerance "
                            "%.6g); restoration slack %.6g. %s",
                            result_key, worst_excluded, worst_excluded_tol,
                            base_cost,
                            "Cut weakened to %.6g." % repaired
                            if repaired > worst_excluded_tol
                            else "Cut dropped: it would no longer cut the plan off.",
                        )
                        if os.getenv("GRIDPATH_BENDERS_STRICT_CUT_CHECK", "0") == "1":
                            raise RuntimeError(
                                "Relaxed Benders feasibility cut excludes "
                                "a previously feasible LP sample. "
                                f"Subproblem: {result_key}; "
                                f"cut violation: {worst_excluded:.12g}; "
                                f"tolerance: {worst_excluded_tol:.12g}; "
                                f"restoration slack: "
                                f"{result['op_cost']:.12g}."
                            )
                        if repaired <= worst_excluded_tol:
                            drop_cut = True
                        else:
                            result["cut_cost"] = repaired
                if not drop_cut:
                    add_relaxed_benders_cut(
                        planning_problem=planning_problem,
                        subproblem_key=result_key,
                        linking_vars=(
                            result["continuous_lambda"].keys()
                        ),
                        benders_lambda=(
                            result["continuous_lambda"]
                        ),
                        benders_point=(
                            result["continuous_point"]
                        ),
                        op_cost=float(result.get("cut_cost", result["op_cost"])),
                        theta_coeff=result.get(
                            "theta_coeff",
                            1.0,
                        ),
                    )

                if result["feasible"]:
                    for previous_sample in relaxed_recourse_samples[
                        result_key
                    ]:
                        cut_at_sample = float(result.get("cut_cost", result["op_cost"])) + sum(
                            float(dual)
                            * (
                                float(previous_sample["point"][name])
                                - float(result["continuous_point"][name])
                            )
                            for name, dual in result[
                                "continuous_lambda"
                            ].items()
                        )
                        over = cut_at_sample - float(
                            previous_sample["op_cost"]
                        )
                        if over > max(
                            abs_gap_tol,
                            1e-6 * abs(float(previous_sample["op_cost"])),
                        ):
                            logging.warning(
                                "Benders cut diagnostic: cut for %s "
                                "overestimates a previous sample by %.6g "
                                "(sample recourse %.6g).",
                                result_key,
                                over,
                                float(previous_sample["op_cost"]),
                            )
                    logging.info(
                        "Benders credit linking point for %s: %s",
                        result_key,
                        {
                            k: v
                            for k, v in result["continuous_point"].items()
                            if "CARBON_CREDIT" in k
                        },
                    )
                    relaxed_recourse_samples[result_key].append(
                        {
                            "point": dict(result["continuous_point"]),
                            "op_cost": float(result["op_cost"]),
                        }
                    )

            else:
                raise RuntimeError(
                    f"Subproblem {result_key} returned no LP cut data."
                )

        # ---------------------------------------------------------
        # Evaluate feasible incumbent
        # ---------------------------------------------------------

        # An evaluation that used elastic violation is not a feasible plan:
        # its cuts are valid (penalised cost <= true cost) but it must not
        # set the lower bound.
        incumbent_results = subop_sol
        lp_candidate_feasible = all(
            result["feasible"]
            and float(result.get("elastic_violation") or 0.0) <= 1e-6
            for result in subop_sol.values()
        )
        if lp_candidate_feasible and mip_keys and not pj_relaxed_phase:
            try:
                mip_results = _dispatch_window(
                    mip_keys,
                    lambda key: {
                        "command": "MIP_INCUMBENT",
                        "planning_sol": _light_planning_sol(
                            planning_sol, linking_variables_sub[key]
                        ),
                    },
                    worker_batch_size,
                    input_queues,
                    output_queues,
                    workers,
                    deadline=deadline,
                )
            except TimeoutError as error:
                logger.warning("%s", error)
                _terminate_workers(workers)
                workers_terminated = True
                term_status = "TIMELIMIT"
                break
            for key, mip_result in mip_results.items():
                if "error" in mip_result:
                    raise RuntimeError(mip_result["error"])
            if not all(result["feasible"] for result in mip_results.values()):
                logger.warning(
                    "An operational MIP is infeasible at the current plan; "
                    "LP cuts cannot exclude that integer-only infeasibility."
                )
                term_status = "INTEGER_RECOURSE"
                break
            incumbent_results = {
                key: (
                    dict(result, op_cost=mip_results[key]["op_cost"])
                    if key in mip_results else result
                )
                for key, result in subop_sol.items()
            }

        if lp_candidate_feasible:
            LB_new = compute_incumbent_npv(
                planning_sol,
                incumbent_results,
            )

            # A complete feasible recourse evaluation gives a valid lower
            # bound for this maximization problem.
            if LB_new > LB:
                LB = LB_new
                planning_sol_best = deepcopy(planning_sol)
                if save_plan_enabled:
                    save_plan(
                        incumbent_plan_path,
                        planning_sol_best.values,
                        objective=LB,
                    )
                # Shallow copy is enough: every iteration builds a fresh subop_sol
                # from newly unpickled worker results, which are not mutated
                # after the incumbent check
                subop_sol_best = dict(incumbent_results)

        # ---------------------------------------------------------
        # Complete P&J-style feasibility restoration
        # ---------------------------------------------------------

        if use_pj_initialization and not pj_initialization_complete:

            all_subproblems_feasible = (
                set(subop_sol) == set(worker_keys)
                and all(
                    result["feasible"]
                    for result in subop_sol.values()
                )
            )

            if all_subproblems_feasible:

                # Every subproblem must have valid optimality-cut data
                # before the full theta-dependent objective is restored.
                for key, result in subop_sol.items():

                    theta_coeff = float(
                        result.get("theta_coeff", 1.0)
                    )

                    if not math.isfinite(theta_coeff) or theta_coeff <= 1e-12:
                        raise RuntimeError(
                            "Cannot restore the Benders master objective: "
                            f"subproblem '{key}' returned an invalid "
                            f"theta coefficient ({theta_coeff})."
                        )

                    if (
                        result.get("continuous_lambda") is None
                        or result.get("continuous_point") is None
                    ):
                        raise RuntimeError(
                            "Cannot restore the Benders master objective: "
                            f"subproblem '{key}' has no valid linking "
                            "dual information for its optimality cut."
                        )

                logger.info(
                    "P&J initialization: all operational subproblems are "
                    "feasible and have valid optimality-cut data. "
                    "Restoring the full Benders master objective."
                )

                planning_problem.MasterObjective.set_value(
                    original_master_objective_expr
                )

                pj_initialization_complete = True

            else:
                logger.info(
                    "P&J initialization: at least one operational subproblem "
                    "is infeasible. Continuing feasibility restoration."
                )
        
        # ---------------------------------------------------------
        # Resolve master
        # ---------------------------------------------------------

        if evaluating_seed:
            if djc_seeds:
                planning_sol = djc_seeds.pop(0)
                continue
            evaluating_seed = False

        unst_planning_sol, UB_new, planning_results = solve_planning_problem(
            planning_problem,
            planning_variable_names,
            optimiser,
            required_variables=required_planning_variable_names,
        )

        # Only the full Benders master objective provides a valid upper bound.
        if pj_initialization_complete:
            UB = min(UB, UB_new)

        # ---------------------------------------------------------
        # Calculate Convergence
        # ---------------------------------------------------------
        # Try this fix if there are no planning variables. I think it should lead to the same thing.
        converged, gap, absolute_gap = _convergence_gaps(
            UB, LB, conv_tol, abs_gap_tol
        )
        if LB > UB:
            logger.warning(
                "LB exceeds UB: LB=%.6f, UB=%.6f",
                LB,
                UB,
            )

        # ---------------------------------------------------------
        # Validate artificial caps before accepting convergence
        # ---------------------------------------------------------
        cap_limited = False
        if converged and pj_initialization_complete and artificial_cap_count(planning_problem):
            uncapped_ub, reason = _uncapped_master_upper_bound(
                planning_problem, optimiser
            )
            if uncapped_ub is None:
                logger.warning("Cannot certify the uncapped master: %s.", reason)
                UB = math.inf
                cap_limited = True
            else:
                UB = uncapped_ub
                converged, gap, absolute_gap = _convergence_gaps(
                    UB, LB, conv_tol, abs_gap_tol
                )
                cap_limited = not converged
                if cap_limited:
                    logger.warning(
                        "The uncapped master bound %.12g does not meet the "
                        "requested gap; the capped solution is not certified.",
                        UB,
                    )
            if cap_limited:
                converged, gap, absolute_gap = _convergence_gaps(
                    UB, LB, conv_tol, abs_gap_tol
                )

        LB_hist.append(LB)
        UB_hist.append(UB)
        gap_hist.append(gap)
        cpu_time.append(time.time() - solver_start)

        master_objective = pyo.value(planning_problem.MasterObjective)
        operational_cost = sum(
            sp["op_cost"] for sp in subop_sol.values()
        )
        npv = pyo.value(planning_problem.NPV.expr)

        print_convergence_graph(
            LB_hist,
            UB_hist,
            gap_hist,
            operational_cost=operational_cost,
            master_objective=master_objective,
            npv=npv,
            absolute_gap=absolute_gap,
            absolute_gap_tolerance=abs_gap_tol,
        )

        # ---------------------------------------------------------
        # Termination Condition
        # ---------------------------------------------------------

        if cap_limited:
            term_status = "CAP_LIMIT"
            break
        if converged:

            if (
                    master_discrete_method == "pj_relax"
                    and not master_integrality_restored
            ):

                # P&J is two-stage: once the relaxed master gap closes,
                # restore investment integrality and restart the loop so
                # workers evaluate that integer plan and add state cuts.

                logger.info(
                    "P&J relaxed master has converged. "
                    "Restoring integer and binary investment variables."
                )

                fractional = [
                    (v.name, v.value)
                    for v in integer_vars + binary_vars
                    if v.value is not None
                    and abs(v.value - round(v.value)) > 1e-6
                ]
                logger.info(
                    "P&J relaxed incumbent has %d fractional discrete "
                    "variable(s): %s",
                    len(fractional),
                    fractional[:10],
                )
                for v, domain, lower, upper in original_discrete_domains:
                    v.domain = domain
                    v.setlb(lower)
                    v.setub(upper)

                # The relaxed-phase incumbent belongs to a different
                # feasible region and is not an LB for the integer model.
                LB = -math.inf
                planning_sol_best = None
                subop_sol_best = None
                LB_hist[-1] = LB
                gap_hist[-1] = math.inf

                if hasattr(
                        planning_problem,
                        "_benders_variable_bounds"
                ):
                    planning_problem._benders_variable_bounds.clear()

                planning_sol, UB, planning_results = solve_planning_problem(
                    planning_problem,
                    planning_variable_names,
                    optimiser,
                    required_variables=required_planning_variable_names,
                )

                master_integrality_restored = True

                continue

            else:

                term_status = "OPTIMAL"
                break

        elif (
            master_integrality_restored
            or master_discrete_method != "pj_relax"
        ) and _gap_stalled(gap_hist, setup.get("StallIter", 20),
                           setup.get("StallGap", 1e-6)):
            logger.warning(
                "Benders gap stalled at %.3e (below StallGap) for %d "
                "iterations; this is numerical noise floor, stopping.",
                gap, setup.get("StallIter", 20),
            )
            term_status = "STALLED"
            break
        elif cpu_time[-1] >= max_cpu:
            term_status = "TIMELIMIT"
            break

        elif k == max_iter + n_seeds:
            term_status = "MAXITER"
            break

        elif UB == math.inf:
            planning_sol = deepcopy(unst_planning_sol)

        else:

            # The level-set bound UB - gamma (UB - LB) is meaningless (and the
            # level-set master unbounded) while LB is still -inf, i.e. before
            # any violation-free plan has been evaluated.
            use_level_set = (
                    gamma != 0
                    and LB is not None
                    and UB is not None
                    and math.isfinite(LB)
                    and math.isfinite(UB)
                    and UB > LB
            )

            # Near the noise floor the stabilised point stops improving the
            # incumbent; alternate with the plain master optimum (always valid).
            if (use_level_set and len(gap_hist) > 6 and gap < 1e-3
                    and gap_hist[-1] > 0.5 * gap_hist[-6]
                    and len(gap_hist) % 2 == 0):
                use_level_set = False

            if use_level_set:
                if stab_dynamic and k >= 1:
                    gamma = update_stab_param(
                        gamma,
                        UB_hist[-1],
                        LB_hist[-1],
                        UB_hist[-2],
                        LB_hist[-2],
                    )

                planning_sol = solve_int_level_set_problem(
                    planning_problem,
                    planning_variable_names,
                    # Stabilize from the point just evaluated by recourse;
                    # centering on the new master optimum would make its
                    # L1/L2 deviation objective zero at that same optimum.
                    planning_sol,
                    LB,
                    UB,
                    gamma,
                    optimiser,
                    stabilization_method=stabilization_method,
                    stabilization_variables=stabilization_variables,
                    stabilization_weights=None,
                    master_discrete_method=master_discrete_method,
                    fallback_planning_sol=unst_planning_sol,
                    required_variables=required_planning_variable_names,
                )

            else:
                previous_plan = planning_sol
                planning_sol = deepcopy(unst_planning_sol)
                # No violation-free plan yet: a box around the best evaluated
                # plan replaces the (unavailable) level set. 0 disables it.
                trust_radius = float(
                    os.getenv("GRIDPATH_BENDERS_TRUST_RADIUS", "0.5")
                )
                if (
                    trust_radius > 0
                    and gamma != 0
                    and (LB is None or not math.isfinite(LB))
                    and previous_plan is not None
                ):
                    # Feasibility-phase progress: total restoration slack of
                    # the infeasible subproblems (the cost of the feasible ones
                    # is not comparable with it).
                    infeasible_slacks = [
                        float(result.get(
                            "restoration_slack",
                            result.get("cut_cost", result["op_cost"]),
                        ))
                        for result in subop_sol.values()
                        if not result.get("feasible", True)
                    ]
                    elastic_violations = [
                        float(result.get("elastic_violation") or 0.0)
                        for result in subop_sol.values()
                    ]
                    # Same quantity that gates LB: restoration slack of the
                    # infeasible subproblems plus the weighted elastic
                    # violation of the feasible ones.
                    measure = sum(infeasible_slacks) + sum(elastic_violations)
                    if trust_state["radius"] is None:
                        trust_state["radius"] = trust_radius
                    if trust_state.get("step") is None:
                        trust_state["step"] = float(
                            os.getenv("GRIDPATH_BENDERS_INOUT_STEP", "0.5")
                        )
                    if measure < trust_state["best"]:
                        # Serious step: recentre on this plan and grow the box.
                        trust_state["best"] = measure
                        trust_state["center"] = previous_plan
                        trust_state["radius"] = min(
                            trust_state["radius"] * 1.5, 4.0 * trust_radius
                        )
                        trust_state["step"] = min(1.0, trust_state["step"] * 1.5)
                    else:
                        # Null step: keep the best centre, shrink the box (not
                        # below 20 % of the setting: a very thin box made the
                        # interior-point master stall).
                        trust_state["radius"] = max(
                            trust_state["radius"] * 0.7, 0.2 * trust_radius
                        )
                        trust_state["step"] = max(0.1, trust_state["step"] * 0.7)
                    stabilization_mode = os.getenv(
                        "GRIDPATH_BENDERS_STABILIZATION", "project"
                    ).lower()
                    inout = stabilization_mode != "box"
                    print(
                        "Feasibility phase: {} infeasible subproblem(s), "
                        "{} with elastic violation (total {:.6g}, max {:.6g}), "
                        "measure {:.6g} (best {:.6g}); {}.".format(
                            len(infeasible_slacks),
                            sum(1 for v in elastic_violations if v > 1e-6),
                            sum(elastic_violations),
                            max(elastic_violations, default=0.0),
                            measure, trust_state["best"],
                            stabilization_mode + (
                                " step {:.3g}".format(trust_state["step"])
                                if stabilization_mode == "inout" else ""
                            ) if inout else
                            "trust radius {:.3g}".format(trust_state["radius"]),
                        )
                    )
                    projected_sol = None
                    if stabilization_mode == "project":
                        # Closest point (weighted L1) of the master's feasible
                        # set, cuts included, to the best evaluated plan. The
                        # segment towards the master optimum left the cuts'
                        # region and raised the violation 100-fold at a 10 %
                        # step; the projection moves only as far as the cuts
                        # require.
                        centre_targets = {
                            name: float(trust_state["center"].values[name])
                            for name in seen_continuous
                            if name in trust_state["center"].values
                            and math.isfinite(
                                float(trust_state["center"].values[name]))
                            and planning_problem.find_component(name) is not None
                            and not planning_problem.find_component(name).fixed
                        }
                        with _simplex_master(optimiser):
                            projected, projection_note = project_onto_master(
                                planning_problem, optimiser, centre_targets,
                            )
                        if projected:
                            projected_sol = process_planning_sol(
                                planning_problem,
                                planning_variable_names,
                                required_variables=required_planning_variable_names,
                            )
                            print("Projected the best plan onto the master "
                                  "(%s)." % projection_note)
                        else:
                            logger.warning(
                                "Projection of the best plan failed (%s); "
                                "using an in-out step.", projection_note,
                            )
                    if projected_sol is not None:
                        planning_sol = projected_sol
                    elif inout:
                        # In-out stabilisation: the next plan lies on the
                        # segment from the best evaluated plan to the master
                        # optimum. Both end points satisfy every master row and
                        # bound, so the point does too; a box around the centre
                        # was infeasible at every radius (zero-valued
                        # capacities and new cuts conflict with it).
                        planning_sol = _damped_step(
                            trust_state["center"], planning_sol,
                            stabilization_variables, trust_state["step"],
                            note="In-out stabilisation",
                        )
                    else:
                        planning_sol = _solve_trust_region_master(
                            planning_problem,
                            planning_variable_names,
                            stabilization_variables,
                            trust_state["center"],
                            trust_state["radius"],
                            optimiser,
                            planning_sol,
                            required_planning_variable_names,
                        )

        planning_sol_hist.append(
            [   
                planning_sol.values.get(name, math.nan)
                for name in planning_variable_names
            ]
        )

    # ---------------------------------------------------------------------
    # Final-solution export: each worker solves its subproblem at the
    # incumbent investment decisions and writes its own results. This is done
    # in the workers because they hold the (large) operational instances.
    # ---------------------------------------------------------------------
    final_export_status = {}
    if master_discrete_method == "pj_relax" and not master_integrality_restored:
        # A relaxed-phase point is useful for driving restoration, but is not
        # an incumbent of the original mixed-integer model.
        planning_sol_best = None
        subop_sol_best = None
        LB = -math.inf
        LB_hist[-1] = LB
        gap_hist[-1] = math.inf
    print(
        "Benders terminated: status={} after {} master solve(s), "
        "elapsed {:.0f} s, relative gap {:.3e}, LB {:.6g}, UB {:.6g}.".format(
            term_status, len(LB_hist) - 1, time.time() - solver_start,
            gap_hist[-1] if gap_hist else math.nan, LB, UB,
        )
    )
    if workers_terminated:
        logger.warning("Skipping final export because Benders workers timed out.")
    elif getattr(parsed_arguments, "benders_skip_final_export", False):
        pass
    elif planning_sol_best is None:
        logger.warning(
            "No fully feasible incumbent; skipping final subproblem export."
        )
    else:
        print("Exporting final subproblem results...")
        final_export_status = _dispatch_window(
            worker_keys,
            lambda key: {
                "command": "EXPORT_FINAL",
                "planning_sol": _light_planning_sol(
                    planning_sol_best, linking_variables_sub[key]
                ),
            },
            worker_batch_size,
            input_queues,
            output_queues,
            workers,
        )
        for result_key, status in final_export_status.items():
            if status.get("status") == "ERROR":
                logger.error(
                    "Final export failed for %s: %s", result_key, status["error"]
                )

    # Stop all workers
    if not workers_terminated:
        for key in workers:
            input_queues[key].put("STOP")
        for key in workers:
            workers[key].join()

    if planning_sol_best is not None and subop_sol_best is not None:
        for name, incumbent_value in planning_sol_best.values.items():
            var = planning_problem.find_component(name)
            if var is not None:
                var.set_value(incumbent_value, skip_validation=True)

        for subproblem_key, result in subop_sol_best.items():
            if result.get("feasible", False):
                planning_problem.vTHETA[subproblem_key].set_value(
                    result["op_cost"] / BENDERS_THETA_SCALE
                )

        planning_problem._benders_best_feasible_objective = LB
        planning_problem._benders_best_feasible_planning_cost = (
            planning_sol_best.planning_cost
        )
        planning_problem._benders_best_feasible_recourse_cost = sum(
            result["op_cost"]
            for result in subop_sol_best.values()
        )

    planning_results.solver.termination_condition = {
        "OPTIMAL": TerminationCondition.optimal,
        "TIMELIMIT": TerminationCondition.maxTimeLimit,
        "MAXITER": TerminationCondition.maxIterations,
        "STALLED": TerminationCondition.other,
        "CAP_LIMIT": TerminationCondition.other,
        "INTEGER_RECOURSE": TerminationCondition.other,
    }.get(
        term_status,
        planning_results.solver.termination_condition,
    )

    return BendersResult(
        planning_problem=planning_problem,
        planning_sol=planning_sol_best,
        subop_sol=subop_sol_best,
        LB_hist=LB_hist,
        UB_hist=UB_hist,
        gap_hist=gap_hist,
        termination_status=term_status,
        cpu_time=cpu_time,
        planning_sol_hist=planning_sol_hist,
        planning_results=planning_results,
        final_export_status=final_export_status,
    )


def add_benders_feasibility_cut(
    planning_problem,
    result_key,
    result,
    linking_variables_sub_by_type,
    planning_sol,
    master_discrete_method,
    master_integrality_restored,
    cut_id,
    benders_feasibility_states=None,
    native_state_cuts=False,
):
    """
    Register or add a Benders feasibility cut for an infeasible
    operational subproblem.

    P&J relaxed phase:
        Leave feasibility-cut generation to the ordinary relaxed
        Benders cut logic in the main iteration loop.

    Continuous-only subproblem:
        Add an ordinary continuous Benders feasibility cut.

    Discrete subproblem:
        Register a state-conditioned feasibility cut. This preserves
        dependence on continuous linking variables and avoids excluding
        a discrete assignment based on infeasibility at only one
        continuous allocation.

    Native MOSEK DJC:
        Register feasibility-state data for the native disjunction
        builder. Only binary discrete linking variables are supported.
    """

    # ---------------------------------------------------------
    # Only act on infeasible subproblems
    # ---------------------------------------------------------

    if result["feasible"]:
        return False

    # ---------------------------------------------------------
    # P&J relaxed phase
    # ---------------------------------------------------------

    if (
        master_discrete_method == "pj_relax"
        and not master_integrality_restored
    ):
        # The main loop adds the ordinary relaxed feasibility cut.
        return False

    # ---------------------------------------------------------
    # Identify linking-variable types
    # ---------------------------------------------------------

    if result_key not in linking_variables_sub_by_type:
        raise KeyError(
            f"No linking-variable metadata found for subproblem "
            f"'{result_key}'."
        )

    variable_types = (
        linking_variables_sub_by_type[result_key]
    )

    binary_vars = variable_types["binary"]
    integer_vars = variable_types["integer"]
    continuous_vars = variable_types["continuous"]

    # ---------------------------------------------------------
    # Validate restoration information
    # ---------------------------------------------------------

    if result.get("op_cost") is None:
        raise ValueError(
            f"Infeasible subproblem '{result_key}' returned no "
            "restoration objective value."
        )

    op_cost = float(result["op_cost"])

    if not math.isfinite(op_cost):
        raise ValueError(
            f"Infeasible subproblem '{result_key}' returned a "
            f"non-finite restoration objective: {op_cost}."
        )

    continuous_lambda = result.get("continuous_lambda")
    continuous_point = result.get("continuous_point")

    if continuous_lambda is None:
        raise ValueError(
            f"Infeasible subproblem '{result_key}' returned no "
            "continuous linking-variable duals."
        )

    if continuous_point is None:
        raise ValueError(
            f"Infeasible subproblem '{result_key}' returned no "
            "continuous linking-variable incumbent point."
        )

    # Ensure every continuous linking variable has a corresponding
    # dual and incumbent value.
    for name in continuous_vars:

        if name not in continuous_lambda:
            raise KeyError(
                f"Infeasible subproblem '{result_key}' has no "
                f"feasibility dual for continuous linking variable "
                f"'{name}'."
            )

        if name not in continuous_point:
            raise KeyError(
                f"Infeasible subproblem '{result_key}' has no "
                f"incumbent value for continuous linking variable "
                f"'{name}'."
            )

    # ---------------------------------------------------------
    # Continuous-only subproblem
    # ---------------------------------------------------------
    #
    # There is no discrete state to condition on. Add an ordinary
    # continuous feasibility cut instead of a combinatorial cut.
    #
    # This also handles a continuous-only subproblem when another
    # subproblem in the overall model has discrete linking variables.
    # ---------------------------------------------------------

    if not binary_vars and not integer_vars:

        add_relaxed_benders_cut(
            planning_problem=planning_problem,
            subproblem_key=result_key,
            linking_vars=continuous_vars,
            benders_lambda=continuous_lambda,
            benders_point=continuous_point,
            op_cost=op_cost,
            theta_coeff=0.0,
        )

        return True

    else:
        if result["feasible"]:
            add_relaxed_benders_cut(
                planning_problem=planning_problem,
                subproblem_key=result_key,
                linking_vars=result["continuous_lambda"].keys(),
                benders_lambda=result["continuous_lambda"],
                benders_point=result["continuous_point"],
                op_cost=result["op_cost"],
                theta_coeff=result.get("theta_coeff", 1.0),
            )

        # Infeasible subproblems with discrete linking variables
        # are handled by add_benders_feasibility_cut() above.
    # ---------------------------------------------------------
    # Native MOSEK DJC restrictions
    # ---------------------------------------------------------

    use_native_state_cuts = (
        master_discrete_method == "djc"
        or (
            master_discrete_method == "pj_relax"
            and master_integrality_restored
            and native_state_cuts
        )
    )

    if use_native_state_cuts and integer_vars:
        raise NotImplementedError(
            "Native MOSEK Benders feasibility DJCs currently "
            "support binary linking variables only. Integer "
            f"linking variables were found for '{result_key}': "
            f"{integer_vars}"
        )

    # ---------------------------------------------------------
    # Obtain the discrete state
    # ---------------------------------------------------------

    discrete_state = result.get(
        "master_discrete_state"
    )

    if discrete_state is None:
        raise ValueError(
            f"Infeasible subproblem '{result_key}' returned no "
            "master_discrete_state. A state-conditioned feasibility "
            "cut cannot be constructed."
        )

    # Validate that the state contains the expected variable types.
    if "binary" not in discrete_state:
        raise KeyError(
            f"Discrete state for '{result_key}' has no 'binary' entry."
        )

    if "integer" not in discrete_state:
        raise KeyError(
            f"Discrete state for '{result_key}' has no 'integer' entry."
        )

    # ---------------------------------------------------------
    # Register the feasibility state
    # ---------------------------------------------------------
    #
    # The actual cut is added later by
    # update_planning_problem_multi_cuts().
    #
    # theta_coeff=0 makes this a feasibility cut rather than an
    # optimality cut.
    # ---------------------------------------------------------

    if benders_feasibility_states is None:
        raise RuntimeError(
            "Feasibility-state storage was not initialized for "
            f"subproblem '{result_key}'."
        )

    benders_feasibility_states.setdefault(
        result_key,
        [],
    ).append(
        {
            "master_discrete_state": discrete_state,
            "continuous_lambda": dict(continuous_lambda),
            "continuous_point": dict(continuous_point),
            "op_cost": op_cost,
            "theta_coeff": 0.0,
        }
    )

    return True

def add_combinatorial_feasibility_cut(
    planning_problem,
    binary_linking_vars,
    integer_linking_vars,
    planning_sol,
    cut_id,
):
    """
    Add a combinatorial no-good feasibility cut that excludes
    the current discrete linking-variable assignment.

    The cut is:

        sum(binary mismatches)
        + sum(integer mismatches)
        >= 1

    Binary variables use their incumbent value directly.

    Integer variables use auxiliary binary variables indicating
    whether the integer variable is strictly below or strictly
    above its incumbent value.

    This cut is valid when the current discrete assignment is
    known to produce an infeasible operational subproblem.
    """

    # ---------------------------------------------------------
    # Create a unique Block for this feasibility cut.
    # ---------------------------------------------------------

    block_name = (
        f"BendersFeasibilityBlock_{cut_id}"
    )

    if hasattr(planning_problem, block_name):
        raise RuntimeError(
            f"Benders feasibility block '{block_name}' "
            f"already exists."
        )

    block = pyo.Block()

    planning_problem.add_component(
        block_name,
        block,
    )

    # ---------------------------------------------------------
    # Store mismatch expressions.
    # ---------------------------------------------------------

    mismatch_terms = []

    # ---------------------------------------------------------
    # Binary linking variables
    # ---------------------------------------------------------

    for name in binary_linking_vars:

        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Could not find binary linking variable "
                f"'{name}' in the planning problem."
            )

        if name not in planning_sol.values:
            raise KeyError(
                f"Binary linking variable '{name}' is missing "
                f"from the planning solution."
            )

        xbar = float(
            planning_sol.values[name]
        )

        # Binary variables should be 0 or 1.
        if abs(xbar) < 1e-8:
            xbar = 0.0
        elif abs(xbar - 1.0) < 1e-8:
            xbar = 1.0
        else:
            raise ValueError(
                f"Binary linking variable '{name}' has "
                f"non-binary incumbent value {xbar}."
            )

        if xbar == 1.0:
            # Mismatch occurs when x = 0.
            mismatch_terms.append(
                1.0 - var
            )

        else:
            # Mismatch occurs when x = 1.
            mismatch_terms.append(
                var
            )

    # ---------------------------------------------------------
    # Integer linking variables
    # ---------------------------------------------------------

    integer_mismatch_vars = {}

    for name in integer_linking_vars:

        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Could not find integer linking variable "
                f"'{name}' in the planning problem."
            )

        if name not in planning_sol.values:
            raise KeyError(
                f"Integer linking variable '{name}' is missing "
                f"from the planning solution."
            )

        xbar = float(
            planning_sol.values[name]
        )

        # The incumbent must be integral because this function
        # is only called in the discrete phase.
        xbar_int = int(round(xbar))

        if abs(xbar - xbar_int) > 1e-8:
            raise ValueError(
                f"Integer linking variable '{name}' has "
                f"non-integer incumbent value {xbar}."
            )

        # -----------------------------------------------------
        # Integer variable bounds are required.
        # -----------------------------------------------------

        if var.lb is None or var.ub is None:
            raise ValueError(
                f"Integer linking variable '{name}' must have "
                f"finite lower and upper bounds to construct "
                f"a combinatorial feasibility cut."
            )

        lb = int(round(float(var.lb)))
        ub = int(round(float(var.ub)))

        if xbar_int < lb or xbar_int > ub:
            raise ValueError(
                f"Incumbent value {xbar_int} for integer "
                f"variable '{name}' lies outside its bounds "
                f"[{lb}, {ub}]."
            )

        # -----------------------------------------------------
        # Below / above mismatch indicators
        # -----------------------------------------------------

        below_name = (
            f"integer_below_{len(integer_mismatch_vars)}"
        )

        above_name = (
            f"integer_above_{len(integer_mismatch_vars)}"
        )

        below = pyo.Var(
            domain=pyo.Binary
        )

        above = pyo.Var(
            domain=pyo.Binary
        )

        setattr(
            block,
            below_name,
            below,
        )

        setattr(
            block,
            above_name,
            above,
        )

        integer_mismatch_vars[name] = (
            below,
            above,
        )

        # -----------------------------------------------------
        # below = 1  => x <= xbar - 1
        # below = 0  => x >= xbar
        # -----------------------------------------------------

        M_below = xbar_int - lb
        M_not_below = ub - xbar_int + 1

        block.add_component(
            f"{below_name}_lower",
            pyo.Constraint(
                expr=(
                    var
                    >=
                    xbar_int
                    - M_below * below
                )
            )
        )

        block.add_component(
            f"{below_name}_upper",
            pyo.Constraint(
                expr=(
                    var
                    <=
                    xbar_int - 1
                    + M_not_below * (1 - below)
                )
            )
        )

        # -----------------------------------------------------
        # above = 1  => x >= xbar + 1
        # above = 0  => x <= xbar
        # -----------------------------------------------------

        M_above = ub - xbar_int
        M_not_above = xbar_int - lb + 1

        block.add_component(
            f"{above_name}_upper",
            pyo.Constraint(
                expr=(
                    var
                    <=
                    xbar_int
                    + M_above * above
                )
            )
        )

        block.add_component(
            f"{above_name}_lower",
            pyo.Constraint(
                expr=(
                    var
                    >=
                    xbar_int + 1
                    - M_not_above * (1 - above)
                )
            )
        )

        # If x is different from xbar, one of these will be 1.
        mismatch_terms.append(
            below + above
        )

    # ---------------------------------------------------------
    # Make sure there is something to exclude.
    # ---------------------------------------------------------

    if not mismatch_terms:
        return False

    # ---------------------------------------------------------
    # No-good cut
    # ---------------------------------------------------------
    #
    # At least one discrete linking variable must differ from
    # the infeasible incumbent pattern.
    #

    feasibility_cut = sum(
        mismatch_terms
    ) >= 1

    # ---------------------------------------------------------
    # Also register the cut in the global feasibility list.
    # ---------------------------------------------------------

    planning_problem.BendersFeasibilityCuts.add(
        feasibility_cut
    )

    return True

def register_benders_state(
    benders_states,
    subproblem_key,
    result,
):
    """
    Register a Benders state for a discrete-state cut.

    This function should only be called when the master is operating
    with its discrete linking variables in their original domains.
    """

    if not result.get("feasible", False):
        return

    op_cost = result.get("op_cost")
    theta_coeff = result.get("theta_coeff", 1.0)

    if op_cost is None:
        raise ValueError(
            f"Feasible subproblem '{subproblem_key}' returned no "
            "net operational cost."
        )

    theta_coeff = float(theta_coeff)

    if abs(theta_coeff) <= 1e-12:
        raise ValueError(
            f"Feasible subproblem '{subproblem_key}' returned "
            f"theta_coeff={theta_coeff}. A feasible recourse cut "
            "requires a non-zero theta coefficient."
        )

    continuous_lambda = result.get("continuous_lambda")
    continuous_point = result.get("continuous_point")
    master_discrete_state = result.get(
        "master_discrete_state"
    )

    if master_discrete_state is None:
        raise ValueError(
            f"Missing master discrete state for "
            f"subproblem '{subproblem_key}'."
        )

    if continuous_lambda is None:
        raise ValueError(
            f"Subproblem '{subproblem_key}' returned no "
            "continuous_lambda."
        )

    if continuous_point is None:
        raise ValueError(
            f"Subproblem '{subproblem_key}' returned no "
            "continuous_point."
        )

    if master_discrete_state is None:
        raise ValueError(
            f"Missing master discrete state for "
            f"subproblem '{subproblem_key}'."
        )

    state = {
        "op_cost": float(op_cost),
        "theta_coeff": theta_coeff,
        "continuous_lambda": dict(continuous_lambda),
        "continuous_point": dict(continuous_point),
        "master_discrete_state": master_discrete_state,
        "recourse_lower_bound": result.get(
            "recourse_lower_bound"
        ),
    }

    benders_states.setdefault(
        subproblem_key,
        []
    ).append(state)

def add_relaxed_benders_cut(
    planning_problem,
    subproblem_key,
    linking_vars,
    benders_lambda,
    benders_point,
    op_cost,
    theta_coeff=1.0,
):
    """
    Add a standard Benders optimality cut for the current relaxed
    linking-variable space.

    This is used during the P&J relaxed phase, where binary and integer
    linking variables have temporarily been relaxed to continuous domains.

    The cut is:

        theta_coeff * theta_w >=
            op_cost + sum(
                lambda_i * (x_i - xbar_i)
            )

    Equivalently:

        theta_coeff * theta_w
        - op_cost
        - sum(lambda_i * (x_i - xbar_i))
        >= 0
    """
    
    theta_coeff = float(theta_coeff)
    op_cost = float(op_cost)

    if not math.isfinite(theta_coeff) or theta_coeff < 0:
        raise ValueError(
            f"Invalid theta coefficient for subproblem "
            f"'{subproblem_key}': {theta_coeff}."
        )

    if not math.isfinite(op_cost):
        raise ValueError(
            f"Non-finite operational cost for subproblem "
            f"'{subproblem_key}': {op_cost}."
        )

    if theta_coeff > 1e-12:
        if benders_lambda is None or benders_point is None:
            raise ValueError(
                f"Subproblem '{subproblem_key}' cannot generate "
                "an optimality cut: missing duals or linking point."
            )

    theta = planning_problem.vTHETA[subproblem_key]

    cut_scale = (
        BENDERS_THETA_SCALE
        if abs(float(theta_coeff)) > 1e-12
        else 1.0
    )
    cut_expression = (
        theta_coeff * theta
        - float(op_cost) / cut_scale
    )

    for name in linking_vars:

        if name not in benders_lambda:
            raise KeyError(
                f"Missing Benders lambda coefficient for linking variable "
                f"'{name}' in subproblem '{subproblem_key}'."
            )

        if name not in benders_point:
            raise KeyError(
                f"Missing Benders incumbent point for linking variable "
                f"'{name}' in subproblem '{subproblem_key}'."
            )

        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Could not find planning variable '{name}' in the "
                f"planning problem."
            )

        lam = float(benders_lambda[name])
        xbar = float(benders_point[name])

        cut_expression -= (lam / cut_scale) * (var - xbar)

    planning_problem.BendersOptimalityCuts.add(
        cut_expression >= 0
    )


def update_planning_problem_multi_cuts(
    planning_problem,
    benders_states,
    benders_feasibility_states,
    linking_variables_sub_by_type,
    master_discrete_method,
    master_integrality_restored,
    recourse_lower_bounds,
    optimiser,
    native_djc=True,
):
    """
    Install newly generated discrete-state Benders optimality and
    feasibility cuts.

    P&J:
        Relaxed-phase cuts are added directly by the main iteration loop.
        After integrality is restored, add state-conditioned cuts.

    Linearized:
        Add state-conditioned cuts using explicit binary activation
        variables and valid Big-M values.

    DJC:
        Pass accumulated state data to the native MOSEK disjunction
        builder.

    Historical states are retained, but non-native cuts are installed
    only once. Cut counters are maintained on the planning model.
    """

    # ---------------------------------------------------------
    # Persistent cut bookkeeping
    # ---------------------------------------------------------

    if not hasattr(
        planning_problem,
        "_benders_state_cut_cursor",
    ):
        planning_problem._benders_state_cut_cursor = {}

    if not hasattr(
        planning_problem,
        "_benders_feasibility_cut_cursor",
    ):
        planning_problem._benders_feasibility_cut_cursor = {}

    # ---------------------------------------------------------
    # P&J
    # ---------------------------------------------------------

    if master_discrete_method == "pj_relax":

        # Relaxed-phase cuts are added directly in the main loop.
        if not master_integrality_restored:
            return

        # -----------------------------------------------------
        # Native MOSEK DJC implementation
        # -----------------------------------------------------

        if (
            native_djc
            and str(
                getattr(optimiser, "name", "")
            ).lower().startswith("mosek")
        ):

            for subproblem_key, variable_types in (
                linking_variables_sub_by_type.items()
            ):
                if variable_types["integer"]:
                    raise NotImplementedError(
                        "Native MOSEK P&J state cuts support binary "
                        "discrete linking variables only. Integer "
                        f"variables found for '{subproblem_key}': "
                        f"{variable_types['integer']}"
                    )

            native_subproblems = {
                key
                for key, variable_types
                in linking_variables_sub_by_type.items()
                if variable_types["binary"]
            }

            planning_problem._benders_native_djc_data = {
                "benders_states": {
                    key: states
                    for key, states in benders_states.items()
                    if key in native_subproblems
                },
                "benders_feasibility_states": {
                    key: states
                    for key, states in (
                        benders_feasibility_states.items()
                    )
                    if key in native_subproblems
                },
                "linking_variables_sub_by_type": (
                    linking_variables_sub_by_type
                ),
            }

            return

        # -----------------------------------------------------
        # Non-native P&J integer phase
        # -----------------------------------------------------

    elif master_discrete_method == "linearized":
        pass

    elif master_discrete_method == "djc":

        planning_problem._benders_native_djc_data = {
            "benders_states": benders_states,
            "benders_feasibility_states": (
                benders_feasibility_states
            ),
            "linking_variables_sub_by_type": (
                linking_variables_sub_by_type
            ),
        }

        return

    elif master_discrete_method == "none":
        return

    else:
        raise ValueError(
            f"Unknown BendersDiscreteMethod: "
            f"{master_discrete_method}"
        )

    # ---------------------------------------------------------
    # Non-native P&J / linearized state-conditioned cuts
    # ---------------------------------------------------------

    for subproblem_key, variable_types in (
        linking_variables_sub_by_type.items()
    ):

        continuous_vars = variable_types["continuous"]

        # =====================================================
        # 1. Optimality cuts
        # =====================================================

        states = benders_states.get(
            subproblem_key,
            [],
        )

        start = planning_problem._benders_state_cut_cursor.get(
            subproblem_key,
            0,
        )

        if start > len(states):
            raise RuntimeError(
                f"Optimality-cut cursor for '{subproblem_key}' "
                f"({start}) exceeds the number of registered states "
                f"({len(states)})."
            )

        for state in states[start:]:

            recourse_lower_bound = state.get(
                "recourse_lower_bound"
            )

            if recourse_lower_bound is None:
                recourse_lower_bound = (
                    recourse_lower_bounds[subproblem_key]
                )

            add_state_recourse_cut(
                planning_problem=planning_problem,
                subproblem_key=subproblem_key,
                discrete_state=state["master_discrete_state"],
                continuous_vars=continuous_vars,
                continuous_lambda=state["continuous_lambda"],
                continuous_point=state["continuous_point"],
                op_cost=state["op_cost"],
                theta_coeff=state["theta_coeff"],
                recourse_lower_bound=recourse_lower_bound,
                optimiser=optimiser,
            )

        # Advance only after all new cuts have been installed.
        planning_problem._benders_state_cut_cursor[
            subproblem_key
        ] = len(states)

        # =====================================================
        # 2. Feasibility cuts
        # =====================================================

        feasibility_states = benders_feasibility_states.get(
            subproblem_key,
            [],
        )

        feasibility_start = (
            planning_problem
            ._benders_feasibility_cut_cursor
            .get(subproblem_key, 0)
        )

        if feasibility_start > len(feasibility_states):
            raise RuntimeError(
                f"Feasibility-cut cursor for '{subproblem_key}' "
                f"({feasibility_start}) exceeds the number of "
                f"registered feasibility states "
                f"({len(feasibility_states)})."
            )

        for state in feasibility_states[feasibility_start:]:

            if state.get("master_discrete_state") is None:
                raise ValueError(
                    f"Feasibility state for '{subproblem_key}' "
                    "has no master_discrete_state."
                )

            add_state_recourse_cut(
                planning_problem=planning_problem,
                subproblem_key=subproblem_key,
                discrete_state=state["master_discrete_state"],
                continuous_vars=continuous_vars,
                continuous_lambda=state["continuous_lambda"],
                continuous_point=state["continuous_point"],
                op_cost=state["op_cost"],
                theta_coeff=0.0,
                # The theta term is absent from a feasibility cut.
                # A zero value is therefore sufficient here.
                recourse_lower_bound=0.0,
                optimiser=optimiser,
            )

        planning_problem._benders_feasibility_cut_cursor[
            subproblem_key
        ] = len(feasibility_states)


def add_state_recourse_cut(
    planning_problem,
    subproblem_key,
    discrete_state,
    continuous_vars,
    continuous_lambda,
    continuous_point,
    op_cost,
    theta_coeff,
    recourse_lower_bound,
    optimiser,
):
    """
    Add a discrete-state-conditioned Benders optimality or
    feasibility cut.

    For an optimality cut (theta_coeff != 0):

        theta_coeff * theta >=
            op_cost + lambda' * (x - xbar)

    For a feasibility cut (theta_coeff == 0):

            0 >= op_cost + lambda' * (x - xbar)

    The cut is active only when the master discrete variables match
    the discrete state at which the subproblem was solved.

    A Big-M activation variable relaxes the cut when the discrete
    state differs.
    """

    theta_coeff = float(theta_coeff)
    op_cost = float(op_cost)

    if not math.isfinite(op_cost):
        raise ValueError(
            f"Non-finite cut value for subproblem "
            f"'{subproblem_key}': {op_cost}"
        )

    if not math.isfinite(theta_coeff):
        raise ValueError(
            f"Non-finite theta coefficient for subproblem "
            f"'{subproblem_key}'."
        )

    # ---------------------------------------------------------
    # Persistent unique cut IDs
    # ---------------------------------------------------------

    if not hasattr(
        planning_problem,
        "_benders_state_cut_counter",
    ):
        planning_problem._benders_state_cut_counter = {}

    cut_id = planning_problem._benders_state_cut_counter.get(
        subproblem_key,
        0,
    )

    planning_problem._benders_state_cut_counter[
        subproblem_key
    ] = cut_id + 1

    block_name = (
        f"BendersDiscretePattern_{subproblem_key}_{cut_id}"
    )

    if hasattr(planning_problem, block_name):
        raise RuntimeError(
            f"Benders cut block '{block_name}' already exists."
        )

    block = pyo.Block()

    planning_problem.add_component(
        block_name,
        block,
    )

    # ---------------------------------------------------------
    # Create discrete-state mismatch indicators
    # ---------------------------------------------------------

    mismatch_vars = []

    # =========================================================
    # Binary linking variables
    # =========================================================

    for i, (name, target) in enumerate(
        discrete_state.get("binary", {}).items()
    ):

        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Binary linking variable '{name}' was not found "
                "in the planning problem."
            )

        target_float = float(target)
        target_int = int(round(target_float))

        if (
            target_int not in (0, 1)
            or abs(target_float - target_int) > 1e-8
        ):
            raise ValueError(
                f"Invalid binary target for '{name}': {target}."
            )

        mismatch = pyo.Var(
            domain=pyo.Binary
        )

        block.add_component(
            f"BinaryMismatch_{i}",
            mismatch,
        )

        if target_int == 1:
            block.add_component(
                f"BinaryMismatchConstraint_{i}",
                pyo.Constraint(
                    expr=mismatch == 1 - var
                ),
            )
        else:
            block.add_component(
                f"BinaryMismatchConstraint_{i}",
                pyo.Constraint(
                    expr=mismatch == var
                ),
            )

        mismatch_vars.append(mismatch)

    # =========================================================
    # General integer linking variables
    # =========================================================

    for i, (name, target) in enumerate(
        discrete_state.get("integer", {}).items()
    ):

        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Integer linking variable '{name}' was not found "
                "in the planning problem."
            )

        target_float = float(target)
        target_int = int(round(target_float))

        if abs(target_float - target_int) > 1e-8:
            raise ValueError(
                f"Integer state value for '{name}' is not integral: "
                f"{target}."
            )

        # IMPORTANT:
        # get_continuous_variable_bounds expects the Pyomo variable
        # object, not its string name.
        lb, ub = get_continuous_variable_bounds(
            planning_problem,
            var,
            optimiser,
        )

        if lb is None or ub is None:
            raise ValueError(
                f"Finite bounds are required for integer linking "
                f"variable '{name}'."
            )

        if (
            not math.isfinite(float(lb))
            or not math.isfinite(float(ub))
        ):
            raise ValueError(
                f"Non-finite bounds for integer linking variable "
                f"'{name}': [{lb}, {ub}]."
            )

        lb_float = float(lb)
        ub_float = float(ub)

        lb_int = int(round(lb_float))
        ub_int = int(round(ub_float))

        if (
            abs(lb_float - lb_int) > 1e-8
            or abs(ub_float - ub_int) > 1e-8
        ):
            raise ValueError(
                f"Integer linking variable '{name}' has non-integral "
                f"bounds [{lb}, {ub}]."
            )

        if target_int < lb_int or target_int > ub_int:
            raise ValueError(
                f"Incumbent integer value {target_int} for '{name}' "
                f"is outside bounds [{lb_int}, {ub_int}]."
            )

        # -----------------------------------------------------
        # below = 1 iff var <= target - 1
        # below = 0 iff var >= target
        # -----------------------------------------------------

        below = pyo.Var(
            domain=pyo.Binary
        )

        block.add_component(
            f"IntegerBelow_{i}",
            below,
        )

        M_below = target_int - lb_int
        M_not_below = ub_int - target_int + 1

        block.add_component(
            f"IntegerBelowLower_{i}",
            pyo.Constraint(
                expr=(
                    var
                    >= target_int - M_below * below
                )
            ),
        )

        block.add_component(
            f"IntegerBelowUpper_{i}",
            pyo.Constraint(
                expr=(
                    var
                    <= target_int - 1
                    + M_not_below * (1 - below)
                )
            ),
        )

        # -----------------------------------------------------
        # above = 1 iff var >= target + 1
        # above = 0 iff var <= target
        # -----------------------------------------------------

        above = pyo.Var(
            domain=pyo.Binary
        )

        block.add_component(
            f"IntegerAbove_{i}",
            above,
        )

        M_above = ub_int - target_int
        M_not_above = target_int - lb_int + 1

        block.add_component(
            f"IntegerAboveUpper_{i}",
            pyo.Constraint(
                expr=(
                    var
                    <= target_int + M_above * above
                )
            ),
        )

        block.add_component(
            f"IntegerAboveLower_{i}",
            pyo.Constraint(
                expr=(
                    var
                    >= target_int + 1
                    - M_not_above * (1 - above)
                )
            ),
        )

        # -----------------------------------------------------
        # Exact integer mismatch indicator
        # -----------------------------------------------------

        integer_mismatch = pyo.Var(
            domain=pyo.Binary
        )

        block.add_component(
            f"IntegerMismatch_{i}",
            integer_mismatch,
        )

        block.add_component(
            f"IntegerMismatchBelow_{i}",
            pyo.Constraint(
                expr=integer_mismatch >= below
            ),
        )

        block.add_component(
            f"IntegerMismatchAbove_{i}",
            pyo.Constraint(
                expr=integer_mismatch >= above
            ),
        )

        block.add_component(
            f"IntegerMismatchUpper_{i}",
            pyo.Constraint(
                expr=integer_mismatch <= below + above
            ),
        )

        mismatch_vars.append(integer_mismatch)

    # ---------------------------------------------------------
    # Global activation variable
    #
    # delta = 0 iff all discrete variables match.
    # delta = 1 iff at least one discrete variable differs.
    # ---------------------------------------------------------

    delta = pyo.Var(
        domain=pyo.Binary
    )

    block.delta = delta

    for i, mismatch in enumerate(mismatch_vars):
        block.add_component(
            f"DeltaLower_{i}",
            pyo.Constraint(
                expr=delta >= mismatch
            ),
        )

    if mismatch_vars:
        block.DeltaUpper = pyo.Constraint(
            expr=delta <= sum(mismatch_vars)
        )
    else:
        block.DeltaZero = pyo.Constraint(
            expr=delta == 0
        )

    # ---------------------------------------------------------
    # Construct the conditional Benders cut
    # ---------------------------------------------------------

    theta = planning_problem.vTHETA[subproblem_key]

    cut_scale = (
        BENDERS_THETA_SCALE
        if abs(theta_coeff) > 1e-12
        else 1.0
    )

    cut_expression = (
        theta_coeff * theta
        - op_cost / cut_scale
    )

    for name in continuous_vars:

        if name not in continuous_lambda:
            raise KeyError(
                f"Missing continuous lambda coefficient for "
                f"'{name}' in subproblem '{subproblem_key}'."
            )

        if name not in continuous_point:
            raise KeyError(
                f"Missing continuous incumbent point for "
                f"'{name}' in subproblem '{subproblem_key}'."
            )

        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Continuous linking variable '{name}' was not "
                "found in the planning problem."
            )

        lam = float(continuous_lambda[name])
        xbar = float(continuous_point[name])

        if not math.isfinite(lam) or not math.isfinite(xbar):
            raise ValueError(
                f"Non-finite dual or incumbent value for "
                f"'{name}' in subproblem '{subproblem_key}'."
            )

        cut_expression -= (
            lam / cut_scale
        ) * (var - xbar)

    # ---------------------------------------------------------
    # Calculate the Big-M needed to deactivate the cut
    # ---------------------------------------------------------

    if recourse_lower_bound is None:
        raise ValueError(
            f"No recourse lower bound supplied for subproblem "
            f"'{subproblem_key}'."
        )

    recourse_lower_bound = float(recourse_lower_bound)

    if not math.isfinite(recourse_lower_bound):
        raise ValueError(
            f"Non-finite recourse lower bound for subproblem "
            f"'{subproblem_key}': {recourse_lower_bound}."
        )

    M = calculate_benders_big_m(
        planning_problem=planning_problem,
        continuous_linking_vars=continuous_vars,
        continuous_lambda=continuous_lambda,
        continuous_point=continuous_point,
        op_cost=op_cost,
        recourse_lower_bound=recourse_lower_bound,
        optimiser=optimiser,
        theta_coeff=theta_coeff,
    )

    M /= cut_scale

    if not math.isfinite(M) or M < -1e-8:
        raise ValueError(
            f"Invalid Big-M value for subproblem '{subproblem_key}': "
            f"{M}."
        )

    M = max(0.0, M)

    block.BigM = pyo.Param(
        initialize=M,
        mutable=False,
    )

    block.ConditionalBendersCut = pyo.Constraint(
        expr=cut_expression + M * delta >= 0
    )

    return M

def calculate_benders_big_m(
    planning_problem,
    continuous_linking_vars,
    continuous_lambda,
    continuous_point,
    op_cost,
    recourse_lower_bound,
    optimiser,
    theta_coeff = 1.0
):
    """
    Calculate a valid Big-M for a state-conditioned Benders
    optimality cut.

    The conditional cut is

        theta - op_cost
        - lambda' (x - xbar)
        + M z >= 0

    where z=0 activates the cut and z=1 deactivates it.

    A valid M satisfies

        M >= op_cost
             + max_x lambda'(x-xbar)
             - theta_lower_bound.
    """

    dual_term_ub = continuous_dual_term_upper_bound(
        planning_problem=planning_problem,
        continuous_linking_vars=continuous_linking_vars,
        continuous_lambda=continuous_lambda,
        continuous_point=continuous_point,
        optimiser=optimiser,
    )

    M = (
        op_cost
        + dual_term_ub
        - float(theta_coeff) * float(recourse_lower_bound)
    )

    # Numerical protection.
    M = max(0.0, M)

    return M


def add_discrete_pattern_indicator(
    planning_problem,
    binary_linking_vars,
    integer_linking_vars,
    planning_sol,
    cut_id,
):
    """
    Create a binary indicator for the incumbent discrete pattern.

    delta = 0 is feasible only when all discrete linking
    variables equal their incumbent values.

    If any discrete linking variable differs from its incumbent,
    delta = 1 is required.
    """

    block = pyo.Block(concrete=True)

    block.delta = pyo.Var(
        domain=pyo.Binary
    )

    block.binary_pattern_constraints = pyo.ConstraintList()
    block.integer_pattern_constraints = pyo.ConstraintList()

    add_binary_pattern_constraints(
        block,
        planning_problem,
        binary_linking_vars,
        planning_sol,
    )

    add_integer_pattern_constraints(
        block,
        planning_problem,
        integer_linking_vars,
        planning_sol,
    )

    component_name = f"BendersDiscretePattern_{cut_id}"

    planning_problem.add_component(
        component_name,
        block,
    )

    return block

def compute_linking_variable_bounds(
    planning_problem,
    linking_vars,
    optimiser,
    allow_obbt=True,
    use_propagation=True,
    use_cache=True,
    cache_dir=None,
    bound_strategy="legacy",
    cap_factor=DEFAULT_CAP_FACTOR,
):
    """
    Return {name: (lb, ub)} for every continuous linking variable that
    exists in the planning problem.

    Bounds come from ``get_continuous_variable_bounds``: explicit Pyomo
    bounds, then GridPath capacity/potential constraints, then FBBT
    interval propagation (one pass, no solves, ``use_propagation``), then
    (optionally) OBBT on the master, and finally
    BENDERS_MASTER_VARIABLE_CAP as an assumed bound. Any variable that ends
    up with an assumed bound also gets that bound enforced in the master,
    so the bound used by the workers' recourse LP is valid at every master
    point.

    With ``use_cache`` the result is stored in ``cache_dir`` under a
    fingerprint of the master's variables and constraints and reused by
    later runs on an identical master (see linking_bounds.py).
    """

    from gridpath.benders.planning import BENDERS_MASTER_VARIABLE_CAP

    started = time.time()

    candidates = []
    for name in linking_vars:
        var = planning_problem.find_component(name)
        if var is None or var.is_binary() or var.is_integer():
            continue
        candidates.append((name, var))
    candidate_names = [name for name, _ in candidates]

    extras = {
        "allow_obbt": bool(allow_obbt),
        "use_propagation": bool(use_propagation),
        "variable_cap": BENDERS_MASTER_VARIABLE_CAP,
        "linking_vars": sorted(candidate_names),
        "bound_strategy": bound_strategy,
        "cap_factor": float(cap_factor),
    }
    scaled = bound_strategy == "scaled_caps"
    if scaled:
        # Scaled caps replace OBBT: no master solve is spent on bounds.
        allow_obbt = False

    # -----------------------------------------------------------------
    # On-disk cache
    # -----------------------------------------------------------------

    cache_path = None
    fingerprint = None

    if use_cache and cache_dir:
        payload = None
        try:
            fingerprint = bounds_fingerprint(planning_problem, extras)
            cache_path = bounds_cache_path(cache_dir, fingerprint)
            payload = load_bounds_cache(cache_path, fingerprint)
        except Exception as exc:
            logger.warning(
                "Bounds cache unavailable (%r); computing the bounds.", exc
            )
            cache_path = None

        if payload is not None:
            stored = payload.get("bounds", {})
            skipped_names = set(payload.get("skipped", []))
            if all(
                name in stored or name in skipped_names
                for name in candidate_names
            ):
                bounds = {
                    name: (float(stored[name][0]), float(stored[name][1]))
                    for name in candidate_names
                    if name in stored
                }
                planning_problem._benders_assumed_bounds = set(
                    payload.get("assumed", [])
                )
                _register_linking_bounds(planning_problem, candidates, bounds)
                _enforce_assumed_bounds(planning_problem, bounds)
                message = (
                    "Linking-variable bounds loaded from %s: %d variables "
                    "bounded (%d with an assumed cap), %d skipped; "
                    "%.1f s."
                )
                logger.info(
                    message,
                    cache_path,
                    len(bounds),
                    len(planning_problem._benders_assumed_bounds),
                    len(skipped_names),
                    time.time() - started,
                )
                print(message % (
                    cache_path,
                    len(bounds),
                    len(planning_problem._benders_assumed_bounds),
                    len(skipped_names),
                    time.time() - started,
                ))
                return bounds

    # Variables with no finite lower bound can never receive bounds (see
    # get_continuous_variable_bounds); leave them out of FBBT, the recession
    # test and OBBT, and report them once instead of once per variable.
    no_lower_bound = [
        name for name, var in candidates if get_variable_lower_bound(var) is None
    ]
    if no_lower_bound:
        skip_set = set(no_lower_bound)
        candidates = [(n, v) for n, v in candidates if n not in skip_set]
        signed_transfers = [
            name for name in no_lower_bound
            if is_signed_performance_standard_allocation(name)
        ]
        missing_physical_bounds = [
            name for name in no_lower_bound
            if not is_signed_performance_standard_allocation(name)
        ]
        if signed_transfers:
            logger.info(
                "%d signed performance-standard allocations retain free "
                "bounds; they transfer emissions budgets, not capacity. "
                "The recourse-bound LP relaxes their master coupling; actual "
                "trials impose the master allocation values.",
                len(signed_transfers),
            )
        if missing_physical_bounds:
            logger.warning(
                "%d linking variable(s) have no finite lower bound and get no "
                "recourse bounds (for example %s).",
                len(missing_physical_bounds),
                missing_physical_bounds[:3],
            )
        print(
            "Benders: %d signed performance-standard transfers left free; "
            "%d other linking variables lack lower bounds."
            % (len(signed_transfers), len(missing_physical_bounds))
        )

    # -----------------------------------------------------------------
    # FBBT for the variables the cheap tiers cannot bound
    # -----------------------------------------------------------------

    n_explicit = sum(1 for _, var in candidates if var.ub is not None)

    if use_propagation:
        unresolved = [
            var
            for _, var in candidates
            if var.ub is None
            and find_gridpath_capacity_upper_bound(planning_problem, var)
            is None
        ]
        if unresolved:
            planning_problem._benders_fbbt_ub = propagate_upper_bounds(
                planning_problem,
                unresolved,
            )
    else:
        unresolved = []

    n_fbbt = len(getattr(planning_problem, "_benders_fbbt_ub", {}))

    # Variables FBBT could not bound and that provably have no upper limit:
    # skip OBBT (one master solve each) and use the assumed cap directly.
    if allow_obbt:
        fbbt_done = getattr(planning_problem, "_benders_fbbt_ub", {})
        remaining = [
            var
            for _, var in candidates
            if var.ub is None
            and var.name not in fbbt_done
            and find_gridpath_capacity_upper_bound(planning_problem, var)
            is None
        ]
        planning_problem._benders_recession_vars = (
            find_free_recession_variables(planning_problem, remaining)
            if remaining
            else set()
        )

    # -----------------------------------------------------------------
    # Per-variable tiers (explicit, GridPath, FBBT, OBBT, assumed cap)
    # -----------------------------------------------------------------

    bounds = {}
    skipped = list(no_lower_bound)

    if scaled:
        planning_problem._benders_scaled_caps = _scaled_linking_caps(
            planning_problem, candidates, cap_factor
        )

    for name, var in candidates:
        try:
            bounds[name] = get_continuous_variable_bounds(
                planning_problem,
                var,
                optimiser,
                allow_obbt=allow_obbt,
            )
        except ValueError as exc:
            skipped.append(name)
            logger.warning("No linking-variable bounds for %s: %s", name, exc)

    # The capacity index is only needed while bounds are derived.
    planning_problem._benders_capacity_index = None
    planning_problem._benders_scaled_caps = None

    _enforce_assumed_bounds(planning_problem, bounds)
    assumed = getattr(planning_problem, "_benders_assumed_bounds", set())

    planning_problem._benders_persisted_bounds = {
        var.name: bounds[name]
        for name, var in candidates
        if name in bounds
    }

    message = (
        "Linking-variable bounds: %d variables bounded (%d explicit, "
        "%d by FBBT, %d with an assumed cap enforced in the master "
        "(%d of them recognised without OBBT), %d skipped); %.1f s."
    )
    n_recession = len(getattr(planning_problem, "_benders_recession_vars", ()))
    logger.info(
        message, len(bounds), n_explicit, n_fbbt, len(assumed), n_recession,
        len(skipped), time.time() - started,
    )
    print(message % (
        len(bounds), n_explicit, n_fbbt, len(assumed), n_recession,
        len(skipped), time.time() - started,
    ))

    if cache_path is not None and fingerprint is not None:
        try:
            save_bounds_cache(
                cache_path, fingerprint, bounds, assumed, skipped, extras
            )
            logger.info("Linking-variable bounds cached in %s.", cache_path)
        except Exception as exc:
            logger.warning(
                "Could not write the bounds cache %s (%r).", cache_path, exc
            )

    return bounds

def _scaled_linking_caps(planning_problem, candidates, cap_factor):
    """{name: cap} for linking variables no cheap tier can bound.

    The scale of a variable is the largest bound that explicit bounds,
    GridPath capacity constraints, earlier results or FBBT gave to any
    variable of its own family (see master_start.scaled_cap_references).
    """
    fbbt_ub = getattr(planning_problem, "_benders_fbbt_ub", {})
    persisted = getattr(planning_problem, "_benders_persisted_bounds", None) or {}

    resolved_ub = {}
    unresolved = []
    for name, var in candidates:
        if var.has_ub():
            resolved_ub[name] = float(pyo.value(var.ub))
            continue
        gp = find_gridpath_capacity_upper_bound(planning_problem, var)
        if gp is not None:
            resolved_ub[name] = float(gp)
        elif var.name in persisted:
            resolved_ub[name] = float(persisted[var.name][1])
        elif var.name in fbbt_ub:
            resolved_ub[name] = float(fbbt_ub[var.name])
        else:
            unresolved.append((name, var))

    family_ref = {}
    for name, ub in resolved_ub.items():
        if math.isfinite(ub) and abs(ub) <= MAX_REFERENCE_BOUND:
            fam = family_of(name)
            family_ref[fam] = max(family_ref.get(fam, 0.0), abs(ub))
    positive = [v for v in family_ref.values() if v > 0]
    global_ref = statistics.median(positive) if positive else None

    caps = {
        name: scaled_cap_value(name, family_ref, global_ref, cap_factor)
        for name, _ in unresolved
    }
    if caps:
        print(
            "Benders scaled caps: %d linking variable(s) get a cap of "
            "%g x their family bound (smallest %g, largest %g)."
            % (len(caps), cap_factor, min(caps.values()), max(caps.values()))
        )
    return caps


def _register_linking_bounds(planning_problem, candidates, bounds):
    """Make loaded bounds visible to get_continuous_variable_bounds."""
    if not hasattr(planning_problem, "_benders_variable_bounds"):
        planning_problem._benders_variable_bounds = {}
    persisted = {}
    for name, var in candidates:
        if name in bounds:
            persisted[var.name] = bounds[name]
            planning_problem._benders_variable_bounds[var.name] = bounds[name]
    planning_problem._benders_persisted_bounds = persisted

def _enforce_assumed_bounds(planning_problem, bounds):
    """Put assumed caps into the master so the recourse bound stays valid."""
    assumed = getattr(planning_problem, "_benders_assumed_bounds", set())

    for name in assumed:
        if name not in bounds:
            continue
        var = planning_problem.find_component(name)
        if var is not None and not var.has_ub():
            var.setub(bounds[name][1])
        if var is not None:
            register_artificial_cap(planning_problem, name, "ub", bounds[name][1])

def get_variable_lower_bound(var):
    """
    Return a finite lower bound from the variable bounds or domain.
    Return None if no finite lower bound is available.
    """

    lb = pyo.value(var.lb) if var.has_lb() else None

    if lb is not None:
        return float(lb)

    # Fall back to the domain's bounds (e.g. NonNegativeReals).
    try:
        domain_lb, _ = var.domain.bounds()
    except (AttributeError, TypeError):
        domain_lb = None

    if domain_lb is not None:
        domain_lb = float(pyo.value(domain_lb))

        if math.isfinite(domain_lb):
            return domain_lb

    return None

def get_continuous_variable_bounds(
    planning_problem,
    var,
    optimiser,
    allow_obbt=True,
):
    if not hasattr(
        planning_problem,
        "_benders_variable_bounds",
    ):
        planning_problem._benders_variable_bounds = {}

    cache = planning_problem._benders_variable_bounds

    if var.name in cache:
        return cache[var.name]

    lb = pyo.value(var.lb) if var.has_lb() else None
    ub = pyo.value(var.ub) if var.has_ub() else None

    # A variable without a finite lower bound is rejected at the end of every
    # route below ("No finite lower bound found"), whatever its upper bound.
    # Reject it first, so that no OBBT solve (one full master LP) is spent
    # on a bound that would be discarded.
    if lb is None and get_variable_lower_bound(var) is None:
        raise ValueError(
            f"No finite lower bound found for "
            f"continuous linking variable '{var.name}'."
        )

    # ---------------------------------------------------------
    # 1. Explicit Pyomo bounds
    # ---------------------------------------------------------

    if ub is not None:

        if lb is None:
            lb = get_variable_lower_bound(var)

        if lb is None:
            raise ValueError(
                f"No finite lower bound found for "
                f"continuous linking variable '{var.name}'."
            )

        cache[var.name] = (lb, ub)
        return lb, ub

    # ---------------------------------------------------------
    # 2. GridPath capacity/potential constraints
    # ---------------------------------------------------------

    gridpath_ub = find_gridpath_capacity_upper_bound(
        planning_problem,
        var,
    )

    if gridpath_ub is not None:

        if lb is None:
            lb = get_variable_lower_bound(var)

        if lb is None:
            raise ValueError(
                f"No finite lower bound found for "
                f"continuous linking variable '{var.name}'."
            )

        ub = float(gridpath_ub)

        cache[var.name] = (lb, ub)
        return lb, ub

    # ---------------------------------------------------------
    # 2b. Bounds already computed (or loaded from the on-disk cache) for
    #     this master, then FBBT interval propagation.  Neither needs a
    #     solver call.  The persisted bounds stay valid after the cache
    #     above is cleared, because cuts never remove a feasible master
    #     point.
    # ---------------------------------------------------------

    persisted = getattr(
        planning_problem, "_benders_persisted_bounds", None
    )
    if persisted and var.name in persisted:
        cache[var.name] = persisted[var.name]
        return cache[var.name]

    fbbt_ub = getattr(planning_problem, "_benders_fbbt_ub", {}).get(
        var.name
    )

    if fbbt_ub is not None:

        if lb is None:
            lb = get_variable_lower_bound(var)

        if lb is None:
            raise ValueError(
                f"No finite lower bound found for "
                f"continuous linking variable '{var.name}'."
            )

        cache[var.name] = (lb, float(fbbt_ub))
        return cache[var.name]

    # ---------------------------------------------------------
    # 3. OBBT fallback
    # ---------------------------------------------------------

    # A variable that provably can grow without limit (see
    # find_free_recession_variables) would make OBBT return "unbounded" after
    # a full master solve; take the assumed cap directly.
    ub = (
        obbt_upper_bound(
            planning_problem,
            var,
            optimiser,
        )
        if allow_obbt
        and var.name
        not in getattr(planning_problem, "_benders_recession_vars", ())
        else None
    )

    if ub is None:

        from gridpath.benders.planning import (
            BENDERS_MASTER_VARIABLE_CAP,
        )

        scaled_caps = getattr(planning_problem, "_benders_scaled_caps", None)
        if scaled_caps is not None and var.name in scaled_caps:
            # --benders_bound_strategy scaled_caps: sized from the variable's
            # own family; validated before the algorithm may stop.
            ub = scaled_caps[var.name]
        else:
            logger.warning(
                "Using assumed Benders upper bound %g for %s. "
                "This bound has not been independently verified.",
                BENDERS_MASTER_VARIABLE_CAP,
                var.name,
            )

            ub = BENDERS_MASTER_VARIABLE_CAP

        if not hasattr(
            planning_problem,
            "_benders_assumed_bounds",
        ):
            planning_problem._benders_assumed_bounds = set()

        planning_problem._benders_assumed_bounds.add(
            var.name
        )

    if lb is None:
        lb = get_variable_lower_bound(var)

    if lb is None:
        raise ValueError(
            f"No finite lower bound found for "
            f"continuous linking variable '{var.name}'."
        )

    cache[var.name] = (lb, ub)

    return lb, ub

def obbt_upper_bound(
    planning_problem,
    target_var,
    optimiser,
):
    """
    Compute an upper bound for target_var using OBBT.

    The current master objective is temporarily replaced with
    an objective maximizing target_var. Integer and binary
    variables are temporarily relaxed so that we can determine
    whether the continuous relaxation has a finite upper bound.
    The original objective and variable domains are restored
    afterward.
    """

    if target_var.fixed:
        return pyo.value(target_var)

    active_objectives = list(
        planning_problem.component_data_objects(
            pyo.Objective,
            active=True,
            descend_into=True,
        )
    )

    if len(active_objectives) != 1:
        raise RuntimeError(
            "OBBT expected exactly one active planning "
            f"objective, found {len(active_objectives)}."
        )

    objective = active_objectives[0]

    original_expr = objective.expr
    original_sense = objective.sense

    integer_vars = []

    try:

        # -----------------------------------------------------
        # Maximize the target variable.
        # -----------------------------------------------------

        objective.set_value(target_var)
        objective.sense = pyo.maximize

        # -----------------------------------------------------
        # Temporarily relax integer/binary variables.
        # -----------------------------------------------------

        for var in planning_problem.component_data_objects(
            pyo.Var,
            active=True,
            descend_into=True,
        ):
            if var.is_binary() or var.is_integer():

                original_domain, lower, upper = var.domain, var.lb, var.ub
                var.domain = pyo.Reals
                var.setlb(lower)
                var.setub(upper)
                integer_vars.append((var, original_domain, lower, upper))

        # -----------------------------------------------------
        # Solve relaxed OBBT problem.
        # -----------------------------------------------------

        results = optimiser.solve(
            planning_problem,
            tee=False,
        )

        termination = (
            results.solver.termination_condition
        )

        if termination != TerminationCondition.optimal:
            return None

        try:
            return max(
                float(pyo.value(target_var)),
                solver_maximization_upper_bound(results),
            )
        except (AttributeError, ValueError):
            logger.warning(
                "OBBT solver returned incomplete bounds for %s; "
                "using the configured fallback.", target_var.name,
            )
            return None

    finally:

        # -----------------------------------------------------
        # Restore original objective.
        # -----------------------------------------------------

        objective.set_value(original_expr)
        objective.sense = original_sense

        # -----------------------------------------------------
        # Restore original integer/binary domains.
        # -----------------------------------------------------

        for var, original_domain, lower, upper in integer_vars:
            var.domain = original_domain
            var.setlb(lower)
            var.setub(upper)

def _capacity_constraint_index(planning_problem):
    """
    {(id(var), constraint_name): [(constraint, linear repn), ...]} for the
    linear GridPath capacity / potential constraints.

    Built once and kept on the model.  Scanning every capacity constraint
    for every candidate variable repeats generate_standard_repn
    (variables x constraints) times; the index does it once per constraint.
    """
    index = getattr(planning_problem, "_benders_capacity_index", None)
    if index is not None:
        return index

    index = {}
    for constraint_name in CAPACITY_BOUND_CONSTRAINTS:
        component = planning_problem.find_component(constraint_name)
        if component is None:
            continue
        for constraint in component.values():
            if not constraint.active:
                continue
            repn = generate_standard_repn(constraint.body)
            if not repn.is_linear():
                continue
            seen = set()
            for var in repn.linear_vars:
                if id(var) in seen:
                    continue
                seen.add(id(var))
                index.setdefault((id(var), constraint_name), []).append(
                    (constraint, repn)
                )

    planning_problem._benders_capacity_index = index
    return index

def find_gridpath_capacity_upper_bound(
    planning_problem,
    target_var,
):
    """
    Search GridPath's capacity/potential constraints for a finite
    upper bound on target_var.

    Returns None if no valid bound can be identified.
    """

    best_ub = None

    index = _capacity_constraint_index(planning_problem)

    for constraint_name in CAPACITY_BOUND_CONSTRAINTS:

        for constraint, repn in index.get(
            (id(target_var), constraint_name), ()
        ):

            if not constraint.active:
                continue

            # Check whether target_var occurs in this constraint.
            target_indices = [
                i
                for i, var in enumerate(repn.linear_vars)
                if var is target_var
            ]

            if not target_indices:
                continue

            # ----------------------------------------------------
            # We only use constraints that provide an upper bound.
            # ----------------------------------------------------

            if not constraint.has_ub():
                continue

            # There should normally be one occurrence of a variable
            # in these capacity constraints.
            #
            # If it occurs multiple times, aggregate its coefficient.
            target_coef = sum(
                repn.linear_coefs[i]
                for i in target_indices
            )

            if target_coef <= 0:
                continue

            # ----------------------------------------------------
            # Calculate the contribution of all OTHER variables.
            #
            # For a safe bound, every other variable must have a
            # known lower bound because we're calculating:
            #
            #   a*x + sum(a_j*x_j) <= RHS
            #
            # so:
            #
            #   x <= (RHS - constant - min(other terms)) / a
            # ----------------------------------------------------

            other_term_lower_bound = (
                repn.constant if repn.constant is not None else 0.0
            )

            valid = True

            for i, other_var in enumerate(repn.linear_vars):

                if other_var is target_var:
                    continue

                coef = repn.linear_coefs[i]

                if coef >= 0:

                    other_lb = get_variable_lower_bound(other_var)

                    if other_lb is None:
                        valid = False
                        break

                    other_term_lower_bound += coef * other_lb

                else:

                    # For a negative coefficient, the minimum
                    # contribution requires an upper bound.
                    if other_var.has_ub():
                        other_ub = pyo.value(other_var.ub)
                    else:
                        valid = False
                        break

                    other_term_lower_bound += coef * other_ub

            if not valid:
                continue

            rhs = pyo.value(constraint.upper)

            candidate_ub = (
                rhs - other_term_lower_bound
            ) / target_coef

            if candidate_ub < 0:
                continue

            if best_ub is None or candidate_ub < best_ub:
                best_ub = candidate_ub

    return best_ub

def continuous_dual_term_upper_bound(
    planning_problem,
    continuous_linking_vars,
    continuous_lambda,
    continuous_point,
    optimiser,
):
    bound = 0.0

    for name in continuous_linking_vars:

        lam = continuous_lambda.get(name, 0.0)

        if abs(lam) < 1e-12:
            continue

        xbar = continuous_point[name]

        # Resolve the component name to the actual Pyomo Var
        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Could not find continuous linking variable "
                f"'{name}' in planning problem."
            )

        lb, ub = get_continuous_variable_bounds(
            planning_problem,
            var,
            optimiser,
        )

        if lam >= 0:
            bound += lam * (ub - xbar)
        else:
            bound += lam * (lb - xbar)

    return bound

def add_binary_pattern_constraints(
    block,
    planning_problem,
    binary_linking_vars,
    planning_sol,
):
    """
    delta = 0  => all binary linking variables equal
                 their incumbent values.

    delta = 1  => binary pattern constraint is relaxed.
    """

    for name in binary_linking_vars:

        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Binary linking variable '{name}' not found "
                "in planning problem."
            )

        incumbent = planning_sol.values[name]

        if abs(incumbent - 1) < 1e-6:
            block.binary_pattern_constraints.add(
                var >= 1 - block.delta
            )

        elif abs(incumbent) < 1e-6:
            block.binary_pattern_constraints.add(
                var <= block.delta
            )

        else:
            raise ValueError(
                f"Expected binary incumbent for '{name}', "
                f"got {incumbent}."
            )

def add_integer_pattern_constraints(
    block,
    planning_problem,
    integer_linking_vars,
    planning_sol,
):
    """
    delta = 0  => all integer linking variables equal
                 their incumbent values.

    delta = 1  => integer variables retain only their
                  original bounds.
    """

    for name in integer_linking_vars:

        var = planning_problem.find_component(name)

        if var is None:
            raise KeyError(
                f"Integer linking variable '{name}' not found "
                "in planning problem."
            )

        incumbent = planning_sol.values[name]

        lb = var.lb
        ub = var.ub

        if lb is None or ub is None:
            raise ValueError(
                f"Integer linking variable '{name}' must have "
                "finite bounds for combinatorial Benders cuts. "
                f"Current bounds: ({lb}, {ub})."
            )

        if incumbent < lb or incumbent > ub:
            raise ValueError(
                f"Incumbent value {incumbent} for '{name}' "
                f"is outside its bounds ({lb}, {ub})."
            )

        block.integer_pattern_constraints.add(
            var - incumbent
            <= (ub - incumbent) * block.delta
        )

        block.integer_pattern_constraints.add(
            incumbent - var
            <= (incumbent - lb) * block.delta
        )

def update_stab_param(gamma, UB, LB, UB_old, LB_old):

    r = (UB_old - UB) / (UB_old - (LB + gamma * (UB_old - LB)))

    ap = UB_old - UB
    pp = UB_old - (LB + gamma * (UB_old - LB))

    if ap >= 0 and pp >= 0:

        if r <= 0.2:
            gamma = 0.9 - 0.5 * (0.9 - gamma)

        elif r >= 0.8:
            gamma *= 0.5

    return gamma

def compute_incumbent_npv(planning_sol, subop_sol):

    if any(
        not sp["feasible"]
        for sp in subop_sol.values()
    ):
        return -math.inf

    if any(
        abs(sp.get("theta_coeff", 1.0)) < 1e-12
        for sp in subop_sol.values()
    ):
        raise RuntimeError(
            "Feasible subproblem has zero theta coefficient."
        )

    return (
        planning_sol.planning_cost
        - sum(
            sp["op_cost"]
            for sp in subop_sol.values()
        )
    )


def _ascii_plot(series, height, width, log_scale=False, title_fmt="{:>12.4g}"):
    """Render several (symbol, values) series as an ASCII scatter plot.

    The y-range is set from the final half of the finite data so early
    outliers do not squash the converged region; points outside the range are
    clipped to the border and drawn as '^' or 'v'.
    """
    def transform(v):
        if v is None or not math.isfinite(v):
            return None
        if log_scale:
            return math.log10(v) if v > 0 else None
        return v

    n = max(len(v) for _, v in series)
    tvals = [[transform(x) for x in vals] for _, vals in series]
    tail = [
        x for vals in tvals for x in vals[len(vals) // 2:] if x is not None
    ]
    if not tail:
        tail = [x for vals in tvals for x in vals if x is not None]
    if not tail:
        return None

    lo, hi = min(tail), max(tail)
    pad = (hi - lo) * 0.1 if hi > lo else max(abs(hi) * 0.05, 1.0)
    lo, hi = lo - pad, hi + pad

    grid = [[" "] * width for _ in range(height)]

    def col(i):
        return 0 if n <= 1 else int(round(i / (n - 1) * (width - 1)))

    for symbol, vals in zip([s for s, _ in series], tvals):
        for i, x in enumerate(vals):
            if x is None:
                continue
            if x > hi:
                row, mark = 0, "^"
            elif x < lo:
                row, mark = height - 1, "v"
            else:
                row = int(round((hi - x) / (hi - lo) * (height - 1)))
                mark = symbol
            c = col(i)
            # Where the series coincide, show '*'
            grid[row][c] = mark if grid[row][c] in (" ", mark) else "*"

    out = []
    for r in range(height):
        y = hi - r / max(height - 1, 1) * (hi - lo)
        label = f"1e{y:>6.1f}" if log_scale else title_fmt.format(y)
        out.append(f"{label:>12} |" + "".join(grid[r]))
    out.append(" " * 12 + " +" + "-" * width)
    return out


def print_convergence_graph(
    LB_hist,
    UB_hist,
    gap_hist,
    operational_cost=None,
    master_objective=None,
    npv=None,
    absolute_gap=None,
    absolute_gap_tolerance=None,
    width=None,
    height=None,
    history_window=None,
):
    """Print Benders progress and ASCII-only convergence plots."""
    import shutil

    if not LB_hist:
        return

    terminal_size = shutil.get_terminal_size(fallback=(100, 30))
    if width is None:
        width = max(20, min(80, terminal_size.columns - 20))
    if height is None:
        height = 12
    if history_window is None:
        history_window = width

    iteration = len(LB_hist) - 1
    current_lb = LB_hist[-1]
    current_ub = UB_hist[-1]
    current_gap = gap_hist[-1]
    rule = "=" * (width + 14)

    def fmt(x):
        if x == math.inf:
            return "inf"
        if x == -math.inf:
            return "-inf"
        return f"{x:,.6g}"

    print(rule)
    print(f" BENDERS CONVERGENCE - iteration {iteration}")
    print(rule)
    if master_objective is not None:
        print(f"   Master objective     : {fmt(master_objective)}")
    if operational_cost is not None:
        print(f"   Net operational cost : {fmt(operational_cost)}")
    if npv is not None:
        print(f"   Original model NPV   : {fmt(npv)}")
    print(f"   LB                   : {fmt(current_lb)}")
    print(f"   UB                   : {fmt(current_ub)}")
    print(
        "   Relative gap         : "
        + (f"{current_gap:.3e}" if math.isfinite(current_gap) else "inf")
    )
    if absolute_gap is not None:
        target = (
            f"  (target {absolute_gap_tolerance:,.0f})"
            if absolute_gap_tolerance is not None
            and math.isfinite(absolute_gap_tolerance)
            else ""
        )
        print(f"   Absolute gap         : {absolute_gap:,.2f}{target}")

    start = max(0, len(LB_hist) - history_window)
    x_label = (
        f"iterations {start} .. {iteration}"
        f"   (L = lower bound, U = upper bound, * = overlap,"
        f" ^/v = off-scale)"
    )

    print()
    print(" OBJECTIVE BOUNDS (y-range zoomed on the later iterations)")
    bounds = _ascii_plot(
        [("L", LB_hist[start:]), ("U", UB_hist[start:])], height, width
    )
    if bounds:
        print("\n".join(bounds))
        print(" " * 14 + x_label)

    print()
    print(" RELATIVE GAP (log10 scale)")
    if math.isfinite(current_gap) and current_gap == 0:
        print("   CONVERGED: LB = UB")
    else:
        gaps = _ascii_plot(
            [("o", gap_hist[start:])], height, width, log_scale=True
        )
        if gaps:
            print("\n".join(gaps))
            print(" " * 14 + f"iterations {start} .. {iteration}")
        else:
            print("   No positive finite gaps to plot.")

    print(rule)
