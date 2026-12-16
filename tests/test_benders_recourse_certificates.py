from types import SimpleNamespace

import pytest
import pyomo.environ as pyo
import logging

from gridpath.benders.mosek_task import (
    MosekTaskRuntime,
    clip_linking_value,
)
from gridpath.benders.subproblems import (
    _mip_incumbent_command,
    _native_mip_incumbent,
    _pyomo_mip_incumbent,
    fix_linking_variables,
    process_subproblem_solution,
    calculate_recourse_upper_bound,
)
from gridpath.benders.planning import process_planning_sol


@pytest.mark.parametrize("target", [
    -5e-10, -6.590527866889809e-9, -1.4343059695521908e-8,
    -2.5042185665848255e-8,
])
def test_linking_point_clipping_is_shared_by_native_and_pyomo_paths(target):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.0)
    model.BendersLinkingConstraints = pyo.ConstraintList()
    model.BendersLinkingConstraintMap = {}
    model.OP_NPV = pyo.Objective(expr=0.0)
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    planning_sol = SimpleNamespace(values={"x": target})

    assert fix_linking_variables(model, planning_sol, ["x"]) == ["x"]
    linking_row = model.BendersLinkingConstraints[1]
    model.dual[linking_row] = 0.25
    pyomo_point = pyo.value(linking_row.lower)
    native_point = clip_linking_value("x", planning_sol.values["x"], (0.0, 10.0))
    result = process_subproblem_solution(
        model,
        SimpleNamespace(
            solver=SimpleNamespace(
                termination_condition=pyo.TerminationCondition.optimal
            ),
            problem=SimpleNamespace(lower_bound=0.0, upper_bound=2.0),
        ),
        planning_sol,
        {"continuous": ["x"], "binary": [], "integer": []},
        optimiser=None,
        active_linking_vars=["x"],
        present_linking_vars=["x"],
    )

    assert pyomo_point == native_point == 0.0
    assert result["continuous_point"]["x"] == native_point
    assert result["op_cost"] == 0.0
    assert result["cut_cost"] == -2.0


def test_master_normalizes_roundoff_before_dispatch_and_cost_evaluation():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 10), initialize=0)
    model.x.set_value(-2.5042185665848255e-8, skip_validation=True)
    model.ePlanningNPV = pyo.Expression(expr=1000 * model.x)
    plan = process_planning_sol(model, ["x"])
    assert plan.values == {"x": 0.0}
    assert plan.planning_cost == 0.0
    assert pyo.value(model.x) == 0.0


def test_incomplete_pyomo_clone_is_a_retryable_memory_error(monkeypatch):
    from gridpath.benders import restoration
    from gridpath.benders.subproblems import _is_memory_error

    class Model:
        def clone(self):
            logging.getLogger("pyomo.core").error(
                "Unable to clone Pyomo component attribute.\n"
                "Component 'Fuel_Cost[x,1]' contains an uncopyable field "
                "'_args_' (<class 'tuple'>).  Setting field to `None` on new object"
            )
            return object()

    with pytest.raises(MemoryError, match="incomplete") as error:
        restoration._complete_clone(Model())
    assert _is_memory_error(error.value)

    class Good:
        def clone(self):
            return "copy"

    assert restoration._complete_clone(Good()) == "copy"


def test_fallback_waits_for_free_os_memory_then_proceeds(monkeypatch):
    from gridpath.benders import subproblems

    free = iter([1 * 1024**3, 2 * 1024**3, 64 * 1024**3])
    monkeypatch.setattr(
        subproblems.psutil, "virtual_memory",
        lambda: SimpleNamespace(available=next(free)),
    )
    sleeps = []
    monkeypatch.setattr(subproblems.time, "sleep", sleeps.append)
    monkeypatch.setenv("GRIDPATH_BENDERS_FALLBACK_KEEP_FREE_GB", "8")

    subproblems._wait_for_os_memory(10 * 1024**3, "sub")

    assert sleeps == [5, 5]


def test_fallback_wait_is_bounded_and_can_be_disabled(monkeypatch):
    from gridpath.benders import subproblems

    monkeypatch.setattr(
        subproblems.psutil, "virtual_memory",
        lambda: SimpleNamespace(available=1),
    )
    sleeps = []
    monkeypatch.setattr(subproblems.time, "sleep", sleeps.append)
    monkeypatch.setenv("GRIDPATH_BENDERS_FALLBACK_WAIT", "0")
    subproblems._wait_for_os_memory(10**12, "sub")
    assert sleeps == []

    clock = iter([0.0, 0.0, 1.0, 2000.0])  # deadline set, two waits, then expiry
    monkeypatch.setattr(subproblems.time, "monotonic", lambda: next(clock))
    monkeypatch.setenv("GRIDPATH_BENDERS_FALLBACK_WAIT", "900")
    subproblems._wait_for_os_memory(10**12, "sub")
    assert sleeps == [5, 5]


class _FakePrimalTask:
    def __init__(self, activity):
        self.activity = activity

    def getnumvar(self):
        return 1

    def getnumcon(self):
        return 1

    def getxc(self, _sol):
        return [self.activity]

    def getxx(self, _sol):
        return [0.0]

    def getconboundslice(self, _first, _last):
        return ["up"], [-1e30], [1e9]

    def getvarboundslice(self, _first, _last):
        return ["fr"], [0.0], [0.0]


@pytest.mark.parametrize(("relative_violation", "accepted"), [
    (3.81e-6, True),   # worst value in the 7 December log
    (1e-4, False),
])
def test_native_lp_primal_check_is_relative_and_solver_scale(
    relative_violation, accepted,
):
    runtime = object.__new__(MosekTaskRuntime)
    runtime.mosek = SimpleNamespace(boundkey=_FakeBoundKey)
    _FakeBoundKey.fr = "fr"
    runtime.task = _FakePrimalTask(1e9 * (1 + relative_violation))
    runtime.solution_type = "bas"

    ok, worst = runtime.primal_violation()

    assert ok is accepted
    assert worst == pytest.approx(relative_violation, rel=1e-3)


def test_pyomo_row_check_uses_the_same_relative_tolerance():
    from gridpath.benders.restoration import (
        CERTIFICATE_TOLERANCE, PRIMAL_TOLERANCE, primal_violations,
    )

    assert (PRIMAL_TOLERANCE, CERTIFICATE_TOLERANCE) == (1e-5, 1e-6)
    model = pyo.ConcreteModel()
    model.x = pyo.Var(initialize=1.0)
    model.row = pyo.Constraint(expr=model.x <= 1e9)
    model.x.set_value(1e9 * (1 + 3.81e-6))  # 3.81e-6 relative, as in the log
    assert primal_violations(model) == []
    model.x.set_value(1e9 * (1 + 1e-4))
    assert primal_violations(model)


def test_borderline_infeasible_lp_returns_valid_penalised_cut_not_worker_error(
    monkeypatch,
):
    from gridpath.benders import restoration

    highs = pyo.SolverFactory("highs")
    if not highs.available(exception_flag=False):
        pytest.skip("HiGHS is unavailable")
    solver = SimpleNamespace(
        name="highs", options={}, solve=lambda *a, **k: highs.solve(*a, **k)
    )
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 10))
    model.y = pyo.Var(bounds=(0, None))
    model.limit = pyo.Constraint(expr=model.y <= model.x)
    model.OP_NPV = pyo.Objective(expr=2 * model.y, sense=pyo.maximize)
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    model.BendersLinkingConstraints = pyo.ConstraintList()
    model.BendersLinkingConstraintMap = {}
    fix_linking_variables(model, SimpleNamespace(values={"x": 3.0}), ["x"])
    # Phase I finds the elastic LP feasible, but the strict LP is "infeasible".
    monkeypatch.setattr(restoration, "solve_original", lambda *a, **k: None)

    cut = restoration.restore(model, solver, ["x"], {"x": 3.0}, "sub")

    assert cut["feasible"] and cut["theta_coeff"] == 1.0
    assert cut["cut_cost"] == pytest.approx(-6.0)  # cost = -NPV = -2 * 3
    assert cut["continuous_lambda"]["x"] == pytest.approx(-2.0)
    assert cut["elastic_violation"] > 1e-6  # never an incumbent


@pytest.mark.parametrize("component_name", [
    "PERFORMANCE_STANDARD_MW_ALLOCATION",
    "PERFORMANCE_STANDARD_MWH_ALLOCATION",
])
def test_signed_performance_transfers_are_not_mistaken_for_capacity_limits(
    caplog, component_name,
):
    highs = pyo.SolverFactory("highs")
    if not highs.available(exception_flag=False):
        pytest.skip("HiGHS is unavailable")
    solver = SimpleNamespace(
        name="highs", options={}, solve=lambda *args, **kwargs: highs.solve(*args, **kwargs)
    )
    model = pyo.ConcreteModel()
    model.add_component(component_name, pyo.Var([("zone", 2030, "1")]))
    model.capacity = pyo.Var(bounds=(0, 10))
    model.OP_NPV = pyo.Objective(expr=2 * model.capacity, sense=pyo.maximize)
    name = getattr(model, component_name)["zone", 2030, "1"].name
    with caplog.at_level(logging.INFO):
        bound = calculate_recourse_upper_bound(model, solver, [name], {})
    assert bound == pytest.approx(20.0)
    assert model.find_component(name).bounds == (None, None)
    assert "signed performance-standard" in caplog.text
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


@pytest.mark.parametrize(
    ("target", "bound", "relation"),
    [
        (-1e-4, (0.0, 10.0), "lower"),
        (10.0001, (0.0, 10.0), "upper"),
    ],
)
def test_material_linking_bound_discrepancy_is_rejected(target, bound, relation):
    with pytest.raises(ValueError, match=relation):
        clip_linking_value("x", target, bound)


def test_pyomo_linking_point_rejects_material_bound_discrepancy():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 10.0))
    planning_sol = SimpleNamespace(values={"x": -1e-4})

    with pytest.raises(ValueError, match="materially below its lower bound"):
        fix_linking_variables(model, planning_sol, ["x"])


class _FakeMosekTask:
    def __init__(
        self, *, dual=1.5, dual_violation=0.0, dual_error=None,
        primal_violation=0.0, rhs=1.0,
    ):
        self.rhs = rhs
        self.dual = dual
        self.dual_violation = dual_violation
        self.dual_error = dual_error
        self.primal_violation = primal_violation

    def getnumvar(self):
        return 1

    def getnumcon(self):
        return 2

    def getconboundslice(self, _first, _last):
        return ["ra", "lo"], [0.0, self.rhs], [0.0, 0.0]

    def putcslice(self, *_args):
        pass

    def putcfix(self, *_args):
        pass

    def putobjsense(self, *_args):
        pass

    def appendvars(self, *_args):
        pass

    def putvarboundsliceconst(self, *_args):
        pass

    def putaijlist(self, *_args):
        pass

    def getprimalobj(self, _solution_type):
        return 2.0

    def getdualobj(self, _solution_type):
        if self.dual_error:
            raise self.dual_error
        return self.dual

    def getsolutioninfo(self, _solution_type):
        # MOSEK: pobj, primal violations, dobj, dual violations.
        return (
            2.0, self.primal_violation, 0.0, 0.0, 0.0, 0.0,
            self.dual, 0.0, self.dual_violation, 0.0, 0.0,
        )

    def gety(self, _solution_type):
        return [0.25, 0.0]


class _FakeBoundKey:
    lo = "lo"
    up = "up"
    ra = "ra"
    fx = "fx"


class _FakeObjectSense:
    minimize = "minimize"


def _phase_one_runtime(task):
    runtime = object.__new__(MosekTaskRuntime)
    runtime.mosek = SimpleNamespace(
        boundkey=_FakeBoundKey,
        objsense=_FakeObjectSense,
    )
    runtime.task = task
    runtime.linking_rows = {"x": 0}
    runtime.linking_columns = {}
    runtime.native_bounds = {}
    runtime.objective_scale = 1.0
    runtime.solution_type = None
    runtime.optimize = lambda mixed_integer=False: (
        setattr(runtime, "solution_type", "bas") or True
    )
    runtime.set_stage_params = lambda _params=None: None
    runtime.close = lambda: None
    return runtime


def test_native_phase_one_cut_uses_dual_objective_with_its_duals(monkeypatch):
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    runtime = _phase_one_runtime(_FakeMosekTask(dual=1.9998))

    cut = runtime.phase_one(["x"], {"x": 3.0})

    assert cut is not None
    assert cut["restoration_slack"] == 1.9998
    assert cut["op_cost"] == pytest.approx(1.9998)
    assert cut["benders_lambda"]["x"] == pytest.approx(0.25)


def test_native_phase_one_rejects_missing_dual_objective(monkeypatch):
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    runtime = _phase_one_runtime(
        _FakeMosekTask(dual_error=RuntimeError("dual objective unavailable"))
    )

    assert runtime.phase_one(["x"], {"x": 3.0}) is None


def test_native_phase_one_accepts_solver_scale_violations_from_scenario_log(
    monkeypatch,
):
    # Violations of 1.7e-6 (primal) and 6.3e-7 (dual) were reported on rows
    # with right-hand sides up to 1e9; rejecting them forced a fallback.
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    runtime = _phase_one_runtime(_FakeMosekTask(
        dual=1.9999999, primal_violation=1.72e-6, dual_violation=6.26e-7,
    ))

    cut = runtime.phase_one(["x"], {"x": 3.0})

    assert cut is not None
    assert cut["restoration_slack"] <= 2.0


def test_native_phase_one_primal_limit_scales_with_row_magnitude(monkeypatch):
    # 7 December log: "primal 0.000214" and "0.000336" on rows with
    # right-hand sides near 1e9 (about 3e-13 relative) were rejected.
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    big = _phase_one_runtime(_FakeMosekTask(
        dual=1.9999999, primal_violation=3.36e-4, rhs=1e9,
    ))
    assert big.phase_one(["x"], {"x": 3.0}) is not None

    small = _phase_one_runtime(_FakeMosekTask(
        dual=1.9999999, primal_violation=3.36e-4, rhs=1.0,
    ))
    assert small.phase_one(["x"], {"x": 3.0}) is None


def test_native_phase_one_rejects_bad_dual_certificate(monkeypatch):
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    runtime = _phase_one_runtime(
        _FakeMosekTask(dual=1.5, dual_violation=1e-3)
    )

    assert runtime.phase_one(["x"], {"x": 3.0}) is None


def test_native_phase_one_rejects_primal_dual_disagreement_after_retries(monkeypatch):
    # Subproblem 40 returned primal 0 and dual -2.6: never a usable cut.
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    runtime = _phase_one_runtime(_FakeMosekTask(dual=-0.6))
    solves = []
    runtime.optimize = lambda mixed_integer=False: (
        solves.append(1) or setattr(runtime, "solution_type", "bas") or True
    )

    assert runtime.phase_one(["x"], {"x": 3.0}) is None
    assert len(solves) == 4  # first solve plus the three retry algorithms


class _FakeMosekMip:
    class solsta:
        integer_optimal = "integer_optimal"
        optimal = "optimal"
        prim_infeas_cer = "prim_infeas_cer"

    class prosta:
        prim_infeas = "prim_infeas"

    class soltype:
        itg = "itg"
        bas = "bas"


class _FakeNativeMipTask:
    def __init__(self, solsta, prosta):
        self.solsta = solsta
        self.prosta = prosta

    def optimize(self):
        pass

    def getsolsta(self, _solution_type):
        return self.solsta

    def getprosta(self, _solution_type):
        return self.prosta


class _FakeNativeMipRuntime:
    def __init__(self, solsta="integer_optimal", prosta="prim_feas"):
        self.mosek = SimpleNamespace(
            solsta=_FakeMosekMip.solsta,
            prosta=_FakeMosekMip.prosta,
            soltype=_FakeMosekMip.soltype,
        )
        self.task = _FakeNativeMipTask(solsta, prosta)
        self.integer_columns = {"z": {"column": 1, "binary": True}}
        self.solution_type = None
        self.ended = False

    def open(self):
        pass

    def clip_linking_value(self, _name, target):
        return clip_linking_value("x", target, (0.0, 10.0))

    def set_linking_values(self, values):
        self.linking_values = values

    def set_stage_params(self, _params):
        pass

    def primal_violation(self, tolerance):
        assert tolerance == 1e-6
        return True, 0.0

    def primal_values(self, names):
        return {name: 1.0 for name in names}

    def objective_value(self):
        return 5.0

    def end_trial(self):
        self.ended = True


def test_native_mip_incumbent_returns_only_verified_objective():
    runtime = _FakeNativeMipRuntime()

    result = _native_mip_incumbent(
        runtime, SimpleNamespace(values={"x": 2.0}), ["x"], key="sub"
    )

    assert result == {"feasible": True, "op_cost": -5.0, "is_mip": True}
    assert runtime.ended


def test_native_mip_incumbent_reports_infeasible_only_when_proven():
    runtime = _FakeNativeMipRuntime(solsta="unknown", prosta="prim_infeas")

    result = _native_mip_incumbent(
        runtime, SimpleNamespace(values={"x": 2.0}), ["x"], key="sub"
    )

    assert result == {"feasible": False, "is_mip": True}


def test_native_mip_incumbent_rejects_bad_integrality_and_bound_points():
    class FractionalRuntime(_FakeNativeMipRuntime):
        def primal_values(self, names):
            return {name: 0.5 for name in names}

    runtime = FractionalRuntime()
    with pytest.raises(RuntimeError, match="integrality validation"):
        _native_mip_incumbent(
            runtime, SimpleNamespace(values={"x": 2.0}), ["x"], key="sub"
        )
    assert runtime.ended

    runtime = _FakeNativeMipRuntime()
    with pytest.raises(ValueError, match="materially above its upper bound"):
        _native_mip_incumbent(
            runtime, SimpleNamespace(values={"x": 11.0}), ["x"], key="sub"
        )
    assert runtime.ended


def test_unknown_native_mip_status_is_an_explicit_error_response():
    result = _mip_incumbent_command(
        {"command": "MIP_INCUMBENT", "planning_sol": SimpleNamespace(values={"x": 2.0})},
        _FakeNativeMipRuntime(solsta="unknown", prosta="unknown"),
        None,
        None,
        ["x"],
        key="sub",
    )

    assert "error" in result
    assert "did not prove" in result["error"]
    assert "feasible" not in result
    assert "op_cost" not in result


def test_pyomo_mip_incumbent_uses_original_feasible_integer_solution():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.0)
    model.z = pyo.Var(domain=pyo.Binary, initialize=0.0)
    model.OP_NPV = pyo.Objective(expr=2.0 * model.z + model.x, sense=pyo.maximize)

    class Solver:
        name = "mock"

        def solve(self, instance, **_kwargs):
            instance.x.set_value(1.0)
            instance.z.set_value(1.0)
            return SimpleNamespace(
                solver=SimpleNamespace(
                    termination_condition=pyo.TerminationCondition.optimal
                )
            )

    result = _pyomo_mip_incumbent(
        model, Solver(), SimpleNamespace(values={"x": 1.0}), ["x"], key="sub"
    )

    assert result == {"feasible": True, "op_cost": -3.0, "is_mip": True}
    assert len(model.BendersLinkingConstraints) == 0


def test_pyomo_mip_incumbent_only_reports_proven_infeasibility():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.0)
    model.OP_NPV = pyo.Objective(expr=model.x, sense=pyo.maximize)

    class Solver:
        name = "mock"

        def solve(self, _instance, **_kwargs):
            return SimpleNamespace(
                solver=SimpleNamespace(
                    termination_condition=pyo.TerminationCondition.infeasible
                )
            )

    result = _pyomo_mip_incumbent(
        model, Solver(), SimpleNamespace(values={"x": 1.0}), ["x"], key="sub"
    )

    assert result == {"feasible": False, "is_mip": False}
    assert len(model.BendersLinkingConstraints) == 0


def test_nonoptimal_pyomo_mip_is_an_explicit_error_response():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.0)
    model.OP_NPV = pyo.Objective(expr=model.x, sense=pyo.maximize)

    class Solver:
        name = "mock"

        def solve(self, _instance, **_kwargs):
            return SimpleNamespace(
                solver=SimpleNamespace(
                    termination_condition=pyo.TerminationCondition.maxTimeLimit
                )
            )

    result = _mip_incumbent_command(
        {"command": "MIP_INCUMBENT", "planning_sol": SimpleNamespace(values={"x": 1.0})},
        None,
        model,
        Solver(),
        ["x"],
        key="sub",
    )

    assert "error" in result
    assert "did not prove optimality" in result["error"]
    assert "feasible" not in result
    assert "op_cost" not in result


def test_pyomo_mip_incumbent_rejects_original_row_and_bound_violations():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.0)
    model.z = pyo.Var(domain=pyo.Binary, initialize=0.0)
    model.row = pyo.Constraint(expr=model.x <= 5.0)
    model.OP_NPV = pyo.Objective(expr=model.x + model.z, sense=pyo.maximize)

    class Solver:
        name = "mock"

        def solve(self, instance, **_kwargs):
            instance.x.set_value(11.0)
            instance.z.set_value(1.0)
            return SimpleNamespace(
                solver=SimpleNamespace(
                    termination_condition=pyo.TerminationCondition.optimal
                )
            )

    result = _mip_incumbent_command(
        {"command": "MIP_INCUMBENT", "planning_sol": SimpleNamespace(values={"x": 1.0})},
        None,
        model,
        Solver(),
        ["x"],
        key="sub",
    )

    assert "error" in result
    assert "original row/bound/integrality validation" in result["error"]
    assert len(model.BendersLinkingConstraints) == 0


def test_pyomo_mip_incumbent_rejects_material_clipping():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.0)
    model.OP_NPV = pyo.Objective(expr=model.x, sense=pyo.maximize)

    class Solver:
        name = "mock"

        def solve(self, *_args, **_kwargs):
            raise AssertionError("solver must not run for an invalid linking point")

    result = _mip_incumbent_command(
        {"command": "MIP_INCUMBENT", "planning_sol": SimpleNamespace(values={"x": -1e-4})},
        None,
        model,
        Solver(),
        ["x"],
        key="sub",
    )

    assert "materially below its lower bound" in result["error"]


def test_mip_incumbent_command_rejects_elastic_mode():
    result = _mip_incumbent_command(
        {
            "command": "MIP_INCUMBENT",
            "planning_sol": SimpleNamespace(values={"x": 1.0}),
            "elastic_penalty": 100.0,
        },
        None,
        None,
        None,
        ["x"],
        key="sub",
    )

    assert result == {
        "error": "MIP_INCUMBENT failed for sub: MIP_INCUMBENT does not support elastic mode."
    }


def _real_mosek_runtime():
    mosek = pytest.importorskip("mosek")
    try:
        env = mosek.Env()
        task = env.Task()
    except Exception as error:  # no licence on this machine
        pytest.skip("MOSEK unavailable: %r" % error)
    # max 2x + y  s.t.  x + y <= 4,  x = 1 (linking row)
    task.appendvars(2)
    task.appendcons(2)
    task.putvarboundsliceconst(0, 2, mosek.boundkey.lo, 0.0, 0.0)
    task.putaijlist([0, 0, 1], [0, 1, 0], [1.0, 1.0, 1.0])
    task.putconbound(0, mosek.boundkey.up, -1e30, 4.0)
    task.putconbound(1, mosek.boundkey.fx, 1.0, 1.0)
    task.putclist([0, 1], [2.0, 1.0])
    task.putobjsense(mosek.objsense.maximize)
    metadata = {
        "objective_scale": 1.0,
        "linking_rows": {"x": 1},
        "linking_columns": {"x": 0},
        "linking_bounds": {"x": (0.0, None)},
        "integer_columns": {},
        "native_bounds": {},
    }
    runtime = MosekTaskRuntime("unused.task", metadata, env=env,
                               mosek_module=mosek, task=task)
    return env, runtime


def test_phase_one_recovers_the_original_lp_when_violation_is_zero(monkeypatch):
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    env, runtime = _real_mosek_runtime()

    cut = runtime.phase_one(["x"], {"x": 1.0}, recover=True)

    assert cut is None
    assert runtime.phase_one_recovered
    assert runtime.task is not None
    assert runtime.objective_value() == pytest.approx(5.0)
    runtime.end_trial()
    assert runtime.task is None


def test_phase_one_returns_a_cut_when_the_lp_is_really_infeasible(monkeypatch):
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    env, runtime = _real_mosek_runtime()
    # x = 5 violates x + y <= 4 by one unit.
    runtime.task.putconbound(1, runtime.mosek.boundkey.fx, 5.0, 5.0)

    cut = runtime.phase_one(["x"], {"x": 5.0}, recover=True)

    assert not runtime.phase_one_recovered
    assert cut is not None and not cut["feasible"]
    assert cut["restoration_slack"] == pytest.approx(0.25, rel=1e-3)


@pytest.mark.parametrize(
    ("value", "bounds", "expected"),
    [(3e-9, (0.0, 10.0), 0.0), (3e-9, (1e-9, 10.0), 3e-9), (2e-6, (0.0, 10.0), 2e-6)],
)
def test_native_linking_noise_is_snapped_to_zero_only_inside_bounds(
    value, bounds, expected,
):
    runtime = object.__new__(MosekTaskRuntime)
    runtime.linking_bounds = {"x": bounds}

    assert runtime.clip_linking_value("x", value) == expected


def _allocation_runtime(extra_row=False):
    """max y  s.t.  y - a <= 0 (allocation row), a = 1 (linking), y >= 3."""
    mosek = pytest.importorskip("mosek")
    try:
        env = mosek.Env()
        task = env.Task()
    except Exception as error:  # no licence on this machine
        pytest.skip("MOSEK unavailable: %r" % error)
    name = "PERFORMANCE_STANDARD_MW_ALLOCATION[z,2030,'1']"
    task.appendvars(2)  # a, y
    task.appendcons(4 if extra_row else 3)
    task.putvarboundsliceconst(0, 2, mosek.boundkey.lo, -1e30, 0.0)
    task.putvarboundsliceconst(0, 2, mosek.boundkey.fr, -1e30, 1e30)
    entries = [(0, 1, 1.0), (0, 0, -1.0), (1, 0, 1.0), (2, 1, 1.0)]
    task.putaijlist([e[0] for e in entries], [e[1] for e in entries],
                    [e[2] for e in entries])
    task.putconbound(0, mosek.boundkey.up, -1e30, 0.0)
    task.putconbound(1, mosek.boundkey.fx, 1.0, 1.0)
    task.putconbound(2, mosek.boundkey.lo, 3.0, 1e30)
    if extra_row:  # y <= 2 outside the allocations makes the LP infeasible anyway
        task.putaij(3, 1, 1.0)
        task.putconbound(3, mosek.boundkey.up, -1e30, 2.0)
    task.putclist([1], [1.0])
    task.putobjsense(mosek.objsense.maximize)
    metadata = {
        "objective_scale": 1.0,
        "linking_rows": {name: 1},
        "linking_columns": {name: 0},
        "linking_bounds": {name: (None, None)},
        "integer_columns": {},
        "native_bounds": {},
    }
    runtime = MosekTaskRuntime("unused.task", metadata, env=env,
                               mosek_module=mosek, task=task)
    return name, runtime


def test_allocation_rows_and_relative_weights():
    name, runtime = _allocation_runtime()

    rows = runtime.allocation_rows()

    assert list(rows) == [0]
    # The row's right-hand side is 0; the allocation it carries (|-1 * 1|) sets
    # the scale, so a violation is relative to that.
    assert runtime.allocation_row_weights(rows, {name: 4.0})[0] == pytest.approx(0.25)


def test_light_phase_one_relaxes_only_the_allocation_rows(monkeypatch):
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    name, runtime = _allocation_runtime()
    rows = runtime.allocation_rows()

    cut = runtime.phase_one(
        [name], {name: 1.0}, recover=True, only_rows=rows,
        row_weights=runtime.allocation_row_weights(rows, {name: 1.0}),
    )

    assert not runtime.phase_one_recovered
    assert not cut["feasible"]
    assert cut["restoration_slack"] == pytest.approx(2.0)
    # Raising the allocation by one unit lowers the violation by one unit.
    assert cut["benders_lambda"][name] == pytest.approx(-1.0)


def test_light_phase_one_gives_no_cut_when_other_rows_are_infeasible(monkeypatch):
    monkeypatch.setenv("GRIDPATH_BENDERS_PHASE1_DIAG", "0")
    name, runtime = _allocation_runtime(extra_row=True)
    rows = runtime.allocation_rows()

    cut = runtime.phase_one(
        [name], {name: 1.0}, recover=True, only_rows=rows,
        row_weights=runtime.allocation_row_weights(rows, {name: 1.0}),
    )

    assert cut is None
    assert not runtime.phase_one_recovered
