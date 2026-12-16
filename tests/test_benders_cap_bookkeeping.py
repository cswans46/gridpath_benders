from types import SimpleNamespace

import pytest
from pyomo.environ import (
    ConcreteModel, ConstraintList, Objective, Reals, Var, maximize, value,
)
from pyomo.opt import SolverStatus, TerminationCondition

from gridpath.benders.master_start import (
    active_artificial_caps,
    enlarge_artificial_caps,
    project_onto_master,
    register_artificial_cap,
)
from gridpath.benders.planning import (
    BENDERS_THETA_SCALE,
    set_recourse_cost_lower_bounds,
    solve_planning_problem,
)


def capped_model():
    model = ConcreteModel()
    model.x = Var(domain=Reals, bounds=(-1, 1), initialize=0)
    model.y = Var(bounds=(0, None), initialize=0)
    model.ePlanningNPV = model.x + model.y
    model.MasterObjective = Objective(expr=model.ePlanningNPV, sense=maximize)
    model._benders_cap_strategy = "scaled_caps"
    model._benders_cap_factor = 10
    register_artificial_cap(model, "x", "ub", 1)
    register_artificial_cap(model, "x", "lb", -1)
    return model


class InfeasibleThenOptimal:
    def __init__(self):
        self.bounds = []

    def solve(self, model, tee=False):
        self.bounds.append((model.x.lb, model.x.ub))
        term = (
            TerminationCondition.infeasible
            if len(self.bounds) == 1
            else TerminationCondition.optimal
        )
        return SimpleNamespace(
            solver=SimpleNamespace(status=SolverStatus.ok, termination_condition=term),
            problem=SimpleNamespace(lower_bound=0, upper_bound=0),
        )


def test_pj_initialization_projection_may_enlarge_caps_but_theta_path_may_not():
    model = capped_model()
    solver = InfeasibleThenOptimal()
    projected, _ = project_onto_master(model, solver, {"x": 0})
    assert projected == {"x": 0}
    assert solver.bounds == [(-1, 1), (-10, 10)]


def test_projection_rechecks_mosek_infeasibility_before_enlarging_or_skipping():
    model = capped_model()
    model._benders_caps_frozen = True

    class Solver:
        name = "mosek"
        _benders_interior_point = True

        def __init__(self):
            self.options = {"MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT"}
            self.calls = []

        def solve(self, instance, tee=False):
            self.calls.append((dict(self.options), self._benders_interior_point))
            term = (
                TerminationCondition.infeasible
                if len(self.calls) == 1 else TerminationCondition.optimal
            )
            return SimpleNamespace(
                solver=SimpleNamespace(status=SolverStatus.ok, termination_condition=term)
            )

    solver = Solver()
    projected, _ = project_onto_master(model, solver, {"x": 0})

    assert projected == {"x": 0}
    assert len(solver.calls) == 2
    assert solver.calls[1][0]["MSK_IPAR_OPTIMIZER"] == "MSK_OPTIMIZER_PRIMAL_SIMPLEX"
    assert solver.calls[1][0]["MSK_IPAR_PRESOLVE_USE"] == "MSK_PRESOLVE_MODE_OFF"
    assert not solver.calls[1][1]
    assert solver.options == {"MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT"}
    assert solver._benders_interior_point
    assert (model.x.lb, model.x.ub) == (-1, 1)


def test_master_uses_solver_bound_not_mip_incumbent_objective():
    model = capped_model()

    class Solver:
        def solve(self, instance, tee=False):
            return SimpleNamespace(
                solver=SimpleNamespace(
                    status=SolverStatus.ok,
                    termination_condition=TerminationCondition.optimal,
                ),
                problem=SimpleNamespace(lower_bound=0, upper_bound=2),
            )

    _, upper_bound, _ = solve_planning_problem(model, ["x"], Solver())
    assert upper_bound == 2


@pytest.mark.parametrize("recovery_call", [2, 3, None])
def test_mosek_master_retries_bound_violation_without_expanding_caps(
    recovery_call, caplog,
):
    model = capped_model()
    model.x.setlb(0)

    class Solver:
        name = "mosek"
        _benders_interior_point = True

        def __init__(self):
            self.options = {
                "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT",
                "MSK_DPAR_INTPNT_TOL_PFEAS": 1e-8,
                "MSK_IPAR_INTPNT_BASIS": "MSK_BI_NEVER",
            }
            self.calls = []

        def solve(self, instance, tee=False):
            self.calls.append((dict(self.options), self._benders_interior_point))
            instance.x.set_value(
                0 if len(self.calls) == recovery_call else -1.1320991052562472e-4,
                skip_validation=True,
            )
            return SimpleNamespace(
                solver=SimpleNamespace(
                    status=SolverStatus.ok,
                    termination_condition=TerminationCondition.optimal,
                ),
                problem=SimpleNamespace(lower_bound=0, upper_bound=len(self.calls)),
            )

    solver = Solver()
    original_options = dict(solver.options)
    if recovery_call is None:
        with pytest.raises(RuntimeError, match="still fail validation"):
            solve_planning_problem(model, ["x"], solver)
        assert len(solver.calls) == 3
    else:
        plan, bound, _ = solve_planning_problem(model, ["x"], solver)
        assert plan.values["x"] == 0
        assert plan.planning_cost == 0
        assert bound == recovery_call
        assert len(solver.calls) == recovery_call
    assert solver.calls[1][0]["MSK_IPAR_OPTIMIZER"] == "MSK_OPTIMIZER_FREE_SIMPLEX"
    assert not solver.calls[1][1]
    if len(solver.calls) == 3:
        assert solver.calls[2][0]["MSK_DPAR_INTPNT_TOL_PFEAS"] == "1e-10"
        assert solver.calls[2][0]["MSK_IPAR_OPTIMIZER"] == "MSK_OPTIMIZER_INTPNT"
        assert solver.calls[2][1]
    assert solver.options == original_options
    assert solver._benders_interior_point
    assert model.x.bounds == (0, 1)
    assert "Re-solving the unchanged master" in caplog.text


def test_master_invalid_input_is_not_retried_as_solver_roundoff():
    model = capped_model()

    class Solver:
        name = "mosek"

        def __init__(self):
            self.calls = 0

        def solve(self, instance, tee=False):
            self.calls += 1
            instance.x.set_value(float("nan"), skip_validation=True)
            return SimpleNamespace(
                solver=SimpleNamespace(
                    status=SolverStatus.ok,
                    termination_condition=TerminationCondition.optimal,
                ),
            )

    solver = Solver()
    with pytest.raises(ValueError, match="not finite"):
        solve_planning_problem(model, ["x"], solver)
    assert solver.calls == 1


def test_nonoptimal_bound_retry_fails_and_restores_solver_settings():
    model = capped_model()
    model.x.setlb(0)

    class Solver:
        name = "mosek"
        _benders_interior_point = True

        def __init__(self):
            self.calls = 0
            self.options = {"MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT"}

        def solve(self, instance, tee=False):
            self.calls += 1
            instance.x.set_value(-1.1320991052562472e-4, skip_validation=True)
            return SimpleNamespace(solver=SimpleNamespace(
                status=SolverStatus.ok,
                termination_condition=(
                    TerminationCondition.optimal if self.calls == 1
                    else TerminationCondition.unknown
                ),
            ))

    solver = Solver()
    with pytest.raises(RuntimeError, match="retry failed"):
        solve_planning_problem(model, ["x"], solver)
    assert solver.calls == 2
    assert solver.options == {"MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT"}
    assert solver._benders_interior_point
    assert model.x.bounds == (0, 1)


@pytest.mark.parametrize("projection", [False, True])
def test_infeasible_retry_enlarges_both_sides(projection):
    model = capped_model()
    solver = InfeasibleThenOptimal()
    if projection:
        projected, _ = project_onto_master(model, solver, {"x": 0})
        assert projected == {"x": 0}
    else:
        solve_planning_problem(model, ["x"], solver)
    assert solver.bounds == [(-1, 1), (-10, 10)]
    assert model._benders_artificial_caps == {
        "ub": {"x": 10}, "lb": {"x": -10}
    }


def test_enlargement_invalidates_all_derived_bounds():
    from gridpath.benders.algorithms import get_continuous_variable_bounds

    model = capped_model()
    model._benders_variable_bounds = {"x": (-1, 1), "y": (0, 1)}
    model._benders_persisted_bounds = {"x": (-1, 1), "y": (0, 1)}
    model._benders_fbbt_ub = {"y": 1}
    model._benders_scaled_caps = {"y": 1}
    cached = model._benders_variable_bounds
    persisted = model._benders_persisted_bounds
    fbbt = model._benders_fbbt_ub
    scaled = model._benders_scaled_caps
    assert enlarge_artificial_caps(model, {"x": ("ub", 1)}, 10) == {"x": 10}
    assert cached == persisted == fbbt == scaled == {}
    assert get_continuous_variable_bounds(model, model.x, None) == (-1, 10)
    # An indirect bound for y derived from x's old cap must not be reused.
    lb, ub = get_continuous_variable_bounds(model, model.y, None, allow_obbt=False)
    assert lb == 0
    assert ub != 1


def test_active_caps_preserve_existing_shape_and_enlarge_only_active_side():
    model = capped_model()
    active = active_artificial_caps(model, {"x": 1})
    assert active == {"x": ("ub", 1)}
    assert enlarge_artificial_caps(model, active, 10) == {"x": 10}
    assert (model.x.lb, model.x.ub) == (-1, 10)


def test_overlapping_active_cap_tolerances_enlarge_both_sides():
    model = capped_model()
    model.x.setlb(-1e-8)
    model.x.setub(1e-8)
    register_artificial_cap(model, "x", "lb", -1e-8)
    register_artificial_cap(model, "x", "ub", 1e-8)
    active = active_artificial_caps(model, {"x": 0})
    enlarge_artificial_caps(model, active, 10)
    assert model.x.lb == pytest.approx(-1e-7)
    assert model.x.ub == pytest.approx(1e-7)


@pytest.mark.parametrize("projection", [False, True])
def test_frozen_infeasible_retry_never_expands(projection):
    model = capped_model()
    model._benders_caps_frozen = True
    solver = InfeasibleThenOptimal()
    if projection:
        projected, status = project_onto_master(model, solver, {"x": 0})
        assert projected == {}
        assert "frozen" in status.lower()
        assert model.MasterObjective.active
    else:
        with pytest.raises(RuntimeError, match="(?i)infeasible.*frozen"):
            solve_planning_problem(model, ["x"], solver)
    assert solver.bounds == [(-1, 1)]
    assert model._benders_artificial_caps == {
        "ub": {"x": 1}, "lb": {"x": -1}
    }


def test_frozen_direct_enlargement_raises():
    model = capped_model()
    model._benders_caps_frozen = True
    model._benders_variable_bounds = {"x": (-1, 1)}
    active = active_artificial_caps(model, {"x": 1})
    with pytest.raises(RuntimeError, match="(?i)frozen"):
        enlarge_artificial_caps(model, active, 10)
    assert (model.x.lb, model.x.ub) == (-1, 1)
    assert model._benders_variable_bounds == {"x": (-1, 1)}


@pytest.mark.parametrize("bad_bound", [None, float("nan"), float("inf"), -float("inf")])
def test_missing_or_nonfinite_recourse_bounds_raise_without_changing_theta(bad_bound):
    model = ConcreteModel()
    model.vTHETA = Var(["ok", "missing", "nonfinite"])
    model.ThetaLowerBound = ConstraintList()
    model.ThetaLowerBound.add(model.vTHETA["ok"] >= 42)
    with pytest.raises(ValueError) as exc:
        set_recourse_cost_lower_bounds(
            model, {"ok": 4, "nonfinite": bad_bound}
        )
    assert "missing" in str(exc.value)
    assert "nonfinite" in str(exc.value)
    assert len(model.ThetaLowerBound) == 1
    assert value(model.ThetaLowerBound[1].lower) == 42


def test_finite_recourse_bounds_replace_theta_bounds():
    model = ConcreteModel()
    model.vTHETA = Var(["a", "b"])
    model.ThetaLowerBound = ConstraintList()
    model.ThetaLowerBound.add(model.vTHETA["a"] >= 42)
    set_recourse_cost_lower_bounds(model, {"a": -2e9, "b": 3e9})
    assert len(model.ThetaLowerBound) == 2
    assert [value(c.lower) for c in model.ThetaLowerBound.values()] == [
        -2e9 / BENDERS_THETA_SCALE, 3e9 / BENDERS_THETA_SCALE,
    ]
