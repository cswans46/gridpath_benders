"""Regression tests for Benders bound and termination safeguards."""

import unittest
from types import SimpleNamespace

import pyomo.environ as pyo
import pytest

from gridpath.benders import algorithms
from gridpath.benders.algorithms import (
    _convergence_gaps,
    _gap_stalled,
    _uncapped_master_upper_bound,
    obbt_upper_bound,
)
from gridpath.benders.master_start import register_artificial_cap


class TestBendersConvergence(unittest.TestCase):
    def test_requires_both_relative_and_absolute_gap(self):
        converged, _, _ = _convergence_gaps(1.0, 1.0 - 1e-5, 1e-10, 1e-6)
        self.assertFalse(converged)
        converged, _, _ = _convergence_gaps(1.0, 1.0 - 1e-12, 1e-10, 1e-6)
        self.assertTrue(converged)

    def test_large_objectives_use_relative_tolerance(self):
        converged, _, _ = _convergence_gaps(6.6e12, 6.6e12 - 100, 1e-10, 1e-4)
        self.assertTrue(converged)
        converged, _, _ = _convergence_gaps(6.6e12, 6.6e12 - 1e4, 1e-10, 1e-4)
        self.assertFalse(converged)

    def test_stalled_gap_does_not_imply_convergence(self):
        self.assertTrue(_gap_stalled([5e-7] * 21, 20, 1e-6))
        converged, _, _ = _convergence_gaps(1, 1 - 5e-7, 1e-10, 1)
        self.assertFalse(converged)


class TestSimplexMaster(unittest.TestCase):
    def test_options_and_interior_point_flag_are_restored(self):
        solver = SimpleNamespace(
            name="mosek",
            options={"MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT"},
            _benders_interior_point=True,
        )

        with algorithms._simplex_master(solver):
            self.assertEqual(
                solver.options["MSK_IPAR_OPTIMIZER"], "MSK_OPTIMIZER_FREE_SIMPLEX"
            )
            self.assertFalse(solver._benders_interior_point)

        self.assertEqual(
            solver.options["MSK_IPAR_OPTIMIZER"], "MSK_OPTIMIZER_INTPNT"
        )
        self.assertTrue(solver._benders_interior_point)

    def test_other_solvers_are_left_alone(self):
        solver = SimpleNamespace(name="gurobi", options={})

        with algorithms._simplex_master(solver):
            self.assertEqual(solver.options, {})


class TestStaleSeedPlan(unittest.TestCase):
    def _targets(self, plan, names, fresh=False):
        import json
        import os
        import tempfile
        from unittest import mock

        from gridpath.benders.master_start import resolve_seed_targets

        model = pyo.ConcreteModel()
        for name in names:
            setattr(model, name, pyo.Var(bounds=(0, 10)))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "benders_incumbent_plan.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump({"version": 1, "values": plan}, stream)
            env = {"GRIDPATH_BENDERS_FRESH_SEED": "1"} if fresh else {}
            with mock.patch.dict(os.environ, env):
                targets, note = resolve_seed_targets(
                    model, "auto", directory, names
                )
            return targets, note, os.path.exists(path + ".stale")

    def test_complete_plan_is_used(self):
        targets, _, moved = self._targets({"a": 3.0, "b": 4.0}, ["a", "b"])
        self.assertEqual(targets, {"a": 3.0, "b": 4.0})
        self.assertFalse(moved)

    def test_plan_missing_master_variables_is_set_aside(self):
        targets, note, moved = self._targets({"a": 3.0}, ["a", "b"])
        self.assertEqual(targets, {"a": 0.0, "b": 0.0})
        self.assertIn("ignored", note)
        self.assertTrue(moved)

    def test_fresh_seed_switch_ignores_a_complete_plan(self):
        targets, _, moved = self._targets(
            {"a": 3.0, "b": 4.0}, ["a", "b"], fresh=True
        )
        self.assertEqual(targets, {"a": 0.0, "b": 0.0})
        self.assertTrue(moved)


class TestUncappedMasterBound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = pyo.SolverFactory("highs")
        if not cls.solver.available(exception_flag=False):
            raise unittest.SkipTest("HiGHS is unavailable")

    def test_inactive_cap_does_not_certify_mixed_integer_master(self):
        model = pyo.ConcreteModel()
        model.x = pyo.Var(bounds=(0, 10))
        model.z = pyo.Var(domain=pyo.Binary)
        model.requirement = pyo.Constraint(expr=model.x >= 100 * model.z)
        model.objective = pyo.Objective(expr=model.z, sense=pyo.maximize)
        register_artificial_cap(model, "x", "ub", 10)
        self.solver.solve(model)
        self.assertEqual(pyo.value(model.objective), 0)

        upper_bound, reason = _uncapped_master_upper_bound(model, self.solver)

        self.assertIsNone(reason)
        self.assertEqual(upper_bound, 1)
        self.assertEqual(model.x.ub, 10)
        self.assertEqual(pyo.value(model.z), 0)

    def test_drops_cap_dependent_theta_bound_for_uncapped_solve(self):
        model = pyo.ConcreteModel()
        model.x = pyo.Var(bounds=(0, 10))
        model.theta = pyo.Var()
        model.ThetaLowerBound = pyo.Constraint(expr=model.theta >= -10)
        model.cut = pyo.Constraint(expr=model.theta >= -model.x)
        model.original_limit = pyo.Constraint(expr=model.x <= 100)
        model.objective = pyo.Objective(expr=-model.theta, sense=pyo.maximize)
        register_artificial_cap(model, "x", "ub", 10)

        upper_bound, reason = _uncapped_master_upper_bound(model, self.solver)

        self.assertIsNone(reason)
        self.assertEqual(upper_bound, 100)
        self.assertEqual(model.x.ub, 10)
        self.assertTrue(model.ThetaLowerBound.active)

    def test_unbounded_uncapped_master_is_not_certified(self):
        model = pyo.ConcreteModel()
        model.x = pyo.Var(bounds=(0, 10))
        model.objective = pyo.Objective(expr=model.x, sense=pyo.maximize)
        register_artificial_cap(model, "x", "ub", 10)

        upper_bound, reason = _uncapped_master_upper_bound(model, self.solver)

        self.assertIsNone(upper_bound)
        self.assertIn("unbounded", reason)
        self.assertEqual(model.x.ub, 10)

    def test_state_cut_master_is_not_certified(self):
        model = pyo.ConcreteModel()
        model.x = pyo.Var(bounds=(0, 10))
        register_artificial_cap(model, "x", "ub", 10)

        upper_bound, reason = _uncapped_master_upper_bound(
            model, self.solver, has_state_cuts=True
        )

        self.assertIsNone(upper_bound)
        self.assertIn("state-conditioned", reason)
        self.assertEqual(model.x.ub, 10)

    def test_obbt_preserves_integer_domain_bounds(self):
        model = pyo.ConcreteModel()
        model.x = pyo.Var()
        model.z = pyo.Var(domain=pyo.NonNegativeIntegers, bounds=(None, 1))
        model.limit = pyo.Constraint(expr=model.x <= model.z)
        model.objective = pyo.Objective(expr=2 * model.x, sense=pyo.maximize)
        bound = obbt_upper_bound(model, model.x, self.solver)
        self.assertAlmostEqual(bound, 1)
        self.assertIs(model.z.domain, pyo.NonNegativeIntegers)
        self.assertEqual(model.z.lb, 0)


@pytest.mark.parametrize("mip_result", [
    {"feasible": True, "op_cost": 1.0, "is_mip": True},
    {"feasible": True, "op_cost": 0.0, "is_mip": True},
    {"feasible": False, "is_mip": True},
])
@pytest.mark.parametrize(("domain", "kind"), [
    (pyo.Binary, "binary"),
    (pyo.NonNegativeIntegers, "integer"),
])
def test_integral_relaxed_master_does_not_certify_integer_recourse(
    monkeypatch, tmp_path, mip_result, domain, kind
):
    if not pyo.SolverFactory("highs").available(exception_flag=False):
        pytest.skip("HiGHS is unavailable")

    class Process:
        daemon = False

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self):
            pass

    class Queue:
        def put(self, value):
            pass

    class Context:
        def Semaphore(self, *args):
            return object()

        def Queue(self):
            return Queue()

        def Process(self, **kwargs):
            return Process()

    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=domain, bounds=(None, 1))
    model.NPV = pyo.Objective(expr=2 * model.x, sense=pyo.maximize)
    messages = []
    monkeypatch.setattr(algorithms.mp, "get_context", lambda *_: Context())
    monkeypatch.setattr(
        algorithms, "BendersMemoryCoordinator", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(
        algorithms, "compute_linking_variable_bounds", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        algorithms, "_get_from_worker",
        lambda *args, **kwargs: {
            "status": "READY", "present_linking_vars": ["x"],
            "linking_vars_by_type": {
                "binary": ["x"] if kind == "binary" else [],
                "integer": ["x"] if kind == "integer" else [],
                "continuous": [],
            },
            "recourse_upper_bound": 0.0,
        },
    )

    def dispatch(keys, make_message, *args, **kwargs):
        result = {}
        for key in keys:
            message = make_message(key)
            messages.append(message)
            if message.get("command") == "MIP_INCUMBENT":
                assert model.x.domain is domain
                assert model.x.lb == 0
                result[key] = mip_result
            else:
                assert model.x.lb == 0
                point = message["planning_sol"].values["x"]
                result[key] = {
                    "feasible": True, "op_cost": 0.0, "is_mip": True,
                    "continuous_lambda": {"x": 0.0},
                    "continuous_point": {"x": point}, "theta_coeff": 1.0,
                }
        return result

    monkeypatch.setattr(algorithms, "_dispatch_window", dispatch)
    monkeypatch.setattr(algorithms, "print_convergence_graph", lambda *a, **k: None)
    setup = {
        "MaxIter": 2, "ConvTol": 1e-8, "AbsGapTol": 1e-8,
        "MaxCpuTime": 60, "StabParam": 0, "StabDynamic": False,
        "MasterDiscreteMethod": "pj_relax",
        "OperationalDiscreteMethod": "fixed_z", "SavePlan": False,
    }
    args = SimpleNamespace(
        solver="highs", solver_executable=None, n_parallel_solve=1,
        benders_skip_final_export=True,
    )
    result = algorithms.benders(
        model, None, str(tmp_path), {"sub": "sub"}, ["x"],
        setup, False, args,
    )

    assert any(msg.get("command") == "MIP_INCUMBENT" for msg in messages)
    if mip_result["feasible"] and mip_result["op_cost"] == 0:
        assert result.termination_status == "OPTIMAL"
        assert result.LB_hist[-1] == pytest.approx(2.0)
    elif mip_result["feasible"]:
        assert result.termination_status != "OPTIMAL"
        assert result.LB_hist[-1] == pytest.approx(1.0)
        assert result.UB_hist[-1] == pytest.approx(2.0)
        assert result.subop_sol["sub"]["op_cost"] == pytest.approx(1.0)
    else:
        assert result.termination_status == "INTEGER_RECOURSE"
        assert result.planning_sol is None


if __name__ == "__main__":
    unittest.main()
