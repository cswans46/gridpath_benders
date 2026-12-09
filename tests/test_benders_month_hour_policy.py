"""Regression tests for month-hour policy decomposition in Benders."""

import sqlite3
import unittest
from types import SimpleNamespace
from unittest import mock

from pyomo.environ import ConcreteModel, Constraint, Set

from gridpath.auxiliary.module_organisation import define_benders_modules
from gridpath.benders import operational_model_creation as operational
from gridpath.run_scenario import ScenarioKey


class TestBendersMonthHourPolicy(unittest.TestCase):
    def setUp(self):
        operational._cached_subproblems_by_period.cache_clear()

    def tearDown(self):
        operational._cached_subproblems_by_period.cache_clear()

    @staticmethod
    def make_operational_model(period=2030):
        model = ConcreteModel()
        model.POLICIES_ZONE_PRDS_MONTH_HOURS_WITH_REQ = Set(
            dimen=5,
            initialize=[("policy", "zone", period, 1, 8)],
        )
        model.Policy_Month_Hour_Requirement_Constraint = Constraint(
            model.POLICIES_ZONE_PRDS_MONTH_HOURS_WITH_REQ,
            rule=lambda *_: (0, 0, 0),
        )
        return model

    @staticmethod
    def parsed_arguments():
        return SimpleNamespace(
            database="scenario.sqlite",
            scenario_id=12,
            scenario="scenario",
        )

    def load_temporal_mapping(self, subproblems):
        conn = sqlite3.connect(":memory:")
        conn.execute(
            """
            CREATE TABLE inputs_temporal (
                temporal_scenario_id INTEGER,
                stage_id INTEGER,
                spinup_or_lookahead INTEGER,
                period INTEGER,
                subproblem_id INTEGER,
                timepoint_weight REAL
            )
            """
        )
        conn.executemany(
            "INSERT INTO inputs_temporal VALUES (?, ?, ?, ?, ?, ?)",
            [
                (42, 1, 0, period, subproblem, 1.0)
                for period, subproblem in subproblems
            ]
            + [
                (42, 1, 1, 2030, 99, 1.0),
                (42, 2, 0, 2030, 100, 1.0),
            ],
        )
        return conn

    def test_reads_global_temporal_mapping_without_worker_component(self):
        modules = define_benders_modules(
            ["system.policy.benders_policy_constraint"]
        )
        self.assertIn(
            "system.policy.benders_policy_constraint", modules["Investment"]
        )
        self.assertNotIn(
            "system.policy.benders_policy_constraint", modules["Operational"]
        )

        conn = self.load_temporal_mapping([(2030, 1), (2030, 2)])
        with (
            mock.patch.object(
                operational, "connect_to_database", return_value=conn
            ),
            mock.patch.object(
                operational,
                "get_scenario_id_and_name",
                return_value=(7, "scenario"),
            ),
            mock.patch.object(
                operational,
                "SubScenarios",
                return_value=SimpleNamespace(TEMPORAL_SCENARIO_ID=42),
            ),
        ):
            model = self.make_operational_model()
            with self.assertRaisesRegex(ValueError, "periods: 2030"):
                operational._reject_unsupported_month_hour_policy_decomposition(
                    model, self.parsed_arguments(), "1"
                )

    def test_allows_a_single_temporal_subproblem_across_stochastic_keys(self):
        conn = self.load_temporal_mapping(
            [(2030, 1), (2040, 1), (2040, 2)]
        )
        with (
            mock.patch.object(
                operational, "connect_to_database", return_value=conn
            ) as connect,
            mock.patch.object(
                operational,
                "get_scenario_id_and_name",
                return_value=(7, "scenario"),
            ),
            mock.patch.object(
                operational,
                "SubScenarios",
                return_value=SimpleNamespace(TEMPORAL_SCENARIO_ID=42),
            ),
        ):
            keys = [
                ScenarioKey("1", "1", "1", "1", "1"),
                ScenarioKey("2", "3", "4", "1", "1"),
            ]
            for _key in keys:
                operational._reject_unsupported_month_hour_policy_decomposition(
                    self.make_operational_model(),
                    self.parsed_arguments(),
                    _key.stage,
                )

        self.assertEqual(connect.call_count, 1)

    def test_rejects_missing_period_mapping_entry(self):
        conn = self.load_temporal_mapping([(2040, 1)])
        with (
            mock.patch.object(
                operational, "connect_to_database", return_value=conn
            ),
            mock.patch.object(
                operational,
                "get_scenario_id_and_name",
                return_value=(7, "scenario"),
            ),
            mock.patch.object(
                operational,
                "SubScenarios",
                return_value=SimpleNamespace(TEMPORAL_SCENARIO_ID=42),
            ),
        ):
            with self.assertRaisesRegex(
                ValueError, "mapping contains no entry for that period"
            ):
                operational._reject_unsupported_month_hour_policy_decomposition(
                    self.make_operational_model(),
                    self.parsed_arguments(),
                    "1",
                )

    def test_skips_mapping_query_when_no_month_hour_rows(self):
        model = ConcreteModel()
        model.POLICIES_ZONE_PRDS_MONTH_HOURS_WITH_REQ = Set(dimen=5)
        model.Policy_Month_Hour_Requirement_Constraint = Constraint(
            model.POLICIES_ZONE_PRDS_MONTH_HOURS_WITH_REQ
        )
        with mock.patch.object(
            operational, "_get_subproblems_by_period"
        ) as get_mapping:
            operational._reject_unsupported_month_hour_policy_decomposition(
                model, self.parsed_arguments(), "1"
            )
        get_mapping.assert_not_called()


if __name__ == "__main__":
    unittest.main()
