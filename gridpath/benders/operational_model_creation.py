from pyomo.environ import AbstractModel
from pyomo.core.expr.visitor import identify_variables,identify_components
from pyomo.environ import Expression, Param,Set,Var
from pyomo.core.expr.visitor import identify_variables, identify_components
from functools import lru_cache
import os
from pyomo.common.collections import ComponentSet
import csv
from db.common_functions import connect_to_database
from gridpath.auxiliary.db_interface import get_scenario_id_and_name
from gridpath.auxiliary.scenario_chars import SubScenarios
from gridpath.benders.soc_allocation import (
    stor_soc_allocation_targets,
)

def define_linking_vars(m):

    investment_exprs = [
        "Capacity_MW",
        "Tx_Min_Capacity_MW",
        "Tx_Max_Capacity_MW",
        "TxNewLin_Capacity_MW",
        "Energy_Storage_Capacity_MWh",
        # Other capacity-dependent expressions that operations can use.
        # Scanned only if the expression exists in the model.
        "Hyb_Gen_Capacity_MW",
        "Hyb_Stor_Capacity_MW",
        "Energy_MWh",
        "Fuel_Production_Capacity_FuelUnitPerHour",
        "Fuel_Release_Capacity_FuelUnitPerHour",
        "Fuel_Storage_Capacity_FuelUnit",
    ]

    budgeted_policy_components = (
        "CARBON_CAP_ALLOCATION",
        "PERIOD_ENERGY_TARGET_ALLOCATION",
        "PERFORMANCE_STANDARD_MWH_ALLOCATION",
        "PERFORMANCE_STANDARD_MW_ALLOCATION",
        "BENDERS_CARBON_CREDIT_DEMAND_ALLOCATION",
        "BENDERS_CARBON_CREDIT_SUPPLY_ALLOCATION",
        "BENDERS_CARBON_CREDIT_GENERATED_TOTAL",
        "BENDERS_PROJECT_CARBON_CREDIT_ABSOLUTE_THRESHOLD_ALLOCATION",
        "TRANSMISSION_TARGET_POS_DIR_MIN_ALLOCATION",
        "TRANSMISSION_TARGET_POS_DIR_MAX_ALLOCATION",
        "TRANSMISSION_TARGET_NEG_DIR_MIN_ALLOCATION",
        "TRANSMISSION_TARGET_NEG_DIR_MAX_ALLOCATION",
        "FUEL_BURN_MIN_ABS_ALLOCATION",
        "FUEL_BURN_MAX_ABS_ALLOCATION",
        "CAP_FACTOR_MIN_ALLOCATION",
        "CAP_FACTOR_MAX_ALLOCATION",
        "GENERIC_POLICY_ALLOCATION",
        "STOR_START_SOC_ALLOCATION",
        "STOR_END_SOC_ALLOCATION",
    )
    
    investment_vars = [
        component_name
        for component_name in budgeted_policy_components
        if hasattr(m, component_name)
    ]

    linking_vars = set()

    # Variables identified through investment expressions
    for expr_name in investment_exprs:

        expr_component = getattr(m, expr_name, None)
        if expr_component is None:
            continue

        if expr_component.is_indexed():
            expressions = (
                expr_component[i].expr
                for i in expr_component
            )
        else:
            expressions = [expr_component.expr]

        for expr in expressions:

            for var in identify_variables(expr):
                linking_vars.add(var.name)

    # Explicitly add all VarData objects belonging to
    # policy allocation variables.
    for var_name in investment_vars:

        var_component = getattr(m, var_name)

        if var_component.is_indexed():

            for var in var_component.values():
                linking_vars.add(var.name)

        else:
            linking_vars.add(var_component.name)

    return sorted(linking_vars)

def create_operational_problem_benders(
        scenario_directory,
        key,
        dynamic_components,
        multi_stage,
        parsed_arguments,
):
    from gridpath.run_scenario import (
        set_up_gridpath_modules,
        create_abstract_model,
        load_scenario_data,
        create_problem_instance,
        fix_variables
    )

    """
    :param scenario_directory: the main scenario directory
    :param subproblem: the horizon subproblem name
    :param stage: the stage subproblem name
    :param parsed_arguments: the user-defined script arguments
    :return: modules_to_use (list of module names used in scenario),
        loaded_modules (Python objects), dynamic_inputs (the populated
        dynamic components class), instance (the problem instance), results
        (the optimization results)

    This method creates the problem instance for each Benders subproblem through multi-
    processing.

    """

    # No chan   ge in operational model structure between subproblems.
    # Therefore, use wholistic design.
    model = AbstractModel()

    # Here, we need to identify the subproblems as being operational subproblems
    # and not the master problem since the master problem reuses infrastructure for
    # generating the abstractmodel.
    model._is_benders_subproblem = True

    modules_to_use, loaded_modules = set_up_gridpath_modules(
        scenario_directory=scenario_directory,
        multi_stage=multi_stage,
        parsed_arguments=parsed_arguments
    )

    # if not hasattr(model, "CARBON_CAP_ZONE_PERIODS_WITH_CARBON_CAP"):
    #     model.CARBON_CAP_ZONE_PERIODS_WITH_CARBON_CAP = Set(
    #         dimen=2,
    #         initialize=_get_carbon_cap_zone_periods(
    #             scenario_directory,
    #             key.weather,
    #             key.hydro,
    #             key.availability,
    #             key.subproblem,
    #             key.stage,
    #         ),
    #     )

    create_abstract_model(
        model,
        dynamic_components,
        loaded_modules["Operational"],
        scenario_directory,
        key.weather,
        key.hydro,
        key.availability,
        key.subproblem,
        key.stage,
        temporal_subproblems=None
    )

    scenario_data_benders = load_scenario_data(
        model,
        dynamic_components,
        loaded_modules["Operational"],
        scenario_directory,
        key.weather,
        key.hydro,
        key.availability,
        # Change this to be only one subproblem and loop over it to build a dictionary of scenario_data.
        key.subproblem,
        key.stage,
    )

    instance = create_problem_instance(model, scenario_data_benders)

    # Fix variables if modules request so
    instance = fix_variables(
        instance,
        dynamic_components,
        scenario_directory,
        key.weather,
        key.hydro,
        key.availability,
        key.subproblem,
        key.stage,
        loaded_modules["Operational"],
    )

    _reject_unsupported_month_hour_policy_decomposition(
        instance, parsed_arguments, key.stage
    )

    return instance


@lru_cache(maxsize=32)
def _cached_subproblems_by_period(
    db_path, scenario_id, scenario_name, stage_id, periods
):
    """Load required period mappings once per process and scenario stage."""
    conn = connect_to_database(db_path=db_path)
    try:
        c = conn.cursor()
        resolved_scenario_id, _ = get_scenario_id_and_name(
            scenario_id_arg=scenario_id,
            scenario_name_arg=scenario_name,
            c=c,
            script="get_scenario_inputs",
        )
        subscenarios = SubScenarios(conn=conn, scenario_id=resolved_scenario_id)
        period_placeholders = ", ".join("?" for _ in periods)
        rows = c.execute(
            f"""
            SELECT period, subproblem_id
            FROM inputs_temporal
            WHERE temporal_scenario_id = ?
              AND stage_id = ?
              AND spinup_or_lookahead = 0
              AND period IN ({period_placeholders})
            GROUP BY period, subproblem_id
            """,
            (
                subscenarios.TEMPORAL_SCENARIO_ID,
                stage_id,
                *periods,
            ),
        ).fetchall()
    finally:
        conn.close()

    subproblems_by_period = {}
    for period, subproblem_id in rows:
        subproblems_by_period.setdefault(int(period), set()).add(
            str(subproblem_id)
        )
    return tuple(
        (period, tuple(sorted(subproblems)))
        for period, subproblems in sorted(subproblems_by_period.items())
    )


def _get_subproblems_by_period(parsed_arguments, stage, periods):
    stage_id = int(1 if stage == "" else stage)
    periods = tuple(sorted({int(period) for period in periods}))
    if not periods:
        return {}
    return dict(
        _cached_subproblems_by_period(
            str(parsed_arguments.database),
            parsed_arguments.scenario_id,
            parsed_arguments.scenario,
            stage_id,
            periods,
        )
    )


def _reject_unsupported_month_hour_policy_decomposition(
    instance, parsed_arguments, stage
):
    """Reject multi-subproblem month-hour policies that lack exact allocation."""
    constraints = getattr(
        instance, "Policy_Month_Hour_Requirement_Constraint", None
    )
    if constraints is None or len(constraints) == 0:
        return

    # benders_policy_constraint is loaded into the investment model, not the
    # operational model. Query the shared temporal mapping instead of relying
    # on SUBPROBLEMS_BY_PERIOD being present on this model. Weather, hydro,
    # and availability iterations reuse this temporal mapping; they are
    # separate operating cases, not additional pieces of a period.
    periods = {int(period) for _, _, period, _, _ in constraints}
    subproblems_by_period = _get_subproblems_by_period(
        parsed_arguments, stage, periods
    )

    unsupported_periods = set()
    for _, _, period, _, _ in constraints:
        try:
            subproblems = subproblems_by_period[int(period)]
        except KeyError:
            raise ValueError(
                "Cannot safely use Benders with generic-policy month-hour "
                f"requirements in period {period}: the operational "
                "subproblem mapping contains no entry for that period."
            )
        if len(subproblems) > 1:
            unsupported_periods.add(period)

    if unsupported_periods:
        periods = ", ".join(sorted(map(str, unsupported_periods)))
        raise ValueError(
            "Benders is not supported for generic-policy month-hour "
            f"requirements spanning multiple operational subproblems "
            f"(periods: {periods}). These requirements are currently "
            "enforced in full in each subproblem; month-hour contributions "
            "can include period-level capacity-based terms, and shortage "
            "penalties are period-wide, so splitting the target without "
            "decomposing both would change the model. Run this case without "
            "Benders."
        )


def _get_carbon_cap_zone_periods(
        scenario_directory,
        weather_iteration,
        hydro_iteration,
        availability_iteration,
        subproblem,
        stage,
):
    filename = os.path.join(
        scenario_directory,
        weather_iteration,
        hydro_iteration,
        availability_iteration,
        str(subproblem),
        stage,
        "inputs",
        "carbon_cap.tab",
    )

    def initialize(model):
        with open(filename, "r") as f:
            reader = csv.DictReader(f, delimiter="\t")

            for row in reader:
                yield (
                    row["carbon_cap_zone"],
                    int(row["period"]),
                )

    return initialize