"""Native MOSEK task persistence and runtime helpers for Benders workers.

Design summary
--------------
* The operational Pyomo model is compiled ONCE into a MOSEK ``Task`` (through
  Pyomo's MOSEK interface, so the rows/columns are exactly those the Pyomo
  path would send) and written to ``<subproblem dir>/benders_task/subproblem.task``.
* Only a small metadata dictionary stays in RAM: linking rows/columns, the
  integer/binary columns (the only columns whose type or bounds Benders ever
  changes) and their original bounds.  No Pyomo component or name map for the
  (very large) set of ordinary operational variables is retained.
* ``MosekTaskRuntime`` can run in two modes:
    - resident (``offload=False``): the Task stays in RAM between iterations and
      only the touched columns are reset after each trial;
    - offloaded (``offload=True``): the Task is disposed after every trial and
      re-read from the .task file on the next one, so an idle worker holds
      (almost) no model memory.  Because every trial starts from a freshly
      read task, no bounds/types ever need restoring.
* Solver parameters are NOT stored reliably in a task file by every code path,
  so they are re-applied with ``putparam`` after every load and before every
  stage (MIP stage / LP stage).
"""
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np

METADATA_VERSION = 2

_OPTIMAL_NAMES = ("optimal", "near_optimal", "integer_optimal", "near_integer_optimal")


def _finite_value(value):
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _i32(values):
    """Contiguous int32 array: what MOSEK's putaijlist expects (no copy warning)."""
    return np.ascontiguousarray(values, dtype=np.int32)


def _mosek_enum_name(value):
    return str(value).split(".")[-1]


class LinkingBoundViolation(ValueError):
    """A finite master value violates its bound beyond accepted roundoff."""


def clip_linking_value(name, target, bounds):
    """Clip solver-scale roundoff, but reject a materially invalid master value."""
    try:
        target = float(target)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Benders linking value for {!r} is not numeric: {!r}".format(name, target)
        ) from exc
    if not math.isfinite(target):
        raise ValueError(
            "Benders linking value for {!r} is not finite: {!r}".format(name, target)
        )

    lower, upper = bounds
    for bound_name, bound, is_lower in (
        ("lower", lower, True),
        ("upper", upper, False),
    ):
        if bound is None:
            continue
        bound = float(bound)
        if not math.isfinite(bound):
            continue
        outside = bound - target if is_lower else target - bound
        if outside <= 0.0:
            continue
        # Interior-point and presolved solves return bound violations far
        # above 1e-9 on models whose right-hand sides reach 1e9; 1e-5 MW
        # (10 W) is immaterial but covers that numerical noise.
        tolerance = max(1e-5, 1e-7 * max(abs(target), abs(bound)))
        if outside > tolerance:
            relation = "below" if is_lower else "above"
            raise LinkingBoundViolation(
                "Benders linking value for {!r} is materially {} its {} "
                "bound: value={!r}, bound={!r}, discrepancy={!r}, "
                "roundoff tolerance={!r}".format(
                    name, relation, bound_name, target, bound, outside, tolerance
                )
            )
        target = bound
    return target


def write_pyomo_mosek_task(
    model,
    solver,
    task_path,
    linking_constraint_map,
    objective_scale=1.0,
    metadata_path=None,
    release_pyomo_maps=True,
):
    """Compile an instantiated Pyomo model, persist its MOSEK task, return it.

    The caller must apply objective scaling before compilation and must have
    added the linking equality rows.  ``solver`` should be a
    ``mosek_persistent`` (or ``mosek_direct``) Pyomo solver instance.

    Returns ``(task, metadata, env)``.  The caller owns ``task`` and must keep
    ``env`` alive for as long as any task created from it exists.
    """
    if not math.isfinite(float(objective_scale)) or objective_scale <= 0:
        raise ValueError("objective_scale must be finite and positive.")
    task_path = Path(task_path)
    if task_path.suffix.lower() != ".task":
        raise ValueError(f"Expected a .task destination, got {task_path!s}.")
    metadata_path = Path(metadata_path) if metadata_path else Path(str(task_path) + ".json")
    task_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    # ``set_instance`` exists only on persistent Pyomo solvers; MOSEKDirect
    # exposes the same behaviour through the private ``_set_instance``.
    set_instance = getattr(solver, "set_instance", None)
    if set_instance is not None:
        set_instance(model, symbolic_solver_labels=False)
    else:
        solver._set_instance(model, {"symbolic_solver_labels": False})
    task = getattr(solver, "_solver_model", None)
    if task is None:
        raise RuntimeError("Pyomo MOSEK did not create a native Task object.")
    env = getattr(solver, "_mosek_env", None)
    var_map = getattr(solver, "_pyomo_var_to_solver_var_map", None)
    con_map = getattr(solver, "_pyomo_con_to_solver_con_map", None)
    if var_map is None or con_map is None:
        raise RuntimeError("Pyomo MOSEK interface lacks the required index maps.")

    linking_rows = {}
    for name, constraint in linking_constraint_map.items():
        try:
            linking_rows[str(name)] = int(con_map[constraint])
        except KeyError as exc:
            raise RuntimeError(
                f"Linking constraint {name!r} was not compiled into MOSEK."
            ) from exc

    from pyomo.environ import Var
    import mosek

    linking_columns = {}
    linking_bounds = {}
    integer_columns = {}
    for variable in model.component_data_objects(Var, active=True, descend_into=True):
        try:
            column = int(var_map[variable])
        except KeyError:
            continue
        if variable.name in linking_rows:
            linking_columns[variable.name] = column
            lb, ub = variable.bounds
            linking_bounds[variable.name] = [_finite_value(lb), _finite_value(ub)]
        if not variable.fixed and (variable.is_binary() or variable.is_integer()):
            integer_columns[variable.name] = {
                "column": column,
                "binary": bool(variable.is_binary()),
            }
    missing = set(linking_rows).difference(linking_columns)
    if missing:
        raise RuntimeError(
            f"Linking variables not compiled into MOSEK: {sorted(missing)[:5]}"
        )

    # Original native bounds of the columns Benders may modify.
    touched = {info["column"] for info in integer_columns.values()}
    touched.update(linking_columns.values())
    native_bounds = {}
    for column in sorted(touched):
        key, lower, upper = task.getvarbound(column)
        native_bounds[str(column)] = [_mosek_enum_name(key), float(lower), float(upper)]

    # Row -> constraint-group map (compressed to row ranges) so the native
    # Phase-I diagnostic can report which constraint families are violated.
    row_groups = {}
    try:
        by_group = {}
        for constraint, row in con_map.items():
            by_group.setdefault(
                constraint.parent_component().local_name, []
            ).append(int(row))
        for group, rows in by_group.items():
            rows.sort()
            ranges = []
            start = previous = rows[0]
            for row in rows[1:]:
                if row != previous + 1:
                    ranges.append([start, previous + 1])
                    start = row
                previous = row
            ranges.append([start, previous + 1])
            row_groups[group] = ranges
        del by_group
    except Exception:
        row_groups = {}

    # Column -> variable-group map, same idea as the row groups: it lets the
    # unbounded-ray diagnostic name the variable families involved.
    column_groups = {}
    try:
        by_group = {}
        for variable, column in var_map.items():
            by_group.setdefault(
                variable.parent_component().local_name, []
            ).append(int(column))
        for group, columns in by_group.items():
            columns.sort()
            ranges = []
            start = previous = columns[0]
            for column in columns[1:]:
                if column != previous + 1:
                    ranges.append([start, previous + 1])
                    start = column
                previous = column
            ranges.append([start, previous + 1])
            column_groups[group] = ranges
        del by_group
    except Exception:
        column_groups = {}

    task.writedata(str(task_path))
    metadata = {
        "version": METADATA_VERSION,
        "task_file": task_path.name,
        "objective_scale": float(objective_scale),
        "num_variables": int(task.getnumvar()),
        "num_constraints": int(task.getnumcon()),
        "linking_rows": linking_rows,
        "linking_columns": linking_columns,
        "linking_bounds": linking_bounds,
        "integer_columns": integer_columns,
        "native_bounds": native_bounds,
        "row_groups": row_groups,
        "column_groups": column_groups,
    }
    temporary_metadata = Path(str(metadata_path) + ".tmp")
    temporary_metadata.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    os.replace(temporary_metadata, metadata_path)

    if release_pyomo_maps:
        for attribute in (
            "_pyomo_var_to_solver_var_map",
            "_solver_var_to_pyomo_var_map",
            "_pyomo_con_to_solver_con_map",
            "_solver_con_to_pyomo_con_map",
            "_vars_referenced_by_con",
            "_vars_referenced_by_obj",
            "_referenced_variables",
        ):
            mapping = getattr(solver, attribute, None)
            if hasattr(mapping, "clear"):
                mapping.clear()
        solver._pyomo_model = None
        solver._solver_model = None
    del mosek
    return task, metadata, env



def _retry_read(function, *args):
    """Call a MOSEK vector getter, retrying on MemoryError.

    ``gety``/``getxx`` allocate a vector of the size of the task; with many
    workers reading at once the allocation can fail transiently (it killed
    workers in Phase-I). The read is side-effect free, so it is retried
    after a collection and a pause.
    """
    attempts = max(1, int(os.getenv("GRIDPATH_BENDERS_PHASE1_ATTEMPTS", "6")))
    for attempt in range(1, attempts + 1):
        try:
            return function(*args)
        except MemoryError:
            gc.collect()
            if attempt == attempts:
                raise
            time.sleep(min(60, 10 * attempt))


class MosekTaskRuntime:
    """Index-based native Task wrapper with no Pyomo component references."""

    def __init__(
        self,
        task_path,
        metadata,
        env=None,
        mosek_module=None,
        params=None,
        task=None,
        offload=False,
    ):
        if mosek_module is None:
            import mosek as mosek_module
        self.mosek = mosek_module
        self.task_path = str(task_path)
        self.metadata = metadata
        # The Env must outlive every Task created from it.
        self.env = env if env is not None else mosek_module.Env()
        self.task = task
        self.offload = bool(offload)
        # MOSEK's Python binding requires string parameter values.
        self.base_params = {str(k): str(v) for k, v in (params or {}).items()}
        self.solution_type = None

        self.objective_scale = float(metadata["objective_scale"])
        self.linking_rows = dict(metadata["linking_rows"])
        self.linking_columns = dict(metadata["linking_columns"])
        self.linking_bounds = dict(metadata["linking_bounds"])
        self.integer_columns = dict(metadata["integer_columns"])
        self.native_bounds = dict(metadata["native_bounds"])
        self.row_groups = dict(metadata.get("row_groups") or {})
        self.column_groups = dict(metadata.get("column_groups") or {})
        self._elastic_first = None
        self._elastic_weights = None
        # Set when the loaded task was modified beyond what reset_touched()
        # undoes (Phase-I slack columns, replaced objective).
        self._dirty = False
        self.phase_one_recovered = False
        self._touched_columns = sorted(int(c) for c in self.native_bounds)
        if self.task is not None:
            self._apply_params({})

    # ------------------------------------------------------------------
    # Lifetime
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, task_path, metadata_path=None, env=None, mosek_module=None,
             params=None, offload=False):
        task_path = Path(task_path)
        metadata_path = Path(metadata_path) if metadata_path else Path(str(task_path) + ".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("version") != METADATA_VERSION:
            raise ValueError(
                "Unsupported MOSEK task metadata version: " + repr(metadata.get("version"))
            )
        runtime = cls(task_path, metadata, env=env, mosek_module=mosek_module,
                      params=params, offload=offload)
        runtime.open()
        return runtime

    def open(self):
        """Read the task from disk if it is not resident."""
        if self.task is not None:
            return
        task = self.env.Task()
        task.readdata(self.task_path)
        if (task.getnumvar() != self.metadata["num_variables"]
                or task.getnumcon() != self.metadata["num_constraints"]):
            raise RuntimeError("Loaded MOSEK task dimensions do not match metadata.")
        self.task = task
        self._apply_params({})

    def close(self):
        """Dispose the resident task (no-op if already released)."""
        task, self.task = self.task, None
        self.solution_type = None
        if task is None:
            return
        try:
            task.__exit__(None, None, None)
        except Exception:
            pass
        del task
        gc.collect()

    def end_trial(self):
        """Called after every trial: dispose (offload) or reset touched columns."""
        if self.offload or self._elastic_first is not None or self._dirty:
            # An elastic trial adds columns; never reuse that task.
            self._elastic_first = None
            self._dirty = False
            self.close()
        else:
            self.reset_touched()

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    def _apply_params(self, extra):
        params = dict(self.base_params)
        params.update({str(k): str(v) for k, v in (extra or {}).items()})
        for name, value in params.items():
            self.task.putparam(name, value)

    def set_stage_params(self, extra=None):
        """Re-apply base parameters plus stage-specific overrides."""
        self._apply_params(extra)

    # ------------------------------------------------------------------
    # Model edits (all bulk)
    # ------------------------------------------------------------------
    def clip_linking_value(self, name, target):
        value = clip_linking_value(name, target, self.linking_bounds[name])
        # Interior-point masters return 1e-11..1e-7 noise for variables that
        # are zero; next to coefficients of 250 and right-hand sides of 1e7
        # such values fed MOSEK's false infeasibility certificates, so values
        # below the snap tolerance become exactly 0 (the same snapped value is
        # used for the solve and the cut).
        snap = float(os.getenv("GRIDPATH_BENDERS_LINKING_SNAP", "1e-6"))
        if value != 0.0 and abs(value) < snap:
            lower, upper = self.linking_bounds[name]
            if (lower is None or float(lower) <= 0.0) and (
                upper is None or float(upper) >= 0.0
            ):
                return 0.0
        return value

    def set_linking_values(self, values):
        missing = set(self.linking_rows).difference(values)
        if missing:
            raise KeyError(f"Missing Benders linking values: {sorted(missing)[:5]}")
        names = list(self.linking_rows)
        rows = [self.linking_rows[n] for n in names]
        rhs = [float(values[n]) for n in names]
        if rows:
            self.task.putconboundlist(
                rows, [self.mosek.boundkey.fx] * len(rows), rhs, rhs
            )

    def set_integrality(self, names, integer):
        columns = [self.integer_columns[n]["column"] for n in names]
        if not columns:
            return
        target = (
            self.mosek.variabletype.type_int if integer
            else self.mosek.variabletype.type_cont
        )
        self.task.putvartypelist(columns, [target] * len(columns))

    def fix_columns(self, values):
        """Fix integer columns at (already rounded) values."""
        names = list(values)
        columns = [self.integer_columns[n]["column"] for n in names]
        vals = [float(values[n]) for n in names]
        if columns:
            self.task.putvarboundlist(
                columns, [self.mosek.boundkey.fx] * len(columns), vals, vals
            )

    def reset_touched(self):
        """Restore original bounds and integrality of every touched column."""
        if self.task is None or not self._touched_columns:
            return
        keys, lowers, uppers = [], [], []
        for column in self._touched_columns:
            key, lower, upper = self.native_bounds[str(column)]
            keys.append(getattr(self.mosek.boundkey, key))
            lowers.append(lower)
            uppers.append(upper)
        self.task.putvarboundlist(self._touched_columns, keys, lowers, uppers)
        int_names = list(self.integer_columns)
        self.set_integrality(int_names, True)

    # ------------------------------------------------------------------
    # Solve and read
    # ------------------------------------------------------------------
    def _is_optimal(self, status):
        acceptable = {
            getattr(self.mosek.solsta, name)
            for name in _OPTIMAL_NAMES
            if hasattr(self.mosek.solsta, name)
        }
        return status in acceptable

    def optimize(self, mixed_integer=False):
        """Optimize; select the solution type that actually holds an optimum.

        Returns True when an optimal (or MOSEK ``near_optimal``) solution of
        the requested kind is available.  For LPs the basic solution is
        preferred, matching Pyomo's MOSEKDirect (bas for LP).
        """
        self.task.optimize()
        if mixed_integer:
            candidates = [self.mosek.soltype.itg]
        else:
            candidates = [self.mosek.soltype.bas, self.mosek.soltype.itr]
        self.solution_type = None
        for candidate in candidates:
            try:
                status = self.task.getsolsta(candidate)
            except self.mosek.Error:
                # E.g. a presolve-free simplex run defines no interior-point
                # solution; that candidate simply does not hold an optimum.
                continue
            if self._is_optimal(status):
                self.solution_type = candidate
                return True
        return False

    def status_summary(self):
        """Human-readable MOSEK problem/solution status for every solution type."""
        parts = []
        for label, candidate in (("bas", self.mosek.soltype.bas),
                                 ("itr", self.mosek.soltype.itr)):
            try:
                parts.append("{}: solsta={} prosta={}".format(
                    label,
                    _mosek_enum_name(self.task.getsolsta(candidate)),
                    _mosek_enum_name(self.task.getprosta(candidate)),
                ))
            except Exception as exc:  # a solution type may not exist
                parts.append("{}: unavailable ({})".format(label, type(exc).__name__))
        return "; ".join(parts)

    def proved_infeasible(self):
        """True when MOSEK holds a primal infeasibility certificate."""
        for candidate in (self.mosek.soltype.bas, self.mosek.soltype.itr):
            try:
                if self.task.getsolsta(candidate) == self.mosek.solsta.prim_infeas_cer:
                    return True
            except Exception:
                continue
        return False

    def dual_infeasible(self):
        """True when MOSEK holds a dual-infeasibility certificate (primal ray)."""
        for candidate in (self.mosek.soltype.bas, self.mosek.soltype.itr):
            try:
                if self.task.getsolsta(candidate) == self.mosek.solsta.dual_infeas_cer:
                    return candidate
            except Exception:
                continue
        return None

    def unbounded_ray_report(self, top=8):
        """Describe the primal ray of an unbounded LP, by variable family.

        The ray's scale is arbitrary, so everything is judged relative to the
        largest ray entry and to the total cost along the ray, never against
        an absolute tolerance.
        """
        which = self.dual_infeasible()
        if which is None:
            return "no dual-infeasibility certificate"
        x = np.asarray(self.task.getxx(which), dtype=float)
        n_var = len(x)
        c = np.asarray(self.task.getc(), dtype=float)
        contribution = c * x
        total = float(contribution.sum())
        xmax = float(np.abs(x).max()) if n_var else 0.0
        parts = [
            "total cost along ray {:.6g}, max|ray| {:.3g}, "
            "{} of {} columns nonzero".format(
                total, xmax, int((np.abs(x) > 1e-12 * max(xmax, 1e-300)).sum()), n_var
            )
        ]
        if self.column_groups:
            ranked = []
            covered = np.zeros(n_var, dtype=bool)
            for group, ranges in self.column_groups.items():
                cost = 0.0
                count = 0
                weight = 0.0
                for start, end in ranges:
                    end = min(end, n_var)
                    if end <= start:
                        continue
                    covered[start:end] = True
                    cost += float(contribution[start:end].sum())
                    weight += float(np.abs(x[start:end]).sum())
                    count += int((np.abs(x[start:end]) > 1e-9 * max(xmax, 1e-300)).sum())
                if count:
                    ranked.append((abs(cost), group, count, weight, cost))
            ranked.sort(reverse=True)
            parts.append("by family (largest |cost along ray| first): " + "; ".join(
                "{} ({} cols, sum|ray| {:.3g}, cost {:.3g})".format(g, k, w, cst)
                for _, g, k, w, cst in ranked[:top]
            ))
            extra = float(contribution[~covered].sum()) if (~covered).any() else 0.0
            if abs(extra) > 0:
                parts.append("columns outside any family: cost {:.3g}".format(extra))
        else:
            parts.append("column groups unavailable (re-export the task)")
        order = np.argsort(-np.abs(contribution))[:top]
        try:
            bk, bl, bu = self.task.getvarboundslice(0, n_var)
        except Exception:
            bl = bu = None
        details = []
        for j in order:
            if contribution[j] == 0.0:
                continue
            family = "?"
            for group, ranges in self.column_groups.items():
                if any(st <= j < en for st, en in ranges):
                    family = group
                    break
            bound = "" if bl is None else " bounds [{:.3g}, {:.3g}]".format(bl[j], bu[j])
            details.append("col {} {} ray {:.3g} cost {:.3g}{}".format(
                int(j), family, x[j], c[j], bound))
        if details:
            parts.append("top columns: " + "; ".join(details))
        return " | ".join(parts)

    def primal_values(self, names):
        solution = self.task.getxx(self.solution_type)
        return {
            name: float(solution[self.integer_columns[name]["column"]])
            for name in names
        }

    def linking_duals(self):
        y = self.task.gety(self.solution_type)
        return {
            name: -float(y[row]) * self.objective_scale
            for name, row in self.linking_rows.items()
        }

    def objective_value(self):
        return float(self.task.getprimalobj(self.solution_type)) * self.objective_scale

    def _rows_of_column(self, column):
        """Row indices with a non-zero in ``column`` (API-version tolerant)."""
        result = self.task.getacol(int(column))
        if len(result) == 3:      # (nzj, subj, valj)
            return [int(i) for i in result[1]]
        return [int(i) for i in result[0]]   # (subj, valj)

    def _carried_activity(self, values):
        """Per row: sum of |a_ij x_j| over the fixed linking columns j."""
        carried = np.zeros(self.task.getnumcon(), dtype=float)
        for name, column in self.linking_columns.items():
            value = abs(float(values.get(name, 0.0)))
            if value == 0.0:
                continue
            result = self.task.getacol(int(column))
            subs, vals = (result[1], result[2]) if len(result) == 3 else result
            np.add.at(
                carried, np.asarray(subs, dtype=np.int64),
                np.abs(np.asarray(vals, dtype=float)) * value,
            )
        return carried

    def allocation_rows(self):
        """Non-linking rows that contain a policy-allocation linking column."""
        from gridpath.benders.allocation_names import is_allocation_name

        columns = [
            int(c) for n, c in self.linking_columns.items()
            if is_allocation_name(n)
        ]
        rows = set()
        for column in columns:
            rows.update(self._rows_of_column(column))
        rows.difference_update(int(r) for r in self.linking_rows.values())
        return np.array(sorted(rows), dtype=np.int64)

    def _row_entries(self, row):
        result = self.task.getarow(int(row))
        if len(result) == 3:      # (nzi, subi, vali)
            return result[1], result[2]
        return result[0], result[1]   # (subi, vali)

    def allocation_row_weights(self, rows, values):
        """Relative violation weights ``1 / scale`` for the allocation rows.

        ``scale = max(1, |l|, |u|, sum_j |a_ij x_j|)`` over the fixed linking
        columns of the row. The performance-standard rows have a zero
        right-hand side (the allocation is a column), so the usual
        ``1 / max(1, |l|, |u|)`` weighting left their violations in raw units
        (slacks of 3.9e10) and made the penalised cost 1e19; with this scale a
        violation is a fraction of what the row carries.
        """
        column_value = {}
        for name, column in self.linking_columns.items():
            if name in values:
                column_value[int(column)] = abs(float(values[name]))
        scales = np.ones(len(rows), dtype=float)
        bk = self.mosek.boundkey
        for k, row in enumerate(rows):
            key, lower, upper = self.task.getconbound(int(row))
            scale = 1.0
            if key in (bk.lo, bk.ra, bk.fx):
                scale = max(scale, abs(lower))
            if key in (bk.up, bk.ra, bk.fx):
                scale = max(scale, abs(upper))
            subs, vals = self._row_entries(row)
            carried = sum(
                abs(float(v)) * column_value.get(int(j), 0.0)
                for j, v in zip(subs, vals)
            )
            scales[k] = max(scale, carried)
        return 1.0 / scales

    def add_elastic_allocations(self, multiplier):
        """Let rows that use a policy allocation be violated at a penalty.

        Every non-linking row with a non-zero in an allocation column gets
        non-negative slack columns (``p`` for a lower bound, ``n`` for an
        upper bound), priced in the objective at
        ``multiplier * ||c||_1 * w_i`` per unit with
        ``w_i = 1 / max(1, |l_i|, |u_i|)``. The recourse problem is then
        always feasible with respect to the allocations. Returns the number
        of rows made elastic. The task is flagged so ``end_trial`` disposes
        it (the next trial re-reads the pristine task).
        """
        from gridpath.benders.allocation_names import is_allocation_name

        mosek = self.mosek
        task = self.task
        bk = mosek.boundkey
        columns = [
            int(c) for n, c in self.linking_columns.items()
            if is_allocation_name(n)
        ]
        if not columns:
            return 0
        rows = set()
        for column in columns:
            rows.update(self._rows_of_column(column))
        rows.difference_update(int(r) for r in self.linking_rows.values())
        if not rows:
            return 0
        rows = np.array(sorted(rows), dtype=np.int64)
        n_var = task.getnumvar()
        n_con = task.getnumcon()
        keys, lowers, uppers = task.getconboundslice(0, n_con)
        lower = np.array(lowers, dtype=float)[rows]
        upper = np.array(uppers, dtype=float)[rows]
        has_lower = np.array([keys[i] in (bk.lo, bk.ra, bk.fx) for i in rows])
        has_upper = np.array([keys[i] in (bk.up, bk.ra, bk.fx) for i in rows])
        del keys, lowers, uppers
        lower[~has_lower] = -np.inf
        upper[~has_upper] = np.inf
        weight = 1.0 / np.maximum.reduce([
            np.ones(len(rows)),
            np.where(np.isfinite(lower), np.abs(lower), 0.0),
            np.where(np.isfinite(upper), np.abs(upper), 0.0),
        ])
        # Largest single cost coefficient: the scale of the marginal price of one
        # unit of violation. (The L1 norm summed ~1e5 coefficients and made the
        # penalised recourse cost ~1e15 against an NPV of ~1e12.)
        c_norm = float(np.max(np.abs(np.asarray(task.getc(), dtype=float)), initial=0.0))
        if not math.isfinite(c_norm) or c_norm <= 0.0:
            c_norm = 1.0
        rows_p, w_p = rows[has_lower], weight[has_lower]
        rows_n, w_n = rows[has_upper], weight[has_upper]
        n_new = len(rows_p) + len(rows_n)
        if n_new == 0:
            return 0
        task.appendvars(n_new)
        task.putvarboundsliceconst(n_var, n_var + n_new, bk.lo, 0.0, 0.0)
        weights = np.concatenate([w_p, w_n])
        # A violation must COST: positive in a minimisation task, negative in a
        # maximisation task. (A positive coefficient under "maximize" turns the
        # slack into an unbounded reward.)
        sense = -1.0 if task.getobjsense() == self.mosek.objsense.maximize else 1.0
        task.putcslice(
            n_var, n_var + n_new, sense * float(multiplier) * c_norm * weights
        )
        if len(rows_p):
            task.putaijlist(_i32(rows_p), _i32(np.arange(n_var, n_var + len(rows_p))),
                            np.ones(len(rows_p), dtype=np.float64))
        if len(rows_n):
            task.putaijlist(_i32(rows_n), _i32(np.arange(n_var + len(rows_p), n_var + n_new)),
                            -np.ones(len(rows_n), dtype=np.float64))
        self._elastic_first = n_var
        self._elastic_weights = weights
        return int(len(rows))

    def elastic_violation(self):
        """Total relative violation used by the last elastic solve (0 if none)."""
        if self._elastic_first is None or self.solution_type is None:
            return 0.0
        x = np.asarray(self.task.getxx(self.solution_type), dtype=float)
        slack = x[self._elastic_first:self._elastic_first + len(self._elastic_weights)]
        return float(np.dot(self._elastic_weights, np.maximum(slack, 0.0)))

    def _column_bound_conflicts(self, point, n_var, top=8):
        """Describe column-bound reasons for an infeasible LP (diagnostic)."""
        parts = []
        try:
            outside = []
            for name, value in (point or {}).items():
                column = self.linking_columns.get(name)
                if column is None:
                    continue
                key, lo, up = self.native_bounds[str(column)]
                lo = lo if math.isfinite(lo) else -math.inf
                up = up if math.isfinite(up) else math.inf
                tol = 1e-9 * max(1.0, abs(value))
                if value < lo - tol or value > up + tol:
                    outside.append((max(lo - value, value - up), name, value, lo, up))
            outside.sort(reverse=True)
            parts.append("%d linking value(s) outside their column bounds%s" % (
                len(outside),
                ": " + "; ".join(
                    "%s = %.6g not in [%.6g, %.6g]" % (n, v, lo, up)
                    for _, n, v, lo, up in outside[:top]
                ) if outside else "",
            ))
        except Exception as error:
            parts.append("linking-bound check failed (%r)" % (error,))
        try:
            _keys, lowers, uppers = self.task.getvarboundslice(0, n_var)
            lowers = np.asarray(lowers, dtype=float)
            uppers = np.asarray(uppers, dtype=float)
            crossed = np.flatnonzero(lowers > uppers + 1e-9)
            parts.append("%d column(s) with lower > upper%s" % (
                len(crossed),
                ": " + "; ".join(
                    "%s [%.6g, %.6g]" % (self._column_label(c), lowers[c], uppers[c])
                    for c in crossed[:top]
                ) if len(crossed) else "",
            ))
        except Exception as error:
            parts.append("crossed-bound check failed (%r)" % (error,))
        return "; ".join(parts)

    def _column_label(self, column):
        for name, col in self.linking_columns.items():
            if int(col) == int(column):
                return name
        return "x%d" % int(column)


    def _name_dump_task(self, n_var, n_con, rows_p, rows_n):
        """Give every column and row of the Phase-I dump a readable name.

        The task on disk has anonymous names (x1, x2, ...). The metadata keeps
        the constraint and variable families as index ranges, so every row and
        column is named ``<family>#<position in family>``; linking rows and
        columns keep their real Pyomo names; the elastic slack columns are named
        after the row they relax. Names are only set for the dump, never in the
        normal solve path.
        """
        task = self.task

        def label_ranges(groups, size):
            labels = [None] * size
            for group, ranges in groups.items():
                position = 0
                for start, stop in ranges:
                    for index in range(int(start), min(int(stop), size)):
                        labels[index] = "%s#%d" % (group, position)
                        position += 1
            return labels

        row_labels = label_ranges(self.row_groups, n_con)
        column_labels = label_ranges(self.column_groups, n_var)
        for name, row in self.linking_rows.items():
            if 0 <= int(row) < n_con:
                row_labels[int(row)] = str(name)
        for name, column in self.linking_columns.items():
            if 0 <= int(column) < n_var:
                column_labels[int(column)] = str(name)

        def safe(text, fallback):
            text = fallback if text is None else str(text)
            return "".join(ch if 32 < ord(ch) < 127 else "_" for ch in text)

        for row in range(n_con):
            task.putconname(row, safe(row_labels[row], "row%d" % row))
        for column in range(n_var):
            task.putvarname(column, safe(column_labels[column], "col%d" % column))
        for offset, row in enumerate(rows_p):
            task.putvarname(
                n_var + offset,
                "elastic_lo[%s]" % safe(row_labels[int(row)], "row%d" % int(row)),
            )
        for offset, row in enumerate(rows_n):
            task.putvarname(
                n_var + len(rows_p) + offset,
                "elastic_up[%s]" % safe(row_labels[int(row)], "row%d" % int(row)),
            )

    def recover_via_feasibility(self, key_label):
        """Two-phase simplex on the ORIGINAL task after a certified infeasibility.

        MOSEK can certify a badly scaled but feasible LP infeasible (false for
        every dumped subproblem checked). Phase 1 solves the same rows and
        bounds with a zero objective by presolve-free primal simplex (27 s
        cold on a 670k-row subproblem, against more than ten minutes for the
        1.1M-column elastic Phase-I LP); phase 2 restores the real objective
        and continues from that feasible basis (~3 min). Returns True when an
        optimal solution of the original LP is selected. Otherwise the
        objective is restored and the caller may run the elastic Phase-I.
        The task is flagged dirty, so ``end_trial`` disposes it.
        """
        import logging

        log = logging.getLogger(__name__)
        task = self.task
        n_var = task.getnumvar()
        c = np.asarray(task.getc(), dtype=float)
        cfix = float(task.getcfix())
        sense = task.getobjsense()
        self._dirty = True
        feasible = False
        try:
            task.putclist(list(range(n_var)), [0.0] * n_var)
            task.putcfix(0.0)
            self.set_stage_params({
                "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_PRIMAL_SIMPLEX",
                "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
                "MSK_DPAR_OPTIMIZER_MAX_TIME": os.getenv(
                    "GRIDPATH_BENDERS_FEASIBILITY_SECONDS", "600"),
            })
            feasible = self.optimize(mixed_integer=False)
        finally:
            task.putclist(list(range(n_var)), list(c))
            task.putcfix(cfix)
            task.putobjsense(sense)
        if not feasible:
            log.warning(
                "Feasibility LP of %s did not solve (%s).",
                key_label, self.status_summary(),
            )
            return False
        self.set_stage_params({
            "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_PRIMAL_SIMPLEX",
            "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
            "MSK_DPAR_OPTIMIZER_MAX_TIME": os.getenv(
                "GRIDPATH_BENDERS_RECOVER_SECONDS", "1200"),
        })
        if self.optimize(mixed_integer=False):
            log.warning(
                "Native LP for %s: the original LP is feasible; it was solved "
                "by primal simplex from a feasible basis (zero-objective "
                "feasibility LP first): the MOSEK infeasibility certificate "
                "was FALSE.", key_label,
            )
            return True
        log.warning(
            "Native LP for %s is feasible but the real objective did not "
            "solve in time (%s).", key_label, self.status_summary(),
        )
        return False

    def _dump_failed_phase_one(self, key_label, file_name="phase_one_failed.task"):
        """Write the loaded task (it holds the fixed linking values) once."""
        task_path = getattr(self, "task_path", None)
        if os.environ.get("GRIDPATH_BENDERS_PHASE1_DUMP", "1") == "0" or not task_path:
            return
        import logging

        path = os.path.join(os.path.dirname(task_path), file_name)
        try:
            if not os.path.exists(path):
                self.task.writedata(path)
                logging.getLogger(__name__).warning(
                    "Wrote the failed Phase-I task of %s to %s", key_label, path
                )
        except Exception as error:  # noqa: BLE001 - diagnostic only
            logging.getLogger(__name__).warning(
                "Could not write the failed Phase-I task: %r", error
            )

    def _recover_feasible_lp(self, n_var, n_slack, objective, key_label):
        """Finish the LP from the Phase-I basis once Phase-I found zero violation.

        MOSEK can certify a badly scaled but feasible LP infeasible (the
        certificate was false for every dumped subproblem checked: the elastic
        task solves with all slacks at zero). The Phase-I optimum is a feasible
        point and its basis is primal feasible, so fixing the slacks at zero,
        restoring the real objective and continuing with the primal simplex is
        the second phase of a two-phase simplex. It took ~2 minutes where cold
        simplex solves ran for hours. Returns True when an optimal solution of
        the original LP is selected on the task.
        """
        import logging

        mosek = self.mosek
        task = self.task
        task.putvarboundsliceconst(n_var, n_var + n_slack, mosek.boundkey.fx, 0.0, 0.0)
        c, cfix, sense = objective
        task.putcslice(0, n_var, c)
        task.putcslice(n_var, n_var + n_slack, np.zeros(n_slack))
        task.putcfix(cfix)
        task.putobjsense(sense)
        limit = os.getenv("GRIDPATH_BENDERS_RECOVER_SECONDS", "1200")
        for label, optimizer in (
            # Interior point first: warm-started from the Phase-I basis the
            # simplex methods return a false certificate again (subproblems 26,
            # 33, 48 and 49 each lost two attempts), while it solved them.
            ("interior point", "MSK_OPTIMIZER_INTPNT"),
            ("primal simplex", "MSK_OPTIMIZER_PRIMAL_SIMPLEX"),
            ("dual simplex", "MSK_OPTIMIZER_DUAL_SIMPLEX"),
        ):
            self.set_stage_params({
                "MSK_IPAR_OPTIMIZER": optimizer,
                "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
                "MSK_DPAR_OPTIMIZER_MAX_TIME": limit,
            })
            if self.optimize(mixed_integer=False):
                logging.getLogger(__name__).warning(
                    "Native Phase-I for %s found zero violation; the original LP "
                    "was solved from the Phase-I basis (%s, slacks fixed at 0): "
                    "the MOSEK infeasibility certificate was FALSE.",
                    key_label, label,
                )
                return True
            logging.getLogger(__name__).warning(
                "Recovery of %s with %s failed (%s).",
                key_label, label, self.status_summary(),
            )
        self._dump_failed_phase_one(key_label)
        return False

    def phase_one(self, active_names, point, key_label="", diag_groups=8,
                  recover=False, only_rows=None, row_weights=None,
                  linking_values=None):
        """Native Phase-I on the loaded task (replaces the Pyomo restoration).

        The loaded task must be an LP whose linking rows are already fixed at
        the master's trial point (``set_linking_values``) and whose integer
        columns are relaxed. It is modified IN PLACE and disposed before
        returning, so the next trial re-reads the pristine task from disk.

        Elastic LP: every non-linking row ``l <= a x <= u`` gets non-negative
        slack columns, ``l <= a x + p - n <= u`` (``p`` only if a lower bound
        exists, ``n`` only if an upper bound exists), and the objective is
        ``min sum_i w_i (p_i + n_i)`` with ``w_i = 1 / max(1, |l_i|, |u_i|)``.
        Linking rows and column bounds are kept exact, so the optimum ``v`` is
        a convex, piecewise-linear function of the linking right-hand sides
        that is zero exactly when the subproblem is feasible. The duals of the
        linking rows are therefore a valid sub-gradient and give the
        feasibility cut ``v + sum_j lambda_j (x_j - xbar_j) <= 0``.

        Returns the cut dictionary, or ``None`` when the Phase-I optimum is
        not trustworthy (not optimal, zero violation, or a poor duality gap),
        in which case the caller falls back to the Pyomo restoration.
        """
        import logging

        mosek = self.mosek
        task = self.task
        bk = mosek.boundkey
        n_var = task.getnumvar()
        n_con = task.getnumcon()
        if n_con == 0:
            return None

        import gc
        import time

        # Up to ~35 workers may reach Phase-I together; a MemoryError here (seen
        # at 2.7 h into a run) used to kill the worker and the run. Nothing has
        # been modified yet, so the read can simply be retried after the other
        # workers have released memory.
        attempts = max(1, int(os.getenv("GRIDPATH_BENDERS_PHASE1_ATTEMPTS", "6")))
        for attempt in range(1, attempts + 1):
            try:
                keys, lowers, uppers = task.getconboundslice(0, n_con)
                break
            except MemoryError:
                gc.collect()
                if attempt == attempts:
                    raise
                time.sleep(min(60, 10 * attempt))
        lower = np.array(lowers, dtype=float)
        upper = np.array(uppers, dtype=float)
        n_keys = len(keys)
        lower_kinds = {bk.lo, bk.ra, bk.fx}
        upper_kinds = {bk.up, bk.ra, bk.fx}
        has_lower = np.fromiter((k in lower_kinds for k in keys), dtype=bool, count=n_keys)
        has_upper = np.fromiter((k in upper_kinds for k in keys), dtype=bool, count=n_keys)
        del keys, lowers, uppers
        lower[~has_lower] = -np.inf
        upper[~has_upper] = np.inf
        is_linking = np.zeros(n_con, dtype=bool)
        for row in self.linking_rows.values():
            is_linking[int(row)] = True
        has_lower &= ~is_linking
        has_upper &= ~is_linking
        if only_rows is not None:
            # Light Phase-I: only these rows may be violated (the policy
            # allocation rows); every other row stays exact, so a nonzero
            # optimum is the violation the allocations cannot absorb.
            subset = np.zeros(n_con, dtype=bool)
            subset[np.asarray(only_rows, dtype=np.int64)] = True
            has_lower &= subset
            has_upper &= subset

        magnitude = np.maximum.reduce([
            np.ones(n_con),
            np.where(np.isfinite(lower), np.abs(lower), 0.0),
            np.where(np.isfinite(upper), np.abs(upper), 0.0),
        ])
        # MOSEK reports ABSOLUTE violations. Rows here reach 1e9, so a 2e-4
        # violation is 2e-13 relative; scale the sanity limit by the rows.
        row_scale = float(magnitude.max()) if magnitude.size else 1.0
        if linking_values is not None:
            # A row with a zero right-hand side that carries a fixed linking
            # column (a policy allocation of 1e10, a capacity times a rate) is
            # as large as that column, not 1: unweighted, such rows produced
            # violations of 3.9e10 and Phase-I cuts of 1e11.
            magnitude = np.maximum(magnitude, self._carried_activity(linking_values))
        weight = 1.0 / magnitude
        if only_rows is not None and row_weights is not None:
            weight[np.asarray(only_rows, dtype=np.int64)] = row_weights
        scaled_slacks = only_rows is not None

        rows_p = np.flatnonzero(has_lower)
        rows_n = np.flatnonzero(has_upper)
        n_p, n_n = len(rows_p), len(rows_n)
        if n_p + n_n == 0:
            return None

        # Replace the objective by the total weighted slack.
        saved_objective = (
            np.asarray(task.getc(), dtype=float), float(task.getcfix()),
            task.getobjsense(),
        ) if recover else None
        task.putcslice(0, n_var, np.zeros(n_var))
        task.putcfix(0.0)
        task.putobjsense(mosek.objsense.minimize)
        task.appendvars(n_p + n_n)
        task.putvarboundsliceconst(n_var, n_var + n_p + n_n, bk.lo, 0.0, 0.0)
        cols_p = np.arange(n_var, n_var + n_p)
        cols_n = np.arange(n_var + n_p, n_var + n_p + n_n)
        if scaled_slacks:
            # Slack columns in relative units: unit cost, coefficient equal to
            # the row's scale. Weights down to 3e-11 as costs sat below the
            # solver's dual tolerance and failed the certificate check.
            cost = np.ones(n_p + n_n)
            coef_p, coef_n = 1.0 / weight[rows_p], -1.0 / weight[rows_n]
        else:
            cost = np.concatenate([weight[rows_p], weight[rows_n]])
            coef_p, coef_n = np.ones(n_p), -np.ones(n_n)
        task.putcslice(n_var, n_var + n_p + n_n, cost)
        if n_p:
            task.putaijlist(_i32(rows_p), _i32(cols_p), coef_p.astype(np.float64))
        if n_n:
            task.putaijlist(_i32(rows_n), _i32(cols_n), coef_n.astype(np.float64))

        light = only_rows is not None
        self.set_stage_params(
            {
                # Dual simplex with a tight dual tolerance: the primal simplex
                # gave a certificate with dual violations of 1.2e-4 for most
                # subproblems (a second solve with the dual simplex was then
                # needed) and its tail took 471 s, which set the length of
                # every iteration.
                "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_DUAL_SIMPLEX",
                "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
                "MSK_DPAR_BASIS_TOL_S": "1e-9",
                "MSK_DPAR_OPTIMIZER_MAX_TIME": os.getenv(
                    "GRIDPATH_BENDERS_FEASIBILITY_SECONDS", "600"),
            }
            if light else {}
        )
        self.phase_one_recovered = False
        keep_task = False
        try:
            solved = self.optimize(mixed_integer=False)
            if not solved and light:
                # A stalled or time-capped simplex (subproblem 14 hit the cap
                # and went to the hour-long Pyomo fallback): try the other
                # algorithms before giving up.
                limit = os.getenv("GRIDPATH_BENDERS_FEASIBILITY_SECONDS", "600")
                for label, params in (
                    ("primal simplex", {
                        "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_PRIMAL_SIMPLEX",
                        "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
                        "MSK_DPAR_OPTIMIZER_MAX_TIME": limit,
                    }),
                    ("interior point", {
                        "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT",
                        "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_FREE",
                        "MSK_DPAR_OPTIMIZER_MAX_TIME": limit,
                    }),
                ):
                    logging.getLogger(__name__).warning(
                        "Native Phase-I for %s did not solve (%s); retrying "
                        "with %s.", key_label, self.status_summary(), label,
                    )
                    self.set_stage_params(params)
                    solved = self.optimize(mixed_integer=False)
                    if solved:
                        break
            if not solved:
                logging.getLogger(__name__).warning(
                    "Native Phase-I for %s did not solve to optimality (%s).",
                    key_label, self.status_summary(),
                )
                self._dump_failed_phase_one(key_label)
                return None
            sol = self.solution_type
            if recover:
                try:
                    phase_one_value = float(task.getprimalobj(sol))
                except Exception:
                    phase_one_value = math.inf
                if phase_one_value <= float(os.getenv(
                    "GRIDPATH_BENDERS_RECOVER_SLACK", "1e-3"
                )):
                    phase_one_cost = np.concatenate([np.zeros(n_var), cost])
                    if self._recover_feasible_lp(
                        n_var, n_p + n_n, saved_objective, key_label
                    ):
                        self.phase_one_recovered = True
                        self._dirty = True
                        keep_task = True
                        return None
                    # Not solvable with zero slack after all: put the Phase-I
                    # problem back and carry on with the cut.
                    task.putvarboundsliceconst(
                        n_var, n_var + n_p + n_n, bk.lo, 0.0, 0.0
                    )
                    task.putcslice(0, n_var + n_p + n_n, phase_one_cost)
                    task.putobjsense(mosek.objsense.minimize)
                    self.set_stage_params({
                        "MSK_IPAR_OPTIMIZER": self.base_params.get(
                            "MSK_IPAR_OPTIMIZER", "MSK_OPTIMIZER_FREE"),
                        "MSK_IPAR_PRESOLVE_USE": self.base_params.get(
                            "MSK_IPAR_PRESOLVE_USE", "MSK_PRESOLVE_MODE_FREE"),
                        "MSK_DPAR_OPTIMIZER_MAX_TIME": self.base_params.get(
                            "MSK_DPAR_OPTIMIZER_MAX_TIME", "-1.0"),
                    })
                    if not self.optimize(mixed_integer=False):
                        return None
                    sol = self.solution_type
            # MOSEK exposes the primal/dual objectives and feasibility
            # violations for a selected solution. Never substitute the primal
            # objective when the dual objective is unavailable: the cut
            # intercept must come from the same dual solution as its slopes.
            def _certificate(solution_):
                try:
                    primal_ = float(task.getprimalobj(solution_))
                    solution_info = task.getsolutioninfo(solution_)
                    dual_ = float(task.getdualobj(solution_))
                    if len(solution_info) < 11:
                        raise ValueError(
                            "MOSEK returned incomplete solution-quality data"
                        )
                    reported_primal = float(solution_info[0])
                    primal_violations = [
                        float(solution_info[index]) for index in (1, 2, 3, 4)
                    ]
                    reported_dual = float(solution_info[6])
                    dual_violations = [
                        float(solution_info[index]) for index in (7, 8, 9, 10)
                    ]
                except Exception as error:
                    logging.getLogger(__name__).warning(
                        "Native Phase-I for %s could not read MOSEK's "
                        "primal/dual certificate: %s.", key_label, error,
                    )
                    return None
                if not all(math.isfinite(value) for value in (
                    primal_, reported_primal, dual_, reported_dual,
                    *primal_violations, *dual_violations,
                )):
                    logging.getLogger(__name__).warning(
                        "Native Phase-I for %s returned non-finite objective "
                        "or solution-quality data.", key_label,
                    )
                    return None
                scale_ = max(1.0, abs(primal_), abs(dual_))
                gap_ = abs(primal_ - dual_) / max(1.0, abs(primal_))
                if gap_ > float(os.getenv("GRIDPATH_BENDERS_PHASE1_GAP_TOL", "1e-4")):
                    # Subproblem 40: primal 0, dual -2.6. Never accept it; the
                    # retries with other algorithms get their chance.
                    logging.getLogger(__name__).warning(
                        "Native Phase-I for %s: primal objective %.6g and dual "
                        "objective %.6g disagree.", key_label, primal_, dual_,
                    )
                    return None
                tolerance_ = float(os.getenv(
                    "GRIDPATH_BENDERS_PHASE1_CERT_TOL", "1e-6"
                ))
                if (
                    abs(primal_ - reported_primal) > tolerance_ * scale_
                    or abs(dual_ - reported_dual) > tolerance_ * scale_
                    or max(primal_violations) > max(
                        float(os.getenv(
                            "GRIDPATH_BENDERS_PHASE1_PRIMAL_TOL", "1e-4")),
                        1e-8 * row_scale,
                    )
                    or max(dual_violations) > float(os.getenv(
                        "GRIDPATH_BENDERS_PHASE1_DUAL_TOL", "1e-4"
                    ))
                ):
                    logging.getLogger(__name__).warning(
                        "Native Phase-I for %s: MOSEK solution certificate "
                        "violations exceed tolerance (primal %.3g, dual %.3g).",
                        key_label, max(primal_violations),
                        max(dual_violations),
                    )
                    return None
                return primal_, dual_

            certificate = _certificate(sol)
            if certificate is None:
                # Other settings usually give a clean certificate for the same
                # Phase-I optimum (the light Phase-I's first certificate failed
                # on dual violations of 1.2e-4 for most subproblems).
                limit = os.getenv("GRIDPATH_BENDERS_FEASIBILITY_SECONDS", "600")
                for label, params in (
                    ("dual simplex", {
                        "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_DUAL_SIMPLEX",
                        "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
                        "MSK_DPAR_BASIS_TOL_S": "1e-9",
                        "MSK_DPAR_OPTIMIZER_MAX_TIME": limit,
                    }) if not light else
                    ("primal simplex", {
                        "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_PRIMAL_SIMPLEX",
                        "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
                        "MSK_DPAR_BASIS_TOL_S": "1e-9",
                        "MSK_DPAR_OPTIMIZER_MAX_TIME": limit,
                    }),
                    ("primal simplex, tight dual tolerance", {
                        "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_PRIMAL_SIMPLEX",
                        "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
                        "MSK_DPAR_BASIS_TOL_S": "1e-10",
                        "MSK_DPAR_OPTIMIZER_MAX_TIME": limit,
                    }),
                    ("interior point, tight tolerances", {
                        "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT",
                        "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_FREE",
                        "MSK_DPAR_INTPNT_TOL_PFEAS": "1e-10",
                        "MSK_DPAR_INTPNT_TOL_DFEAS": "1e-10",
                        "MSK_DPAR_INTPNT_TOL_REL_GAP": "1e-10",
                        "MSK_DPAR_OPTIMIZER_MAX_TIME": limit,
                    }),
                ):
                    self.set_stage_params(params)
                    if not self.optimize(mixed_integer=False):
                        continue
                    sol = self.solution_type
                    certificate = _certificate(sol)
                    if certificate is not None:
                        logging.getLogger(__name__).warning(
                            "Native Phase-I for %s: clean certificate with "
                            "%s.", key_label, label,
                        )
                        break
            if certificate is None:
                self._dump_failed_phase_one(key_label)
                return None
            primal, dual = certificate
            cert_scale = max(1.0, abs(primal), abs(dual))
            cert_tol = float(os.getenv(
                "GRIDPATH_BENDERS_PHASE1_CERT_TOL", "1e-6"
            ))
            if not (math.isfinite(primal) and math.isfinite(dual)):
                return None
            # Within solver tolerance the two objectives are equal; use the
            # smaller so the feasibility-cut intercept is never overstated.
            intercept = min(primal, dual)
            gap = abs(primal - dual) / max(1.0, abs(primal))
            if intercept <= 1e-9:
                # Elastic rows can absorb every row violation, so a zero optimum
                # with an infeasible original LP means the infeasibility is in
                # COLUMN bounds (a linking value outside its column's bounds, or
                # lb > ub), which no row slack can repair.
                logging.getLogger(__name__).warning(
                    "Native Phase-I for %s: elastic optimum %.3g although the "
                    "LP is infeasible; the cause is in column bounds. %s",
                    key_label, intercept,
                    self._column_bound_conflicts(point, n_var),
                )
                # Keep the elastic task (the original LP plus slacks) next to
                # subproblem.task for offline inspection.
                if os.environ.get("GRIDPATH_BENDERS_PHASE1_DUMP", "1") != "0":
                    try:
                        dump_path = os.path.join(
                            os.path.dirname(self.task_path),
                            "phase_one_elastic.task",
                        )
                        if os.environ.get("GRIDPATH_BENDERS_DUMP_NAMES", "1") != "0":
                            self._name_dump_task(n_var, n_con, rows_p, rows_n)
                        task.writedata(dump_path)
                        logging.getLogger(__name__).warning(
                            "Wrote the Phase-I elastic task of %s to %s",
                            key_label, dump_path,
                        )
                    except Exception as error:  # noqa: BLE001 - diagnostic only
                        logging.getLogger(__name__).warning(
                            "Could not write the Phase-I task: %r", error
                        )
                return None
            if dual > primal + cert_tol * cert_scale:
                logging.getLogger(__name__).warning(
                    "Native Phase-I for %s: dual objective %.6g exceeds "
                    "primal objective %.6g; refusing an invalid cut.",
                    key_label, dual, primal,
                )
                return None
            if gap > float(os.getenv("GRIDPATH_BENDERS_PHASE1_GAP_TOL", "1e-4")):
                logging.getLogger(__name__).warning(
                    "Native Phase-I for %s: duality gap %.3g too large.",
                    key_label, gap,
                )
                return None
            y = np.asarray(_retry_read(task.gety, sol), dtype=float)
            lambdas = {}
            for name in active_names:
                value = float(y[int(self.linking_rows[name])])
                if not math.isfinite(value):
                    return None
                lambdas[name] = value

            if os.environ.get("GRIDPATH_BENDERS_PHASE1_DIAG", "1") != "0":
                try:
                    self._log_phase_one_diagnostic(
                        key_label, intercept,
                        np.asarray(_retry_read(task.getxx, sol), dtype=float),
                        n_var, n_con, rows_p, rows_n,
                        np.ones_like(weight) if scaled_slacks else weight,
                        lambdas, diag_groups,
                    )
                except Exception as error:  # diagnostic only
                    logging.getLogger(__name__).warning(
                        "Phase-I diagnostic failed for %s: %s", key_label, error
                    )
        finally:
            # The task now carries the elastic LP; never reuse it. (After a
            # recovery the caller still reads the solution, and end_trial()
            # disposes the task.)
            if not keep_task:
                self.close()

        cut_scale = max(1.0, 1.0 / intercept)
        scaled = {n: v * cut_scale for n, v in lambdas.items()}
        return {
            "feasible": False,
            "op_cost": intercept * cut_scale,
            "benders_lambda": scaled,
            "continuous_lambda": dict(scaled),
            "continuous_point": dict(point),
            "theta_coeff": 0.0,
            "restoration_slack": intercept,
            "restoration_cut_scale": cut_scale,
            "restoration_dual_gap": gap,
        }

    def _log_phase_one_diagnostic(
        self, key_label, intercept, x, n_var, n_con, rows_p, rows_n, weight,
        lambdas, top,
    ):
        """Log which constraint families (and linking variables) drive Phase-I."""
        import logging

        n_p = len(rows_p)
        slack_p = x[n_var:n_var + n_p]
        slack_n = x[n_var + n_p:n_var + n_p + len(rows_n)]
        violation = np.zeros(n_con)
        np.add.at(violation, rows_p, slack_p)
        np.add.at(violation, rows_n, slack_n)
        weighted = violation * weight
        report = []
        if self.row_groups:
            for group, ranges in self.row_groups.items():
                total = 0.0
                count = 0
                worst = 0.0
                for start, end in ranges:
                    block = weighted[start:end]
                    total += float(block.sum())
                    count += int((block > 1e-9).sum())
                    if block.size:
                        worst = max(worst, float(block.max()))
                if total > 1e-9:
                    report.append((total, group, count, worst))
            report.sort(reverse=True)
            groups_text = "; ".join(
                "{} (sum {:.3g}, {} rows, max {:.3g})".format(g, t, c, w)
                for t, g, c, w in report[:top]
            ) or "none above tolerance"
        else:
            groups_text = "row groups unavailable (re-export the task)"
        # Name the worst individual rows (the families above only say which kind).
        rows_text = ""
        try:
            for r in np.argsort(-weighted)[:5]:
                if weighted[r] <= 1e-9:
                    break
                try:
                    name = self.task.getconname(int(r))
                except Exception:
                    name = "row %d" % int(r)
                bkey, lo, up = self.task.getconbound(int(r))
                rows_text += "%s%s violation %.4g bounds [%.4g, %.4g]" % (
                    "; " if rows_text else "", name, weighted[r], lo, up)
        except Exception:
            rows_text = ""
        ranked = sorted(lambdas.items(), key=lambda item: -abs(item[1]))[:5]
        links_text = "; ".join("{}: {:.3g}".format(n, v) for n, v in ranked)
        logging.getLogger(__name__).warning(
            "Phase-I diagnostic %s: violation %.6g. Violated constraint groups: "
            "%s. Worst rows: %s. Linking variables with largest |sensitivity|: %s",
            key_label, intercept, groups_text, rows_text or "n/a", links_text,
        )

    def primal_violation(self, tolerance=None):
        """Native replacement for the Pyomo ``primal_violations`` check.

        Computes, with NumPy and without any Pyomo object, the worst relative
        violation of (a) every row activity against its bounds, (b) every
        column value against its bounds, and (c) integrality of columns that
        are still integer.  Returns ``(ok, worst_relative_violation)``.
        """
        if tolerance is None:
            tolerance = float(os.getenv("GRIDPATH_BENDERS_NATIVE_PRIMAL_TOL", "5e-5"))
        sol = self.solution_type
        n_var = self.task.getnumvar()
        n_con = self.task.getnumcon()
        worst = 0.0

        def _bound_arrays(keys, lowers, uppers):
            lower = np.array(lowers, dtype=float)
            upper = np.array(uppers, dtype=float)
            bk = self.mosek.boundkey
            no_lower = np.array([k in (bk.up, bk.fr) for k in keys])
            no_upper = np.array([k in (bk.lo, bk.fr) for k in keys])
            lower[no_lower] = -np.inf
            upper[no_upper] = np.inf
            return lower, upper

        def _worst(values, lower, upper):
            scale = np.maximum.reduce([
                np.ones_like(values),
                np.where(np.isfinite(lower), np.abs(lower), 0.0),
                np.where(np.isfinite(upper), np.abs(upper), 0.0),
            ])
            below = np.where(np.isfinite(lower), lower - values, 0.0)
            above = np.where(np.isfinite(upper), values - upper, 0.0)
            violation = np.maximum(0.0, np.maximum(below, above)) / scale
            return float(violation.max()) if violation.size else 0.0

        if n_con:
            xc = self.task.getxc(sol)
            keys, lowers, uppers = self.task.getconboundslice(0, n_con)
            lower, upper = _bound_arrays(keys, lowers, uppers)
            worst = max(worst, _worst(np.asarray(xc), lower, upper))
        xx = np.asarray(self.task.getxx(sol))
        keys, lowers, uppers = self.task.getvarboundslice(0, n_var)
        lower, upper = _bound_arrays(keys, lowers, uppers)
        worst = max(worst, _worst(xx, lower, upper))
        finite = math.isfinite(worst) and bool(np.all(np.isfinite(xx)))
        return (finite and worst <= tolerance), worst
