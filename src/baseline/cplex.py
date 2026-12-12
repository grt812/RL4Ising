import math
import os
import networkx as nx
from docplex.mp.model import Model
from .utils import float_to_binary


def extract_result(model, x, time_limit):
    statuses = {
        1: "optimal",
        101: "optimal",
        102: "optimal",
        11: "time_limit",
        25: "time_limit",
        107: "time_limit",
        108: "time_limit",
        131: "time_limit",
        132: "time_limit",
        13: "interrupted",
        113: "interrupted",
        114: "interrupted",
        3: "infeasible",
        103: "infeasible",
        2: "unbounded",
        118: "unbounded",
        4: "infeasible_or_unbounded",
        119: "infeasible_or_unbounded",
        None: "error",
    }

    details = model.solve_details
    result = {
        "status": statuses.get(details.status_code, "limit"),
        "objective": None,
        "bound": details.best_bound,
        "duration": details.time,
        "time_limit": time_limit,
        "gap": None,
        "bits": None,
    }

    if result["bound"] is not None and not math.isfinite(result["bound"]):
        result["bound"] = None

    solution = model.solution
    if solution is not None:
        result["objective"] = model.objective_value
        result["gap"] = details.mip_relative_gap
        result["bits"] = "".join([float_to_binary(v.solution_value) for v in x])
        if result["gap"] is not None and not math.isfinite(result["gap"]):
            result["gap"] = None

    return result


def solve(graph, time_limit=3600, log_path=None, verbose=False):
    nodes = len(list(graph.nodes))
    J = nx.to_numpy_array(graph)

    model = Model("maxcut_qubo")
    try:
        x = model.binary_var_list(nodes)
        objective = model.sum(
            -J[i, j] * (2 * x[i] - 1) * (2 * x[j] - 1)
            for i in range(nodes)
            for j in range(i + 1, nodes)
            if J[i, j] != 0.0
        )
        model.minimize(objective)
        model.set_time_limit(time_limit)
        model.parameters.mip.tolerances.mipgap = 0.0

        log_output = str(log_path) if log_path is not None else verbose
        try:
            model.solve(log_output=log_output)
        except Exception as exc:
            msg = str(exc).lower()
            if (
                "1016" in msg
                or "promotional" in msg
                or "size limit" in msg
                or "license" in msg
            ):
                return {
                    "status": "license_error",
                    "objective": None,
                    "bound": None,
                    "duration": None,
                    "time_limit": time_limit,
                    "gap": None,
                    "bits": None,
                }
            raise

        if verbose and log_path is not None and os.path.exists(log_path):
            with open(log_path, "r") as f:
                print(f.read(), end="")

        return extract_result(model, x, time_limit)
    finally:
        model.end()
