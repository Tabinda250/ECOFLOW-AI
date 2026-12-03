"""
modules/route_optimizer.py
EcoFlow AI — optimized Google OR-Tools TSP route solver with cached distance matrices
"""

from functools import lru_cache
import numpy as np
import streamlit as st
from math import radians, cos, sin, asin, sqrt
from typing import List, Tuple, Dict, Any

try:
    import ortools
    from ortools.constraint_solver import routing_enums_pb2, pywrapcp
    ORTOOLS_AVAILABLE = True
    ORTOOLS_VERSION = getattr(ortools, "__version__", "Installed")
except ImportError:
    ORTOOLS_AVAILABLE = False
    ORTOOLS_VERSION = "Unavailable"


FIRST_SOLUTION_MAP = {
    "PATH_CHEAPEST_ARC": "PATH_CHEAPEST_ARC",
    "SAVINGS": "SAVINGS",
    "SWEEP": "SWEEP",
    "AUTOMATIC": "AUTOMATIC",
}

METAHEURISTIC_MAP = {
    "GUIDED_LOCAL_SEARCH": "GUIDED_LOCAL_SEARCH",
    "SIMULATED_ANNEALING": "SIMULATED_ANNEALING",
    "TABU_SEARCH": "TABU_SEARCH",
    "AUTOMATIC": "AUTOMATIC",
}


# ---------------------------------------------------------------------------
# Distance utilities (cached by canonical location/coordinate key)
# ---------------------------------------------------------------------------

def haversine_km(coord1: Tuple[float, float], coord2: Tuple[float, float]) -> float:
    """Haversine straight-line great-circle distance in km between two (lat, lon) pairs."""
    R = 6371.0
    lat1, lon1 = radians(coord1[0]), radians(coord1[1])
    lat2, lon2 = radians(coord2[0]), radians(coord2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    a = min(1.0, max(0.0, a))
    return 2.0 * R * asin(sqrt(a))


@lru_cache(maxsize=128)
def _compute_distance_matrix_cached(
    coords_tuple: Tuple[Tuple[float, float], ...],
) -> Tuple[Tuple[float, ...], ...]:
    """LRU-cached symmetric Haversine matrix computation for an ordered coordinate tuple."""
    n = len(coords_tuple)
    # Vectorized NumPy Haversine matrix calculation
    arr = np.radians(np.asarray(coords_tuple, dtype=np.float64))
    lats = arr[:, 0:1]
    lons = arr[:, 1:2]
    dlat = lats - lats.T
    dlon = lons - lons.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lats) * np.cos(lats.T) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    dist = 2.0 * 6371.0 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(dist, 0.0)
    return tuple(tuple(float(x) for x in row) for row in dist)


def compute_distance_matrix(
    locations: List[str],
    coords_dict: Dict[str, Tuple[float, float]],
) -> np.ndarray:
    """Return an n×n symmetric Haversine distance matrix (km), cached when coordinates are unchanged."""
    coords_key = tuple(
        (round(float(coords_dict[loc][0]), 6), round(float(coords_dict[loc][1]), 6))
        for loc in locations
    )
    cached_rows = _compute_distance_matrix_cached(coords_key)
    return np.asarray(cached_rows, dtype=np.float64)


def compute_route_distance(
    route_names: List[str],
    locations: List[str],
    distance_matrix: np.ndarray,
) -> float:
    """
    Compute exact total Haversine distance (km) for an ordered sequence of route stops
    using the floating-point distance matrix so original and optimized tours are 100% consistent.
    """
    if len(route_names) <= 1:
        return 0.0
    loc_to_idx = {loc: idx for idx, loc in enumerate(locations)}
    total = 0.0
    for a, b in zip(route_names[:-1], route_names[1:]):
        total += float(distance_matrix[loc_to_idx[a]][loc_to_idx[b]])
    return round(total, 3)


# ---------------------------------------------------------------------------
# Priority helpers
# ---------------------------------------------------------------------------

def get_priority_locations(
    predictions_dict: Dict[str, float],
    threshold: float = 5.0,
) -> List[Tuple[str, float]]:
    """Return all locations sorted by predicted waste descending."""
    return sorted(predictions_dict.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------------------------
# TSP Solver
# ---------------------------------------------------------------------------

def optimize_route_ortools(
    locations: List[str],
    distance_matrix: np.ndarray,
    depot_index: int = 0,
    first_solution_strategy: str = "PATH_CHEAPEST_ARC",
    local_search_metaheuristic: str = "GUIDED_LOCAL_SEARCH",
    time_limit_seconds: int = 3,
) -> Tuple[List[str], float, str, str]:
    """
    Solve the single-vehicle Traveling Salesperson Problem (TSP) starting and ending at `depot_index`.

    Returns:
        (optimized_route_names, total_distance_km, solver_engine_label, solver_type)

    `solver_type` is strictly one of:
        - "ortools"          : Solved via Google OR-Tools RoutingModel (N >= 3)
        - "direct_roundtrip" : Exact 2-location direct round trip (N == 2)
        - "single_stop"      : 0 or 1 location
        - "fallback"         : Nearest-neighbour heuristic fallback (OR-Tools unavailable or failed)
    """
    n = len(locations)
    if n <= 1:
        return list(locations), 0.0, "Single Location (No Transit Required)", "single_stop"

    depot_idx = int(depot_index) if 0 <= int(depot_index) < n else 0

    if n == 2:
        other_idx = 1 if depot_idx == 0 else 0
        route = [locations[depot_idx], locations[other_idx], locations[depot_idx]]
        dist = compute_route_distance(route, locations, distance_matrix)
        return route, dist, "Direct Two-Location Round Trip (Exact)", "direct_roundtrip"

    if not ORTOOLS_AVAILABLE:
        route, dist = _nearest_neighbor(locations, distance_matrix, depot_index=depot_idx)
        return route, dist, "Nearest-Neighbour Fallback (Google OR-Tools Not Installed)", "fallback"

    # Scale to integers (10000 = 0.1 meter precision with rounding)
    scale = 10000
    int_matrix = [
        [int(round(float(distance_matrix[i][j]) * scale)) for j in range(n)]
        for i in range(n)
    ]

    manager = pywrapcp.RoutingIndexManager(n, 1, depot_idx)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_idx: int, to_idx: int) -> int:
        return int_matrix[manager.IndexToNode(from_idx)][manager.IndexToNode(to_idx)]

    transit_id = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_id)

    params = pywrapcp.DefaultRoutingSearchParameters()
    fs_name = FIRST_SOLUTION_MAP.get(first_solution_strategy, "PATH_CHEAPEST_ARC")
    ls_name = METAHEURISTIC_MAP.get(local_search_metaheuristic, "GUIDED_LOCAL_SEARCH")
    params.first_solution_strategy = getattr(
        routing_enums_pb2.FirstSolutionStrategy,
        fs_name,
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
    )
    params.local_search_metaheuristic = getattr(
        routing_enums_pb2.LocalSearchMetaheuristic,
        ls_name,
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
    )

    # For small campus graphs (<= 20 nodes), metaheuristics converge to the exact optimum in < 30 ms;
    # setting solution_limit + capped ms budget avoids burning seconds of idle wall-clock time.
    max_ms = max(100, int(time_limit_seconds) * 1000)
    if n <= 20:
        params.solution_limit = 60
        params.time_limit.FromMilliseconds(min(max_ms, 250))
    else:
        params.time_limit.seconds = max(1, int(time_limit_seconds))

    solution = routing.SolveWithParameters(params)

    if solution:
        route: List[str] = []
        index = routing.Start(0)
        while not routing.IsEnd(index):
            route.append(locations[manager.IndexToNode(index)])
            index = solution.Value(routing.NextVar(index))
        route.append(locations[manager.IndexToNode(index)])

        total_km = compute_route_distance(route, locations, distance_matrix)
        engine = f"Google OR-Tools v{ORTOOLS_VERSION} ({fs_name} + {ls_name})"
        return route, total_km, engine, "ortools"
    else:
        route, dist = _nearest_neighbor(locations, distance_matrix, depot_index=depot_idx)
        return route, dist, "Nearest-Neighbour Fallback (OR-Tools Returned No Solution)", "fallback"


def _nearest_neighbor(
    locations: List[str],
    matrix: np.ndarray,
    depot_index: int = 0,
) -> Tuple[List[str], float]:
    """Greedy nearest-neighbour TSP heuristic starting and ending at depot_index."""
    n = len(locations)
    visited = [False] * n
    route_idx = [depot_index]
    visited[depot_index] = True

    for _ in range(n - 1):
        last = route_idx[-1]
        nearest = min(
            (j for j in range(n) if not visited[j]),
            key=lambda j: matrix[last][j],
        )
        route_idx.append(nearest)
        visited[nearest] = True

    route_idx.append(depot_index)
    route_names = [locations[i] for i in route_idx]
    total = compute_route_distance(route_names, locations, matrix)
    return route_names, total


# ---------------------------------------------------------------------------
# Comparison & Cached Solver Wrapper
# ---------------------------------------------------------------------------

def build_original_route(locations: List[str], depot_index: int = 0) -> List[str]:
    """Return the sequential unoptimized closed tour starting and ending at depot_index."""
    n = len(locations)
    if n <= 1:
        return list(locations)
    depot_idx = int(depot_index) if 0 <= int(depot_index) < n else 0
    return [locations[depot_idx]] + [locations[i] for i in range(n) if i != depot_idx] + [locations[depot_idx]]


def compute_original_route_distance(
    locations: List[str],
    distance_matrix: np.ndarray,
    depot_index: int = 0,
) -> float:
    """Compute exact sequential (unoptimized) closed tour distance starting and ending at depot_index."""
    orig_route = build_original_route(locations, depot_index=depot_index)
    return compute_route_distance(orig_route, locations, distance_matrix)


def format_route_results(
    orig_locs: List[str],
    opt_route: List[str],
    orig_dist: float,
    opt_dist: float,
    solver_engine: str,
    solver_type: str = "ortools",
    depot_name: str = "",
) -> Dict[str, Any]:
    """Build a structured, transparent results dict comparing original vs optimized routes."""
    depot_idx = orig_locs.index(depot_name) if depot_name in orig_locs else 0
    original_closed_route = build_original_route(orig_locs, depot_index=depot_idx)
    saved = round(orig_dist - opt_dist, 3)
    pct = round((saved / orig_dist) * 100.0, 1) if orig_dist > 0 else 0.0

    is_ortools = (solver_type == "ortools") and ORTOOLS_AVAILABLE
    is_direct_roundtrip = solver_type == "direct_roundtrip"
    is_fallback = solver_type == "fallback"

    return {
        "depot":                     orig_locs[depot_idx] if orig_locs else "",
        "original_route":            original_closed_route,
        "optimized_route":           opt_route,
        "original_distance_km":      round(float(orig_dist), 3),
        "optimized_distance_km":     round(float(opt_dist), 3),
        "distance_saved_km":         saved,
        "percentage_reduction":      pct,
        "solver_used":               solver_engine,
        "solver_type":               solver_type,
        "is_ortools":                is_ortools,
        "is_direct_roundtrip":       is_direct_roundtrip,
        "is_fallback":               is_fallback,
        "ortools_available":         ORTOOLS_AVAILABLE,
        "ortools_version":           ORTOOLS_VERSION,
        "vehicle_capacity_enforced": False,
        "note": (
            "Distances are straight-line Haversine great-circle estimates between simulated demonstration "
            "campus coordinates, not actual road travel distances. Vehicle payload capacity constraints "
            "(CVRP) are not enforced in the current TSP model and are planned as a future enhancement."
        ),
    }


@st.cache_data(show_spinner=False, max_entries=32)
def solve_route_cached(
    locations_tuple: Tuple[str, ...],
    coords_tuple: Tuple[Tuple[float, float], ...],
    depot_name: str,
    first_solution_strategy: str = "PATH_CHEAPEST_ARC",
    local_search_metaheuristic: str = "GUIDED_LOCAL_SEARCH",
    time_limit_seconds: int = 3,
) -> Dict[str, Any]:
    """
    Cached end-to-end route solver keyed on exact locations, coordinates, depot, and solver settings.
    Recomputes automatically whenever any input changes.
    """
    locs_list = list(locations_tuple)
    coords_dict = {loc: coord for loc, coord in zip(locs_list, coords_tuple)}
    depot_idx = locs_list.index(depot_name) if depot_name in locs_list else 0
    dist_matrix = compute_distance_matrix(locs_list, coords_dict)
    orig_dist = compute_original_route_distance(locs_list, dist_matrix, depot_index=depot_idx)
    opt_route, opt_dist, solver_engine, solver_type = optimize_route_ortools(
        locs_list,
        dist_matrix,
        depot_index=depot_idx,
        first_solution_strategy=first_solution_strategy,
        local_search_metaheuristic=local_search_metaheuristic,
        time_limit_seconds=time_limit_seconds,
    )
    return format_route_results(
        locs_list,
        opt_route,
        orig_dist,
        opt_dist,
        solver_engine=solver_engine,
        solver_type=solver_type,
        depot_name=locs_list[depot_idx],
    )
