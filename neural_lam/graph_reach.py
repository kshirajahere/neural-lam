"""Measure how far information travels through a graph-based model.

A graph-based model can only use what its message passing carries to a grid
point, so the graph and the number of GNN layers decide which parts of the
domain a forecast can depend on at all. This is known before any training, and
no amount of training changes it.

For a graph and a model configuration this module computes, from the edges
alone:

- the grid points that can influence a prediction within one model step, and
  the fastest moving signal this allows for,
- the number of autoregressive steps until information from the boundary reaches
  each interior grid point,
- the share of the boundary that is close enough to the interior to be used,
- grid points that the graph fails to connect to the mesh.

What is measured is an upper limit on what a model can use. Being within reach
does not imply that a trained model makes use of the information.

Run ``python -m neural_lam.graph_reach --help`` for the command-line interface.
"""

# Standard library
import dataclasses
import math
import os
from argparse import (
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    BooleanOptionalAction,
)
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import NamedTuple

# Third-party
import matplotlib.figure
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import scipy.sparse
import scipy.spatial
import torch
import xarray as xr

# Local
from . import utils, vis
from .config import ModelConfig, load_config_and_datastore
from .datastore.base import BaseDatastore

EARTH_RADIUS = 6_371_000.0  # m

# Number of grid points whose reach is propagated at the same time
TARGET_CHUNK_SIZE = 256

# Node sets that messages are passed between, in addition to the mesh levels.
# The grid is represented by two sets, as it is only read from at the start of a
# model step and only written to at the end of it.
GRID_INPUT = "grid_input"
GRID_OUTPUT = "grid_output"


class GraphEdges(NamedTuple):
    """
    Edges of a graph, as one boolean matrix per set of edges.

    All matrices have shape ``(num_receivers, num_senders)`` and are True where
    there is an edge. The lists hold one matrix per mesh level (``m2m``) or per
    pair of adjacent mesh levels (``mesh_up`` and ``mesh_down``), starting from
    the bottom level.
    """

    g2m: scipy.sparse.csr_matrix
    m2g: scipy.sparse.csr_matrix
    m2m: list[scipy.sparse.csr_matrix]
    mesh_up: list[scipy.sparse.csr_matrix]
    mesh_down: list[scipy.sparse.csr_matrix]


class Hop(NamedTuple):
    """Message passing along one set of edges, from one node set to another."""

    sender: str
    receiver: str
    edges: scipy.sparse.csr_matrix


# Hops in the same stage happen at the same time, so information moves along
# each of them once. Stages follow after each other.
Stages = list[list[Hop]]


def _to_matrix(
    edge_index: torch.Tensor, num_senders: int, num_receivers: int
) -> scipy.sparse.csr_matrix:
    """
    Convert an edge index to a boolean matrix.

    Parameters
    ----------
    edge_index : torch.Tensor
        Sender and receiver of each edge, shape ``(2, num_edges)``.
    num_senders : int
        Number of nodes that edges can start from.
    num_receivers : int
        Number of nodes that edges can end at.

    Returns
    -------
    scipy.sparse.csr_matrix
        Matrix of shape ``(num_receivers, num_senders)``.
    """
    senders, receivers = edge_index.numpy()
    return scipy.sparse.csr_matrix(
        (np.ones(len(senders), dtype=bool), (receivers, senders)),
        shape=(num_receivers, num_senders),
    )


def load_graph_edges(datastore: BaseDatastore, graph_name: str) -> GraphEdges:
    """
    Load the edges of a graph that has been created for a datastore.

    Parameters
    ----------
    datastore : BaseDatastore
        The datastore that the graph was created for.
    graph_name : str
        Name of the graph, as given when creating it.

    Returns
    -------
    GraphEdges
        The edges of the graph.
    """
    hierarchical, graph = utils.load_graph(
        graph_dir_path=os.path.join(datastore.root_path, "graph", graph_name),
        mesh_node_features_scaling=1.0,  # Node features are not used here
    )
    if hierarchical:
        m2m_edge_index = list(graph["m2m_edge_index"])
        level_sizes = [len(level) for level in graph["mesh_static_features"]]
    else:
        m2m_edge_index = [graph["m2m_edge_index"]]
        level_sizes = [len(graph["mesh_static_features"])]
    num_grid_nodes = datastore.num_grid_points

    return GraphEdges(
        g2m=_to_matrix(graph["g2m_edge_index"], num_grid_nodes, level_sizes[0]),
        m2g=_to_matrix(graph["m2g_edge_index"], level_sizes[0], num_grid_nodes),
        m2m=[
            _to_matrix(edge_index, size, size)
            for edge_index, size in zip(m2m_edge_index, level_sizes)
        ],
        mesh_up=[
            _to_matrix(edge_index, lower, upper)
            for edge_index, lower, upper in zip(
                graph["mesh_up_edge_index"], level_sizes, level_sizes[1:]
            )
        ],
        mesh_down=[
            _to_matrix(edge_index, upper, lower)
            for edge_index, lower, upper in zip(
                graph["mesh_down_edge_index"], level_sizes, level_sizes[1:]
            )
        ],
    )


def _level_hops(
    edges: GraphEdges, prefix: str = "mesh"
) -> tuple[list[Hop], list[Hop], list[Hop]]:
    """
    Create the hops within and between mesh levels.

    Parameters
    ----------
    edges : GraphEdges
        The edges of the graph.
    prefix : str
        Start of the node set name of each mesh level. The level number follows.

    Returns
    -------
    same : list of Hop
        The hop within each level.
    up : list of Hop
        The hop from each level to the one above.
    down : list of Hop
        The hop to each level from the one above.
    """
    same = [
        Hop(f"{prefix}_{level}", f"{prefix}_{level}", level_edges)
        for level, level_edges in enumerate(edges.m2m)
    ]
    up = [
        Hop(f"{prefix}_{level}", f"{prefix}_{level + 1}", level_edges)
        for level, level_edges in enumerate(edges.mesh_up)
    ]
    down = [
        Hop(f"{prefix}_{level + 1}", f"{prefix}_{level}", level_edges)
        for level, level_edges in enumerate(edges.mesh_down)
    ]
    return same, up, down


def _graph_lam_processor(edges: GraphEdges, config: ModelConfig) -> Stages:
    """
    Describe the message passing on the mesh in ``GraphLAM``.

    Parameters
    ----------
    edges : GraphEdges
        The edges of the graph.
    config : ModelConfig
        The model configuration.

    Returns
    -------
    Stages
        The message passing on the mesh, in order.
    """
    same, _, _ = _level_hops(edges)
    return [same] * config.processor_layers


def _hi_lam_processor(edges: GraphEdges, config: ModelConfig) -> Stages:
    """
    Describe the message passing on the mesh in ``HiLAM``.

    Each processor layer sweeps down through all levels and then up again.

    Parameters
    ----------
    edges : GraphEdges
        The edges of the graph.
    config : ModelConfig
        The model configuration.

    Returns
    -------
    Stages
        The message passing on the mesh, in order.
    """
    same, up, down = _level_hops(edges)
    sweep_down = [same[-1]]
    for down_hop, same_hop in zip(reversed(down), reversed(same[:-1])):
        sweep_down += [down_hop, same_hop]
    sweep_up = [same[0]]
    for up_hop, same_hop in zip(up, same[1:]):
        sweep_up += [up_hop, same_hop]

    hops = up + (sweep_down + sweep_up) * config.processor_layers + down[::-1]
    return [[hop] for hop in hops]


def _hi_lam_parallel_processor(
    edges: GraphEdges, config: ModelConfig
) -> Stages:
    """
    Describe the message passing on the mesh in ``HiLAMParallel``.

    Each processor layer updates all levels at once.

    Parameters
    ----------
    edges : GraphEdges
        The edges of the graph.
    config : ModelConfig
        The model configuration.

    Returns
    -------
    Stages
        The message passing on the mesh, in order.
    """
    same, up, down = _level_hops(edges)
    return [
        *([hop] for hop in up),
        *[same + up + down] * config.processor_layers,
        *([hop] for hop in reversed(down)),
    ]


def _graph_efm_ms_processor(edges: GraphEdges, config: ModelConfig) -> Stages:
    """
    Describe the message passing on the mesh in ``GraphEFMMultiScale``.

    The latent variable has a value at each mesh node and the decoder starts
    from it. The decoder thereby continues from all that reached the prior.

    Parameters
    ----------
    edges : GraphEdges
        The edges of the graph.
    config : ModelConfig
        The model configuration.

    Returns
    -------
    Stages
        The message passing on the mesh, in order.
    """
    same, _, _ = _level_hops(edges)
    prior = [same] * config.prior_layers if config.learn_prior else []
    return prior + [same] * config.decoder_layers


def _graph_efm_processor(edges: GraphEdges, config: ModelConfig) -> Stages:
    """
    Describe the message passing on the mesh in ``GraphEFM``.

    The prior and the decoder have separate representations of the mesh. They
    are only connected by the latent variable, at the top level.

    Parameters
    ----------
    edges : GraphEdges
        The edges of the graph.
    config : ModelConfig
        The model configuration.

    Returns
    -------
    Stages
        The message passing on the mesh, in order.
    """
    hops: list[Hop] = []
    if config.learn_prior:
        same, up, _ = _level_hops(edges, prefix="prior")
        hops.append(Hop(GRID_INPUT, same[0].receiver, edges.g2m))
        hops += [same[0]] * config.prior_layers
        for up_hop, same_hop in zip(up, same[1:]):
            hops += [up_hop] + [same_hop] * config.prior_layers

    same, up, down = _level_hops(edges)
    if config.learn_prior:
        num_top_nodes = edges.m2m[-1].shape[0]
        latent = scipy.sparse.identity(num_top_nodes, dtype=bool, format="csr")
        hops.append(Hop(hops[-1].receiver, same[-1].receiver, latent))
    for same_hop, up_hop in zip(same, up):
        hops += [same_hop] * config.decoder_layers + [up_hop]
    hops += [same[-1]] * config.decoder_layers
    for down_hop, same_hop in zip(reversed(down), reversed(same[:-1])):
        hops += [down_hop] + [same_hop] * config.decoder_layers
    return [[hop] for hop in hops]


class _ModelDescription(NamedTuple):
    """How a model in ``MODELS`` passes messages on the mesh."""

    processor: Callable[[GraphEdges, ModelConfig], Stages]
    hierarchical: bool
    # Field of ModelConfig that sets the number of layers to compare
    depth_field: str


MODEL_DESCRIPTIONS = {
    "graph_lam": _ModelDescription(
        _graph_lam_processor, False, "processor_layers"
    ),
    "hi_lam": _ModelDescription(_hi_lam_processor, True, "processor_layers"),
    "hi_lam_parallel": _ModelDescription(
        _hi_lam_parallel_processor, True, "processor_layers"
    ),
    "graph_efm": _ModelDescription(
        _graph_efm_processor, True, "decoder_layers"
    ),
    "graph_efm_ms": _ModelDescription(
        _graph_efm_ms_processor, False, "decoder_layers"
    ),
}


def message_passing_stages(edges: GraphEdges, config: ModelConfig) -> Stages:
    """
    List all message passing that a model performs in one model step.

    Parameters
    ----------
    edges : GraphEdges
        The edges of the graph.
    config : ModelConfig
        The model configuration. Only the fields that change the message passing
        are used.

    Returns
    -------
    Stages
        The message passing from the grid, on the mesh and back to the grid, in
        the order that the model performs it.

    Raises
    ------
    ValueError
        If the model does not use a graph, or not this type of graph.
    """
    if config.model not in MODEL_DESCRIPTIONS:
        raise ValueError(
            f"The reach of model '{config.model}' is not defined. Choose one "
            f"of: {', '.join(MODEL_DESCRIPTIONS)}"
        )
    description = MODEL_DESCRIPTIONS[config.model]
    if description.hierarchical != (len(edges.m2m) > 1):
        raise ValueError(
            f"Model '{config.model}' needs a "
            f"{'hierarchical' if description.hierarchical else 'flat'} graph, "
            f"but the given graph has {len(edges.m2m)} mesh level(s)"
        )
    return [
        [Hop(GRID_INPUT, "mesh_0", edges.g2m)],
        *description.processor(edges, config),
        [Hop("mesh_0", GRID_OUTPUT, edges.m2g)],
    ]


def propagate(
    stages: Stages, start: np.ndarray, backward: bool = False
) -> np.ndarray:
    """
    Follow information through the mesh for one model step.

    Nodes never lose information, since each GNN layer also takes the previous
    representation of the receiving node as input. It is therefore enough to
    keep track of which nodes have been reached.

    Parameters
    ----------
    stages : Stages
        The message passing, as given by ``message_passing_stages``.
    start : np.ndarray
        Boolean array of shape ``(num_grid_nodes, num_cases)``, True for the
        grid points to start from. Each column is followed separately.
    backward : bool
        If False, find the predictions that the input at the starting points
        influences. If True, find the inputs that influence the prediction at
        the starting points.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(num_grid_nodes, num_cases)``, True for the
        grid points that are reached by way of the mesh.
    """
    if backward:
        stages = [
            [Hop(hop.receiver, hop.sender, hop.edges.T) for hop in stage]
            for stage in reversed(stages)
        ]
    reached = {GRID_OUTPUT if backward else GRID_INPUT: start}
    for stage in stages:
        arriving = [
            (hop.receiver, hop.edges @ reached[hop.sender])
            for hop in stage
            if hop.sender in reached
        ]
        # Only update after all hops in the stage, as they happen at once
        for node_set, arrived in arriving:
            reached[node_set] = (
                reached[node_set] | arrived if node_set in reached else arrived
            )
    return reached[GRID_INPUT if backward else GRID_OUTPUT]


def _steps_until_reached(
    stages: Stages,
    start: np.ndarray,
    interior: np.ndarray,
    backward: bool = False,
) -> np.ndarray:
    """
    Count the autoregressive steps until information reaches each grid point.

    Parameters
    ----------
    stages : Stages
        The message passing, as given by ``message_passing_stages``.
    start : np.ndarray
        Boolean array of shape ``(num_grid_nodes,)``, True for the grid points
        to start from.
    interior : np.ndarray
        Boolean array of shape ``(num_grid_nodes,)``, True for the grid points
        where the prediction is used in the next step. At all others it is
        replaced by the boundary state, which stops information from passing.
    backward : bool
        If True, follow the information backward in time.

    Returns
    -------
    np.ndarray
        Number of steps for each grid point, shape ``(num_grid_nodes,)``. Zero
        at the starting points and infinite at points that are never reached.
    """
    steps = np.where(start, 0.0, np.inf)
    active = start
    step = 0
    while True:
        step += 1
        reached = active | propagate(stages, active[:, None], backward)[:, 0]
        newly_reached = reached & np.isinf(steps)
        if not newly_reached.any():
            return steps
        steps[newly_reached] = step
        active = reached & interior


def steps_until_boundary_arrives(
    stages: Stages, boundary: np.ndarray
) -> np.ndarray:
    """
    Count the steps until boundary information reaches each grid point.

    One step means that the first predicted state at the grid point can already
    depend on the state at some boundary point.

    Parameters
    ----------
    stages : Stages
        The message passing, as given by ``message_passing_stages``.
    boundary : np.ndarray
        Boolean array of shape ``(num_grid_nodes,)``, True at the boundary.

    Returns
    -------
    np.ndarray
        Number of steps for each grid point, shape ``(num_grid_nodes,)``. Zero
        at the boundary and infinite at points that are never reached.
    """
    return _steps_until_reached(stages, boundary, ~boundary)


def steps_until_influence(
    stages: Stages, boundary: np.ndarray, target: int
) -> np.ndarray:
    """
    Count the steps until each grid point can influence one target point.

    Parameters
    ----------
    stages : Stages
        The message passing, as given by ``message_passing_stages``.
    boundary : np.ndarray
        Boolean array of shape ``(num_grid_nodes,)``, True at the boundary.
    target : int
        Index of the interior grid point to influence.

    Returns
    -------
    np.ndarray
        Smallest number of steps between a state at each grid point and a
        prediction at the target that can depend on it, shape
        ``(num_grid_nodes,)``. Zero at the target and infinite at points that
        never influence it.

    Raises
    ------
    ValueError
        If the target is not the index of an interior grid point.
    """
    if target not in np.flatnonzero(~boundary):
        raise ValueError(
            f"The target has to be an interior grid point, but {target} is not"
        )
    start = np.arange(len(boundary)) == target
    return _steps_until_reached(stages, start, ~boundary, backward=True)


def get_boundary(datastore: BaseDatastore) -> np.ndarray:
    """
    Return which grid points are on the boundary.

    Parameters
    ----------
    datastore : BaseDatastore
        The datastore with the grid points.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(num_grid_nodes,)``, True at the boundary.
    """
    return datastore.boundary_mask.values.reshape(-1).astype(bool)


def _grid_positions(datastore: BaseDatastore) -> np.ndarray:
    """
    Compute grid point positions on the unit sphere.

    Distances are measured on the sphere rather than in the projection of the
    datastore, whose coordinates can be in degrees or distort distances.

    Parameters
    ----------
    datastore : BaseDatastore
        The datastore with the grid points.

    Returns
    -------
    np.ndarray
        Positions in three dimensions, shape ``(num_grid_nodes, 3)``.
    """
    lon, lat = np.deg2rad(datastore.get_lat_lon("state")).T
    return np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)),
        axis=1,
    )


def _boundary_chords(positions: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    """
    Compute the straight-line distance from grid points to the boundary.

    Parameters
    ----------
    positions : np.ndarray
        Positions on the unit sphere, shape ``(num_grid_nodes, 3)``.
    boundary : np.ndarray
        Boolean array of shape ``(num_grid_nodes,)``, True at the boundary.

    Returns
    -------
    np.ndarray
        Distance through the unit sphere from each grid point to the closest
        boundary point, shape ``(num_grid_nodes,)``. Infinite if there is no
        boundary.
    """
    if not boundary.any():
        return np.full(len(positions), np.inf)
    chords, _ = scipy.spatial.KDTree(positions[boundary]).query(positions)
    return chords


def _to_surface_distance(chord: np.ndarray) -> np.ndarray:
    """
    Convert straight-line distances on the unit sphere to surface distances.

    Parameters
    ----------
    chord : np.ndarray
        Distances through the unit sphere. Infinite values are kept.

    Returns
    -------
    np.ndarray
        Distances along the surface of the Earth in metres, same shape.
    """
    angle = 2 * np.arcsin(np.clip(chord / 2, 0, 1))
    return np.where(np.isinf(chord), np.inf, EARTH_RADIUS * angle)


@dataclasses.dataclass(frozen=True)
class GraphReach:
    """
    How far information travels with one graph and model configuration.

    Distances are in metres and speeds in metres per second.

    Attributes
    ----------
    step_length : timedelta
        Length of one model step.
    targets : np.ndarray
        Indices of the interior grid points that the reach within one step was
        measured for, shape ``(num_targets,)``.
    guaranteed_radius : np.ndarray
        Distance from each target to the closest grid point that can not
        influence it within one step, shape ``(num_targets,)``. Infinite if all
        grid points can.
    farthest_distance : np.ndarray
        Distance from each target to the farthest grid point that can influence
        it within one step, shape ``(num_targets,)``.
    reached_fraction : np.ndarray
        Fraction of all grid points that can influence each target within one
        step, shape ``(num_targets,)``.
    boundary_steps : np.ndarray
        Steps until information from the boundary reaches each interior grid
        point, shape ``(num_interior_nodes,)``. Infinite if it never does.
    boundary_distance : np.ndarray
        Distance from each interior grid point to the closest boundary point,
        shape ``(num_interior_nodes,)``. Infinite if there is no boundary.
    boundary_is_used : np.ndarray
        Boolean array of shape ``(num_boundary_nodes,)``, True for boundary
        points that influence any interior grid point within one step. The
        others never matter, as no information passes through the boundary.
    without_mesh_input : np.ndarray
        Indices of interior grid points that nothing reaches by way of the mesh.
    without_mesh_output : np.ndarray
        Indices of interior grid points that do not influence any interior grid
        point by way of the mesh.
    """

    step_length: timedelta
    targets: np.ndarray
    guaranteed_radius: np.ndarray
    farthest_distance: np.ndarray
    reached_fraction: np.ndarray
    boundary_steps: np.ndarray
    boundary_distance: np.ndarray
    boundary_is_used: np.ndarray
    without_mesh_input: np.ndarray
    without_mesh_output: np.ndarray

    @property
    def has_boundary(self) -> bool:
        """Return whether there are any boundary points."""
        return len(self.boundary_is_used) > 0

    @property
    def speed_limit(self) -> float:
        """
        Return the speed below which any signal stays within one-step reach.

        A faster signal can come from outside of the guaranteed radius of some
        target. The model then has no way of predicting its arrival there. Only
        the measured ``targets`` are considered. If these are not all interior
        grid points, the limit for the whole grid can be lower.
        """
        return float(
            self.guaranteed_radius.min() / self.step_length.total_seconds()
        )

    @property
    def inflow_speed_limit(self) -> float:
        """
        Return the speed below which signals from the boundary arrive in time.

        Information that arrives in step ``n`` is in time for signals that need
        more than ``n - 1`` steps to travel from the boundary to the grid point.
        Points that are reached in the first step therefore set no limit.
        """
        if not self.has_boundary:
            return math.inf
        steps_before = self.boundary_steps - 1
        late = steps_before > 0
        seconds = steps_before[late] * self.step_length.total_seconds()
        return float(
            (self.boundary_distance[late] / seconds).min(initial=np.inf)
        )


def measure_reach(
    datastore: BaseDatastore,
    edges: GraphEdges,
    config: ModelConfig,
    num_targets: int | None = 512,
) -> GraphReach:
    """
    Measure how far information travels with a graph and model configuration.

    Parameters
    ----------
    datastore : BaseDatastore
        The datastore that the graph was created for.
    edges : GraphEdges
        The edges of the graph, as given by ``load_graph_edges``.
    config : ModelConfig
        The model configuration.
    num_targets : int or None
        Number of interior grid points to measure the reach within one step for.
        They are drawn at random, but are the same in each call. If None, or if
        there are fewer interior points, all interior points are used. This is
        needed to be certain to find the grid point with the smallest reach.

    Returns
    -------
    GraphReach
        The measured reach.
    """
    stages = message_passing_stages(edges, config)
    boundary = get_boundary(datastore)
    interior_nodes = np.flatnonzero(~boundary)
    positions = _grid_positions(datastore)
    num_grid_nodes = len(positions)

    targets = interior_nodes
    if num_targets is not None and num_targets < len(interior_nodes):
        rng = np.random.default_rng(seed=0)
        targets = np.sort(
            rng.choice(interior_nodes, size=num_targets, replace=False)
        )

    radius = np.full(len(targets), np.inf)
    farthest = np.zeros(len(targets))
    fraction = np.zeros(len(targets))
    for chunk_start in range(0, len(targets), TARGET_CHUNK_SIZE):
        chunk = targets[chunk_start : chunk_start + TARGET_CHUNK_SIZE]
        start = np.zeros((num_grid_nodes, len(chunk)), dtype=bool)
        start[chunk, np.arange(len(chunk))] = True
        # A prediction always depends on the previous state at the same point
        reached = propagate(stages, start, backward=True) | start
        for column, target in enumerate(chunk):
            is_reached = reached[:, column]
            chords = np.linalg.norm(positions - positions[target], axis=1)
            i = chunk_start + column
            radius[i] = chords[~is_reached].min(initial=np.inf)
            farthest[i] = chords[is_reached].max()
            fraction[i] = is_reached.mean()

    everywhere = np.ones((num_grid_nodes, 1), dtype=bool)
    has_input = propagate(stages, everywhere)[:, 0]
    has_output = propagate(stages, ~boundary[:, None], backward=True)[:, 0]

    return GraphReach(
        step_length=datastore.step_length,
        targets=targets,
        guaranteed_radius=_to_surface_distance(radius),
        farthest_distance=_to_surface_distance(farthest),
        reached_fraction=fraction,
        boundary_steps=steps_until_boundary_arrives(stages, boundary)[
            interior_nodes
        ],
        boundary_distance=_to_surface_distance(
            _boundary_chords(positions, boundary)[interior_nodes]
        ),
        boundary_is_used=has_output[boundary],
        without_mesh_input=np.flatnonzero(~has_input & ~boundary),
        without_mesh_output=np.flatnonzero(~has_output & ~boundary),
    )


def _format_value(value: float, unit: str, scale: float = 1.0) -> str:
    """
    Format a limit for the report.

    Parameters
    ----------
    value : float
        The value to format.
    unit : str
        Unit to print after the value.
    scale : float
        Number to divide the value by, to convert it to the unit.

    Returns
    -------
    str
        The value with its unit, or ``"no limit"`` if it is infinite.
    """
    return "no limit" if math.isinf(value) else f"{value / scale:.1f} {unit}"


def format_report(
    reaches: dict[int, GraphReach],
    depth_name: str = "processor_layers",
    required_speed: float | None = None,
) -> str:
    """
    Summarize the reach of one or more model configurations as text.

    Parameters
    ----------
    reaches : dict of int to GraphReach
        The reach for each number of layers. All must be for the same graph.
    depth_name : str
        Name of the model setting that the number of layers is for.
    required_speed : float or None
        If given, state which numbers of layers can follow signals that move at
        this speed, in metres per second.

    Returns
    -------
    str
        A table with one row per number of layers, followed by notes.
    """
    rows = [
        (
            depth_name,
            "guaranteed radius",
            "farthest reach",
            "grid reached",
            "speed limit",
            "boundary used",
            "boundary reaches all",
            "inflow speed limit",
        )
    ]
    for depth, reach in reaches.items():
        last_step = reach.boundary_steps.max()
        if not reach.has_boundary:
            boundary_used = arrival = "no boundary"
        else:
            boundary_used = f"{100 * reach.boundary_is_used.mean():.1f} %"
            arrival = (
                "never"
                if math.isinf(last_step)
                else f"{last_step:.0f} step(s), {last_step * reach.step_length}"
            )
        rows.append(
            (
                str(depth),
                _format_value(reach.guaranteed_radius.min(), "km", 1000),
                _format_value(reach.farthest_distance.max(), "km", 1000),
                f"{100 * reach.reached_fraction.mean():.1f} %",
                _format_value(reach.speed_limit, "m/s"),
                boundary_used,
                arrival,
                _format_value(reach.inflow_speed_limit, "m/s"),
            )
        )
    widths = [max(len(cell) for cell in column) for column in zip(*rows)]
    lines = [
        "  ".join(cell.rjust(width) for cell, width in zip(row, widths))
        for row in rows
    ]

    reach = next(iter(reaches.values()))
    lines += [
        "",
        f"One model step is {reach.step_length}. The reach within one step was "
        f"measured for {len(reach.targets)} of {len(reach.boundary_steps)} "
        "interior grid points.",
    ]
    if len(reach.without_mesh_input) > 0:
        lines.append(
            f"WARNING: {len(reach.without_mesh_input)} interior grid point(s) "
            "receive nothing from the mesh."
        )
    if len(reach.without_mesh_output) > 0:
        lines.append(
            f"WARNING: {len(reach.without_mesh_output)} interior grid point(s) "
            "do not influence anything by way of the mesh."
        )
    if required_speed is not None:
        sufficient = [
            str(depth)
            for depth, reach in reaches.items()
            if min(reach.speed_limit, reach.inflow_speed_limit) > required_speed
        ]
        lines.append(
            f"Signals moving at {required_speed:g} m/s can be followed with "
            f"{depth_name}: {', '.join(sufficient) or 'none of the above'}"
        )
    return "\n".join(lines)


def plot_reach(
    datastore: BaseDatastore,
    edges: GraphEdges,
    configs: Sequence[ModelConfig],
    target: int | None = None,
) -> matplotlib.figure.Figure:
    """
    Plot the number of steps that information needs, on a map.

    Each row is for one model configuration. The left map shows how many steps
    each grid point needs to influence a target point. The right map shows how
    many steps information from the boundary needs to reach each grid point.
    Grid points where this never happens are left blank.

    Parameters
    ----------
    datastore : BaseDatastore
        The datastore that the graph was created for.
    edges : GraphEdges
        The edges of the graph, as given by ``load_graph_edges``.
    configs : sequence of ModelConfig
        The model configurations to plot.
    target : int or None
        Index of the interior grid point to use as target. If None, the one that
        is farthest away from the boundary is used.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    boundary = get_boundary(datastore)
    if target is None:
        chords = _boundary_chords(_grid_positions(datastore), boundary)
        target = int(chords.argmax())

    fig, axes = plt.subplots(
        nrows=len(configs),
        ncols=2,
        figsize=(12, 5 * len(configs)),
        squeeze=False,
        layout="constrained",
        subplot_kw={"projection": datastore.coords_projection},
    )
    for row_axes, config in zip(axes, configs):
        stages = message_passing_stages(edges, config)
        depth_field = MODEL_DESCRIPTIONS[config.model].depth_field
        depth = f"{depth_field}={getattr(config, depth_field)}"
        panels = {
            "Steps to influence the marked point": steps_until_influence(
                stages, boundary, target
            ),
            "Steps until boundary information arrives": (
                steps_until_boundary_arrives(stages, boundary)
            ),
        }
        for ax, (title, steps) in zip(row_axes, panels.items()):
            steps[np.isinf(steps)] = np.nan
            # One color per number of steps, also if nothing is ever reached
            last_step = max(int(np.nanmax(steps, initial=0)), 1)
            mesh = vis.plot_on_axis(
                ax=ax,
                da=xr.DataArray(steps),
                datastore=datastore,
                vmin=-0.5,
                vmax=last_step + 0.5,
                cmap=plt.get_cmap("viridis_r", last_step + 1),
                ax_title=f"{title}\n{depth}",
            )
            fig.colorbar(
                mesh,
                ax=ax,
                shrink=0.8,
                ticks=matplotlib.ticker.MaxNLocator(integer=True),
            )
        row_axes[0].plot(
            *datastore.get_xy("state", stacked=True)[target],
            marker="*",
            markersize=14,
            color="red",
            markeredgecolor="white",
        )
    return fig


def main(input_args: list[str] | None = None) -> None:
    """
    Report how far information travels through a graph-based model.

    Parameters
    ----------
    input_args : list of str or None
        Command-line arguments. If None, they are read from ``sys.argv``.
    """
    defaults = ModelConfig()
    parser = ArgumentParser(
        description="Report how far information can travel through a graph and "
        "model, before training it",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the configuration for neural-lam",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=defaults.model,
        choices=MODEL_DESCRIPTIONS.keys(),
        help="Model architecture to measure the reach of",
    )
    parser.add_argument(
        "--graph",
        type=str,
        default=defaults.graph,
        help="Name of the graph, which has to be created beforehand",
    )
    parser.add_argument(
        "--processor_layers",
        type=int,
        nargs="+",
        default=[defaults.processor_layers],
        help="Number(s) of processor layers to compare. Not used for Graph-EFM",
    )
    parser.add_argument(
        "--decoder_layers",
        type=int,
        nargs="+",
        default=[defaults.decoder_layers],
        help="Number(s) of decoder layers to compare. Only used for Graph-EFM",
    )
    parser.add_argument(
        "--prior_layers",
        type=int,
        default=defaults.prior_layers,
        help="Number of prior layers. Only used for Graph-EFM",
    )
    parser.add_argument(
        "--learn_prior",
        action=BooleanOptionalAction,
        default=defaults.learn_prior,
        help="Whether the latent prior is learned. Only used for Graph-EFM",
    )
    parser.add_argument(
        "--num_targets",
        type=int,
        default=512,
        help="Number of interior grid points to measure the reach within one "
        "step for. Use 0 for all",
    )
    parser.add_argument(
        "--required_speed",
        type=float,
        help="Report which numbers of layers can follow signals that move at "
        "this speed (m/s)",
    )
    parser.add_argument(
        "--plot_path",
        type=str,
        help="Save maps of the number of steps that information needs to this "
        "path",
    )
    args = parser.parse_args(input_args)

    _, datastore, _ = load_config_and_datastore(config_path=args.config_path)
    edges = load_graph_edges(datastore, args.graph)

    depth_field = MODEL_DESCRIPTIONS[args.model].depth_field
    configs = {
        depth: dataclasses.replace(
            defaults,
            model=args.model,
            graph=args.graph,
            prior_layers=args.prior_layers,
            learn_prior=args.learn_prior,
            **{depth_field: depth},
        )
        for depth in getattr(args, depth_field)
    }
    reaches = {
        depth: measure_reach(
            datastore, edges, config, num_targets=args.num_targets or None
        )
        for depth, config in configs.items()
    }
    print(format_report(reaches, depth_field, args.required_speed))

    if args.plot_path:
        fig = plot_reach(datastore, edges, list(configs.values()))
        fig.savefig(args.plot_path, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
