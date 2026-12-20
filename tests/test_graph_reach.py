# Standard library
from dataclasses import replace
from datetime import timedelta

# Third-party
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse
import torch
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes

# First-party
from neural_lam import graph_reach
from neural_lam.config import ModelConfig
from neural_lam.create_graph_with_wmg import create_graph_from_datastore
from neural_lam.graph_reach import (
    EARTH_RADIUS,
    MODEL_DESCRIPTIONS,
    GraphEdges,
    format_report,
    load_graph_edges,
    measure_reach,
    message_passing_stages,
    plot_reach,
    propagate,
    steps_until_boundary_arrives,
    steps_until_influence,
)
from neural_lam.models import MODELS, unroll_forecast
from tests.dummy_datastore import DummyDatastore

NUM_GRID_POINTS_1D = 40
BOUNDARY_WIDTH = 3


# --- Comparison with the gradients of the actual models -----------------------


def _save_thinned_graph(graph_dir, thinned_dir, keep_fraction=0.4):
    """Save a copy of a graph where most of the edges have been removed.

    In a regular mesh, different message passing often gives the same reach. The
    remaining edges are irregular and different in each direction.
    """
    rng = np.random.default_rng(0)
    thinned_dir.mkdir()
    for path in graph_dir.iterdir():
        if not path.name.endswith("_edge_index.pt"):
            if path.name.endswith("_features.pt") and (
                path.name != "mesh_features.pt"
            ):
                continue  # Edge features, saved together with the edges
            (thinned_dir / path.name).write_bytes(path.read_bytes())
            continue
        features_name = path.name.replace("_edge_index", "_features")
        edge_index = torch.load(path, weights_only=True)
        features = torch.load(graph_dir / features_name, weights_only=True)
        levels = isinstance(edge_index, list)
        thinned = []
        for level_edge_index, level_features in zip(
            edge_index if levels else [edge_index],
            features if levels else [features],
        ):
            receivers = level_edge_index[1]
            keep = torch.from_numpy(
                rng.random(len(receivers)) < keep_fraction
            ) | (receivers == receivers.max())  # The GNNs need the last node
            thinned.append((level_edge_index[:, keep], level_features[keep]))
        new_edge_index, new_features = map(list, zip(*thinned))
        torch.save(
            new_edge_index if levels else new_edge_index[0],
            thinned_dir / path.name,
        )
        torch.save(
            new_features if levels else new_features[0],
            thinned_dir / features_name,
        )


@pytest.fixture(scope="module")
def datastore():
    """Datastore with a boundary along the edges and a graph of each type."""
    datastore = DummyDatastore(n_grid_points=NUM_GRID_POINTS_1D**2)
    boundary = np.ones((NUM_GRID_POINTS_1D, NUM_GRID_POINTS_1D), dtype=int)
    inner = slice(BOUNDARY_WIDTH, -BOUNDARY_WIDTH)
    boundary[inner, inner] = 0
    datastore.boundary_mask.values[:] = boundary.reshape(-1)

    for name, kwargs in {
        "flat": dict(archetype="keisler", mesh_grid_distance_ratio=2.5),
        "multiscale": dict(
            archetype="graphcast",
            mesh_grid_distance_ratio=1.4,
            max_num_levels=2,
        ),
        "hierarchical": dict(
            archetype="hierarchical",
            mesh_grid_distance_ratio=1.4,
            max_num_levels=2,
        ),
    }.items():
        create_graph_from_datastore(
            datastore=datastore,
            output_root_path=str(datastore.root_path / "graph" / name),
            **kwargs,
        )
    graph_dir = datastore.root_path / "graph"
    for name in ("flat", "hierarchical"):
        _save_thinned_graph(graph_dir / name, graph_dir / f"{name}_thinned")
    return datastore


def _build_predictor(datastore, config):
    """Build the actual model that a configuration is for."""
    if config.model == "graph_efm":
        layers = {
            "prior_intra_level_layers": config.prior_layers,
            "decoder_intra_level_layers": config.decoder_layers,
            "learn_prior": config.learn_prior,
        }
    elif config.model == "graph_efm_ms":
        layers = {
            "prior_m2m_layers": config.prior_layers,
            "decoder_m2m_layers": config.decoder_layers,
            "learn_prior": config.learn_prior,
        }
    else:
        layers = {"processor_layers": config.processor_layers}
    if config.model in ("hi_lam", "hi_lam_parallel"):
        layers["mesh_up_gnn_type"] = config.mesh_up_gnn_type
        layers["mesh_down_gnn_type"] = config.mesh_down_gnn_type
    return MODELS[config.model](
        datastore=datastore,
        graph_name=config.graph,
        hidden_dim=4,
        g2m_gnn_type=config.g2m_gnn_type,
        m2g_gnn_type=config.m2g_gnn_type,
        **layers,
    )


ONLY_PROPAGATION_NETS = dict(
    g2m_gnn_type="PropagationNet",
    m2g_gnn_type="PropagationNet",
    mesh_up_gnn_type="PropagationNet",
    mesh_down_gnn_type="PropagationNet",
)


@pytest.mark.parametrize(
    "graph_suffix", ["", "_thinned"], ids=["regular", "thinned"]
)
@pytest.mark.parametrize(
    "config",
    [
        ModelConfig("graph_lam", "flat", processor_layers=1),
        ModelConfig("graph_lam", "flat", processor_layers=4),
        ModelConfig(
            "graph_lam", "flat", processor_layers=2, **ONLY_PROPAGATION_NETS
        ),
        ModelConfig("hi_lam", "hierarchical", processor_layers=0),
        ModelConfig("hi_lam", "hierarchical", processor_layers=1),
        ModelConfig(
            "hi_lam",
            "hierarchical",
            processor_layers=1,
            **ONLY_PROPAGATION_NETS,
        ),
        ModelConfig("hi_lam_parallel", "hierarchical", processor_layers=1),
        ModelConfig("hi_lam_parallel", "hierarchical", processor_layers=2),
        ModelConfig(
            "hi_lam_parallel",
            "hierarchical",
            processor_layers=1,
            **ONLY_PROPAGATION_NETS,
        ),
        ModelConfig("graph_efm", "hierarchical", decoder_layers=0),
        ModelConfig(
            "graph_efm", "hierarchical", prior_layers=0, decoder_layers=1
        ),
        ModelConfig(
            "graph_efm", "hierarchical", decoder_layers=0, learn_prior=False
        ),
        ModelConfig("graph_efm_ms", "flat", prior_layers=1, decoder_layers=2),
        ModelConfig("graph_efm_ms", "flat", prior_layers=2, decoder_layers=0),
        ModelConfig(
            "graph_efm_ms", "flat", decoder_layers=1, learn_prior=False
        ),
    ],
    ids=lambda config: (
        f"{config.model}-{config.processor_layers}-{config.prior_layers}"
        f"-{config.decoder_layers}-{config.learn_prior}-{config.g2m_gnn_type}"
    ),
)
def test_reach_matches_gradients_of_model(datastore, config, graph_suffix):
    """The inputs within reach are those that the model has a gradient for."""
    config = replace(config, graph=config.graph + graph_suffix)
    torch.manual_seed(0)
    num_grid_nodes = datastore.num_grid_points
    targets = np.random.default_rng(0).choice(
        num_grid_nodes, size=16, replace=False
    )
    cases = np.arange(len(targets))

    start = np.zeros((num_grid_nodes, len(targets)), dtype=bool)
    start[targets, cases] = True
    stages = message_passing_stages(
        load_graph_edges(datastore, config.graph), config
    )
    reached = propagate(stages, start, backward=True) | start
    # Otherwise a wrong description of the model could pass unnoticed
    assert not reached.all()

    # Use one batch member per target, to get all gradients in one backward pass
    inputs = [
        torch.randn(1, num_grid_nodes, num_features)
        .repeat(len(targets), 1, 1)
        .requires_grad_()
        for num_features in (
            datastore.N_FEATURES["state"],
            datastore.N_FEATURES["state"],
            3 * datastore.N_FEATURES["forcing"],
        )
    ]
    prediction, _ = _build_predictor(datastore, config)(*inputs)
    prediction[cases, targets].sum().backward()
    for model_input in inputs:
        has_gradient = (model_input.grad != 0).any(dim=-1).T.numpy()
        np.testing.assert_array_equal(has_gradient, reached)


def test_all_graph_models_are_described():
    """A new graph-based model also needs a description of its messages."""
    assert set(MODEL_DESCRIPTIONS) == set(MODELS) - {"persistence"}


@pytest.mark.parametrize(
    "config",
    [
        ModelConfig("graph_lam", "flat", processor_layers=1),
        ModelConfig("hi_lam_parallel", "hierarchical", processor_layers=0),
    ],
    ids=lambda config: config.model,
)
def test_steps_match_gradients_of_rollout(datastore, config):
    """Information needs as many steps as in an actual forecast."""
    torch.manual_seed(0)
    boundary = graph_reach.get_boundary(datastore)
    stages = message_passing_stages(
        load_graph_edges(datastore, config.graph), config
    )
    boundary_steps = steps_until_boundary_arrives(stages, boundary)
    num_steps = int(boundary_steps.max())
    assert num_steps >= 3
    # The point where boundary information arrives last
    target = int(boundary_steps.argmax())
    influence_steps = steps_until_influence(stages, boundary, target)

    num_grid_nodes = datastore.num_grid_points
    num_state_vars = datastore.N_FEATURES["state"]
    init_states = torch.randn(
        1, 2, num_grid_nodes, num_state_vars, requires_grad=True
    )
    boundary_mask = torch.tensor(boundary, dtype=torch.float32)[None, :, None]
    prediction, _ = unroll_forecast(
        _build_predictor(datastore, config),
        init_states=init_states,
        forcing_features=torch.randn(
            1,
            num_steps,
            num_grid_nodes,
            3 * datastore.N_FEATURES["forcing"],
        ),
        boundary_states=torch.randn(
            1, num_steps, num_grid_nodes, num_state_vars
        ),
        boundary_mask=boundary_mask,
        interior_mask=1 - boundary_mask,
    )
    for step in range(1, num_steps + 1):
        (gradient,) = torch.autograd.grad(
            prediction[:, step - 1, target].sum(),
            init_states,
            retain_graph=True,
        )
        # The latest initial state is the one that is ``step`` steps back
        has_gradient = (gradient[0, 1] != 0).any(dim=-1).numpy()
        np.testing.assert_array_equal(has_gradient, influence_steps <= step)
        assert has_gradient[boundary].any() == (step == num_steps)


# --- Graphs where the reach is known ------------------------------------------


class LineDatastore:
    """Grid points on a line along the equator, with 0.1 degrees between."""

    SPACING = float(np.deg2rad(0.1) * EARTH_RADIUS)  # m
    step_length = timedelta(hours=1)

    def __init__(self, boundary):
        self.boundary_mask = xr.DataArray(np.asarray(boundary, dtype=int))
        self.num_grid_points = len(boundary)

    def get_lat_lon(self, category):
        lon = 0.1 * np.arange(self.num_grid_points)
        return np.stack((lon, np.zeros_like(lon)), axis=1)


def _line_edges(num_nodes, remove_mesh_edge=None):
    """Create a graph with one mesh node per grid point and edges along a line.

    One processor layer moves information by one grid point.
    """
    one_to_one = scipy.sparse.identity(num_nodes, dtype=bool, format="csr")
    neighbors = np.eye(num_nodes, k=1, dtype=bool)
    neighbors |= neighbors.T
    if remove_mesh_edge is not None:
        left, right = remove_mesh_edge
        neighbors[left, right] = neighbors[right, left] = False
    return GraphEdges(
        g2m=one_to_one,
        m2g=one_to_one,
        m2m=[scipy.sparse.csr_matrix(neighbors)],
        mesh_up=[],
        mesh_down=[],
    )


def _line_with_boundary(num_nodes):
    """Create a line of grid points with one boundary point at each end."""
    return LineDatastore(np.isin(np.arange(num_nodes), (0, num_nodes - 1)))


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_known_reach_on_line(layers):
    datastore = _line_with_boundary(21)
    config = ModelConfig("graph_lam", processor_layers=layers)
    reach = measure_reach(datastore, _line_edges(21), config)

    np.testing.assert_array_equal(reach.targets, np.arange(1, 20))
    np.testing.assert_allclose(
        reach.guaranteed_radius, (layers + 1) * datastore.SPACING
    )
    np.testing.assert_allclose(
        reach.farthest_distance, layers * datastore.SPACING
    )
    np.testing.assert_allclose(
        reach.reached_fraction[layers : -layers or None],
        (2 * layers + 1) / 21,
    )
    assert reach.speed_limit == pytest.approx(
        (layers + 1) * datastore.SPACING / 3600
    )
    distance = np.minimum(np.arange(1, 20), np.arange(19, 0, -1))
    np.testing.assert_allclose(
        reach.boundary_distance, distance * datastore.SPACING
    )
    np.testing.assert_array_equal(
        reach.boundary_steps, np.ceil(distance / layers)
    )
    assert reach.boundary_is_used.all()
    assert len(reach.without_mesh_input) == 0
    assert len(reach.without_mesh_output) == 0


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_inflow_speed_limit_separates_signals(layers):
    """Information is in time for all slower signals, but not for faster."""
    datastore = _line_with_boundary(21)
    config = ModelConfig("graph_lam", processor_layers=layers)
    reach = measure_reach(datastore, _line_edges(21), config)

    def arrives_in_time(speed):
        seconds = reach.boundary_distance / speed
        steps_of_signal = np.ceil(seconds / reach.step_length.total_seconds())
        return (reach.boundary_steps <= steps_of_signal).all()

    assert arrives_in_time(0.5 * reach.inflow_speed_limit)
    assert arrives_in_time(0.999 * reach.inflow_speed_limit)
    assert not arrives_in_time(1.001 * reach.inflow_speed_limit)


def test_no_limit_when_everything_is_reached():
    datastore = _line_with_boundary(5)
    config = ModelConfig("graph_lam", processor_layers=4)
    reach = measure_reach(datastore, _line_edges(5), config)
    assert np.isinf(reach.guaranteed_radius).all()
    assert reach.speed_limit == np.inf
    assert reach.inflow_speed_limit == np.inf
    assert "no limit" in format_report({4: reach})


def test_boundary_information_never_arrives_across_gap():
    """Only the left part of the line is connected to the boundary."""
    datastore = LineDatastore(np.arange(10) == 0)
    config = ModelConfig("graph_lam", processor_layers=2)
    edges = _line_edges(10, remove_mesh_edge=(5, 6))
    reach = measure_reach(datastore, edges, config)

    assert np.isfinite(reach.boundary_steps[:5]).all()
    assert np.isinf(reach.boundary_steps[5:]).all()
    assert reach.inflow_speed_limit == 0
    assert "never" in format_report({2: reach})


def test_boundary_points_block_information():
    """Predictions at boundary points are replaced, so nothing passes them."""
    boundary = np.arange(9) == 4
    stages = message_passing_stages(
        _line_edges(9), ModelConfig("graph_lam", processor_layers=1)
    )
    np.testing.assert_array_equal(
        steps_until_influence(stages, boundary, target=2),
        [2, 1, 0, 1, 2, np.inf, np.inf, np.inf, np.inf],
    )


@pytest.mark.parametrize("target", [-1, 4, 9])
def test_target_has_to_be_in_the_interior(target):
    stages = message_passing_stages(
        _line_edges(9), ModelConfig("graph_lam", processor_layers=1)
    )
    with pytest.raises(ValueError, match=f"interior grid point, but {target}"):
        steps_until_influence(stages, np.arange(9) == 4, target)


def test_no_boundary():
    datastore = LineDatastore(np.zeros(9))
    config = ModelConfig("graph_lam", processor_layers=1)
    reach = measure_reach(datastore, _line_edges(9), config)
    assert not reach.has_boundary
    assert reach.inflow_speed_limit == np.inf
    assert "no boundary" in format_report({1: reach})


def test_grid_points_without_mesh_edges_are_found():
    datastore = _line_with_boundary(9)
    edges = _line_edges(9)
    g2m, m2g = edges.g2m.toarray(), edges.m2g.toarray()
    m2g[[0, 3]] = False  # No edges to grid points 0 (on the boundary) and 3
    g2m[:, 5] = False  # No edge from grid point 5
    edges = edges._replace(
        g2m=scipy.sparse.csr_matrix(g2m), m2g=scipy.sparse.csr_matrix(m2g)
    )
    config = ModelConfig("graph_lam", processor_layers=1)
    reach = measure_reach(datastore, edges, config)

    np.testing.assert_array_equal(reach.without_mesh_input, [3])
    np.testing.assert_array_equal(reach.without_mesh_output, [5])
    report = format_report({1: reach})
    assert "1 interior grid point(s) receive nothing from the mesh" in report
    assert "1 interior grid point(s) do not influence anything" in report


def test_unused_part_of_boundary():
    """Only boundary points within one step of the interior are ever used."""
    datastore = LineDatastore(np.arange(12) < 8)
    edges = _line_edges(12)
    reaches = {
        layers: measure_reach(
            datastore,
            edges,
            ModelConfig("graph_lam", processor_layers=layers),
        )
        for layers in (2, 6)
    }
    for layers, reach in reaches.items():
        np.testing.assert_array_equal(
            reach.boundary_is_used, np.arange(8) >= 8 - layers
        )
    report = format_report(reaches).splitlines()
    assert "25.0 %" in report[1]
    assert "75.0 %" in report[2]


# --- Consistency on graphs with edges in one direction ------------------------


@pytest.fixture
def random_edges():
    """Sparse random graph, with different edges in each direction."""
    rng = np.random.default_rng(0)

    def random_matrix(num_receivers, num_senders):
        return scipy.sparse.csr_matrix(
            rng.random((num_receivers, num_senders)) < 1.2 / num_senders
        )

    return GraphEdges(
        g2m=random_matrix(20, 30),
        m2g=random_matrix(30, 20),
        m2m=[random_matrix(20, 20), random_matrix(8, 8)],
        mesh_up=[random_matrix(8, 20)],
        mesh_down=[random_matrix(20, 8)],
    )


@pytest.mark.parametrize("model", ["hi_lam", "hi_lam_parallel", "graph_efm"])
def test_forward_and_backward_agree(random_edges, model):
    config = ModelConfig(
        model, processor_layers=1, prior_layers=1, decoder_layers=1
    )
    stages = message_passing_stages(random_edges, config)
    each_point = np.eye(30, dtype=bool)
    influenced = propagate(stages, each_point)
    influencing = propagate(stages, each_point, backward=True)
    assert influenced.any()
    assert not influenced.all()
    np.testing.assert_array_equal(influenced, influencing.T)


def test_boundary_arrives_with_first_influence(random_edges):
    """Both ways of counting steps agree on when the boundary matters."""
    boundary = np.arange(30) < 6
    config = ModelConfig("hi_lam_parallel", processor_layers=0)
    stages = message_passing_stages(random_edges, config)
    boundary_steps = steps_until_boundary_arrives(stages, boundary)
    for target in np.flatnonzero(~boundary):
        influence_steps = steps_until_influence(stages, boundary, target)
        assert boundary_steps[target] == influence_steps[boundary].min()


# --- Measurement, report and command line -------------------------------------


def test_sampled_targets_have_the_same_reach(datastore, monkeypatch):
    edges = load_graph_edges(datastore, "flat")
    config = ModelConfig("graph_lam", "flat", processor_layers=1)
    full = measure_reach(datastore, edges, config, num_targets=None)
    np.testing.assert_array_equal(
        full.targets, np.flatnonzero(~graph_reach.get_boundary(datastore))
    )

    # Use chunks that the number of targets is not divisible by
    monkeypatch.setattr(graph_reach, "TARGET_CHUNK_SIZE", 7)
    sampled = measure_reach(datastore, edges, config, num_targets=50)
    assert len(np.unique(sampled.targets)) == 50
    is_sampled = np.isin(full.targets, sampled.targets)
    for field in ("guaranteed_radius", "farthest_distance", "reached_fraction"):
        np.testing.assert_array_equal(
            getattr(sampled, field), getattr(full, field)[is_sampled]
        )


def test_more_layers_reach_farther(datastore):
    edges = load_graph_edges(datastore, "flat")
    config = ModelConfig("graph_lam", "flat")
    reaches = {
        layers: measure_reach(
            datastore, edges, replace(config, processor_layers=layers)
        )
        for layers in (1, 3)
    }
    assert reaches[3].speed_limit > reaches[1].speed_limit
    assert reaches[3].inflow_speed_limit > reaches[1].inflow_speed_limit
    assert (reaches[3].boundary_steps <= reaches[1].boundary_steps).all()

    speed_in_between = (reaches[1].speed_limit + reaches[3].speed_limit) / 2
    for speed, expected in (
        (0.1, "1, 3"),
        (speed_in_between, "3"),
        (1e6, "none of the above"),
    ):
        report = format_report(reaches, required_speed=speed)
        assert report.endswith(f"with processor_layers: {expected}")


@pytest.mark.parametrize(
    "model, graph, match",
    [
        ("persistence", "flat", "not defined"),
        ("graph_lam", "hierarchical", "needs a flat graph"),
        ("hi_lam", "flat", "needs a hierarchical graph"),
    ],
)
def test_unsupported_model_and_graph(datastore, model, graph, match):
    edges = load_graph_edges(datastore, graph)
    with pytest.raises(ValueError, match=match):
        message_passing_stages(edges, ModelConfig(model, graph))


@pytest.fixture
def mock_cartopy_downloads(monkeypatch):
    """Prevent cartopy from downloading coastlines and borders."""
    monkeypatch.setattr(GeoAxes, "coastlines", lambda *args, **kwargs: None)
    monkeypatch.setattr(GeoAxes, "add_feature", lambda *args, **kwargs: None)


@pytest.mark.usefixtures("mock_cartopy_downloads")
def test_plot_shows_number_of_steps(datastore):
    edges = load_graph_edges(datastore, "flat")
    configs = [
        ModelConfig("graph_lam", "flat", processor_layers=layers)
        for layers in (1, 3)
    ]
    boundary = graph_reach.get_boundary(datastore)
    target = datastore.num_grid_points // 2 + 10
    fig = plot_reach(datastore, edges, configs, target=target)
    maps = [ax for ax in fig.axes if isinstance(ax, GeoAxes)]
    assert len(maps) == 4

    for row, config in enumerate(configs):
        stages = message_passing_stages(edges, config)
        for ax, expected in zip(
            maps[2 * row : 2 * row + 2],
            (
                steps_until_influence(stages, boundary, target),
                steps_until_boundary_arrives(stages, boundary),
            ),
        ):
            plotted = ax.collections[0].get_array()
            np.testing.assert_array_equal(
                np.ma.filled(plotted, np.inf).reshape(-1), expected
            )
            assert f"processor_layers={config.processor_layers}" in (
                ax.get_title()
            )
    plt.close(fig)


@pytest.mark.usefixtures("mock_cartopy_downloads")
@pytest.mark.parametrize(
    "model, graph, layers_arg",
    [
        ("graph_lam", "flat", "--processor_layers"),
        ("graph_efm", "hierarchical", "--decoder_layers"),
    ],
)
def test_command_line(
    datastore, monkeypatch, capsys, tmp_path, model, graph, layers_arg
):
    monkeypatch.setattr(
        graph_reach,
        "load_config_and_datastore",
        lambda config_path: (None, datastore, None),
    )
    plot_path = tmp_path / "reach.png"
    graph_reach.main(
        [
            "--config_path=config.yaml",
            f"--model={model}",
            f"--graph={graph}",
            layers_arg,
            "0",
            "1",
            "--num_targets=20",
            "--required_speed=5",
            f"--plot_path={plot_path}",
        ]
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[0] == layers_arg.removeprefix("--")
    assert [line.split()[0] for line in lines[1:3]] == ["0", "1"]
    assert any("measured for 20 of 1156 interior" in line for line in lines)
    assert "Signals moving at 5 m/s" in lines[-1]
    assert plot_path.stat().st_size > 0


@pytest.mark.parametrize("learn_prior", [True, False])
def test_command_line_uses_prior_settings(
    datastore, monkeypatch, capsys, learn_prior
):
    monkeypatch.setattr(
        graph_reach,
        "load_config_and_datastore",
        lambda config_path: (None, datastore, None),
    )
    graph_reach.main(
        [
            "--config_path=config.yaml",
            "--model=graph_efm",
            "--graph=hierarchical",
            "--decoder_layers=0",
            "--prior_layers=1",
            "--learn_prior" if learn_prior else "--no-learn_prior",
            "--num_targets=20",
        ]
    )
    config = ModelConfig(
        "graph_efm",
        "hierarchical",
        decoder_layers=0,
        prior_layers=1,
        learn_prior=learn_prior,
    )
    edges = load_graph_edges(datastore, "hierarchical")
    reach = measure_reach(datastore, edges, config, num_targets=20)
    report = format_report({0: reach}, "decoder_layers")
    assert capsys.readouterr().out == f"{report}\n"
