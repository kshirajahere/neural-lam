# Graph Creation

## Graph creation with weather-model-graphs (recommended)

The recommended way to create graphs is with the `create_graph_with_wmg` command, which delegates graph construction to [weather-model-graphs](https://github.com/mllam/weather-model-graphs):

```bash
python -m neural_lam.create_graph_with_wmg --config_path <neural-lam-config-path> --archetype <archetype> --name <graph-name>
```

Available archetypes:

| Archetype | Model | Description |
|---|---|---|
| `keisler` | `graph_lam` | Single-level mesh (default) |
| `graphcast` | `graph_lam` | Multi-scale mesh |
| `hierarchical` | `hi_lam` / `hi_lam_parallel` | Hierarchical mesh |

Run `python -m neural_lam.create_graph_with_wmg --help` for the full list of options (e.g. `--mesh_node_distance`, `--mesh_grid_distance_ratio`, `--level_refinement_factor`, `--max_num_levels`).

## Graph creation with `create_graph` (deprecated)

> **Note:** The `create_graph` command below is deprecated and will be removed
> in a future release. Please use `create_graph_with_wmg` (see above) instead.

Run `python -m neural_lam.create_graph` with suitable options to generate the graph you want to use (see `python -m neural_lam.create_graph --help` for a list of options).
The graphs used for the different models in the [paper](https://arxiv.org/abs/2309.17370) can be created as:

* **GC-LAM**: `python -m neural_lam.create_graph --config_path <neural-lam-config-path> --name multiscale`
* **Hi-LAM**: `python -m neural_lam.create_graph --config_path <neural-lam-config-path> --name hierarchical --hierarchical` (also works for Hi-LAM-Parallel)
* **L1-LAM**: `python -m neural_lam.create_graph --config_path <neural-lam-config-path> --name 1level --levels 1`

The graph-related files are stored in a directory called `graph`.

## Checking how far information travels

A model can only use what its message passing carries to a grid point. The graph and the number of layers therefore limit which parts of the domain a forecast can depend on, regardless of how the model is trained. The `graph_reach` command computes this limit from the graph, so that both can be chosen before spending time on training:

```bash
python -m neural_lam.graph_reach --config_path <neural-lam-config-path> --model graph_lam --graph <graph-name> --processor_layers 1 2 4 8 --required_speed 10
```

For the DANRA example in `tests/datastore_examples/mdp/danra_100m_winds` and a `keisler` graph this gives:

```text
processor_layers  guaranteed radius  farthest reach  grid reached  speed limit  boundary used  boundary reaches all  inflow speed limit
               1            12.8 km         23.6 km         2.3 %      1.2 m/s         11.6 %    2 step(s), 6:00:00             1.4 m/s
               2            20.2 km         34.0 km         5.0 %      1.9 m/s         19.0 %    2 step(s), 6:00:00             2.1 m/s
               4            35.1 km         55.1 km        13.1 %      3.3 m/s         37.1 %    1 step(s), 3:00:00            no limit
               8            65.1 km         97.4 km        40.5 %      6.0 m/s         85.3 %    1 step(s), 3:00:00            no limit

One model step is 3:00:00. The reach within one step was measured for 512 of 720 interior grid points.
Signals moving at 10 m/s can be followed with processor_layers: none of the above
```

The columns are:

| Column | Meaning |
|---|---|
| guaranteed radius | All grid points within this distance can influence the prediction at a grid point in one model step. Given for the measured grid point where it is smallest. |
| farthest reach | Distance to the farthest grid point that can influence the prediction at any of the measured grid points in one step. |
| grid reached | Average share of the grid that can influence a prediction in one step. |
| speed limit | Guaranteed radius divided by the step length. Anything that moves faster, such as a front or a pressure wave, can come from outside of what the model sees. |
| boundary used | Share of the boundary points that are close enough to the interior to influence any prediction. |
| boundary reaches all | Number of autoregressive steps until all interior grid points can depend on the boundary. |
| inflow speed limit | Signals that move faster than this from the boundary arrive at some interior grid point before information from the boundary does. |

With `--required_speed` (in m/s), the command also lists the numbers of layers for which both speed limits are above the given speed. `--plot_path reach.png` saves maps of the number of steps that information needs, from each grid point to a point in the middle of the domain and from the boundary to each grid point.

The guaranteed radius, farthest reach, grid reached and speed limit are by default measured for a random sample of 512 interior grid points. A single grid point with a smaller reach, for example next to a gap in the mesh, can be missed. Use `--num_targets 0` to measure all of them, which takes longer on large grids.

For Graph-EFM, compare `--decoder_layers` instead of `--processor_layers`, and give the same `--prior_layers` and `--learn_prior` or `--no-learn_prior` as for training. The reach includes the path through the latent variable.

These are limits on what a model can represent. That a grid point is within reach does not mean that a trained model uses it well, and a mesh where everything is within reach after one layer can still benefit from more layers.

The same numbers are available in Python:

```python
from neural_lam.config import ModelConfig, load_config_and_datastore
from neural_lam.graph_reach import load_graph_edges, measure_reach

_, datastore, _ = load_config_and_datastore("<neural-lam-config-path>")
edges = load_graph_edges(datastore, "<graph-name>")
config = ModelConfig(model="graph_lam", processor_layers=4)
reach = measure_reach(datastore, edges, config)
print(reach.speed_limit)  # m/s
```

## Graph storage format

For a strict, machine-verifiable specification of the graph storage format, see the {doc}`../graph_storage_spec`.
