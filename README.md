# Orienteering Problem tools

The project is organized around a shared 1-based instance format:

- node `1` is the source;
- node `n` is the sink;
- each node line contains `x`, `y`, and `score`;
- the first line contains `budget` and the legacy path-count field.

## Modules

- `problem.py`: shared instance loader and route metrics.
- `problem_generator.py`: instance generation.
- `greedy_solver.py`: greedy construction heuristic.
- `grasp_solver.py`: GRASP construction and local search.
- `exact_solver.py`: exact Gurobi model (Gurobi is imported only when solving).
- `plotting.py`: empty-instance and route plotting.
- `example/run_example.py`: runs all solvers and generates example plots.

## Example

```python
from problem import load_instance
from greedy_solver import greedy_orienteering
from grasp_solver import grasp_orienteering, grasp_orienteering_with_history
from plotting import plot_all_solutions, plot_grasp_iterations

instance = load_instance("testing/instances/example_instance.txt")
greedy_route, _ = greedy_orienteering(instance)
grasp_route, _ = grasp_orienteering(instance, seed=42)

plot_all_solutions(
    "testing/instances/example_instance.txt",
    "testing/plots/example",
    [("greedy", greedy_route), ("grasp", grasp_route)],
)

_, _, grasp_history = grasp_orienteering_with_history(
    instance,
    iterations=25,
    seed=42,
)
plot_grasp_iterations(
    "testing/instances/example_instance.txt",
    grasp_history,
    "testing/plots/example/grasp_iterations",
    iteration_indices=[0, 4, 9, 24],
)
```

`plot_all_solutions` always writes `instance.png` plus one plot per supplied
route. Every solution plot includes the route score and Euclidean route length.
For a one-call workflow, `plotting.generate_all_plots` runs greedy, GRASP, and
exact and writes all four plots. Set `include_exact=False` when Gurobi is not
available.

`grasp_orienteering_with_history` returns the best route, its score, and the
route produced by every GRASP iteration. `plot_grasp_iterations` overlays the
selected iterations in one image: early routes are translucent, while the
final selected route is darkest. Omitting `iteration_indices` overlays the
complete history. The image includes the final score and route length.

To generate the complete example output, run:

```bash
python example/run_example.py
```

This writes `example/plots/instance.png`, `greedy.png`, `grasp.png`,
`exact.png`, `subtour.png`, and `grasp_iterations_overlay.png`, which contains
five evenly spaced GRASP routes overlaid in different colors and opacities.
The subtour plot shows a source-to-sink route plus a separate closed cycle
through nodes 4, 8, and 3. It includes the cycle score, combined distance,
and budget; the combined distance is checked against the budget.

Generated training instances belong in `training/instances`; held-out instances
belong in `testing/instances`. Existing benchmark instances are also stored
under `testing/instances`.
