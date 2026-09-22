import math
import random


def generate_orienteering_instance(
    filename,
    n_nodes,
    map_size=100,
    budget_factor=1.5,
    seed=None
):
    """
    Generate a random Orienteering Problem instance.

    Parameters
    ----------
    filename : str
        Output file name.

    n_nodes : int
        Total number of nodes including start and end.

    map_size : float
        Coordinates are sampled from [0, map_size].

    budget_factor : float
        Tmax = budget_factor * direct start-end distance.

    seed : int or None
        Random seed.
    """

    if seed is not None:
        random.seed(seed)

    # Start node
    start_x = random.uniform(0, map_size)
    start_y = random.uniform(0, map_size)

    # End node
    end_x = random.uniform(0, map_size)
    end_y = random.uniform(0, map_size)

    nodes = [
        (start_x, start_y, 0),  # start
        (end_x, end_y, 0),      # end
    ]

    # Remaining nodes
    for _ in range(n_nodes - 2):

        x = random.uniform(0, map_size)
        y = random.uniform(0, map_size)

        score = random.uniform(5, 15)

        nodes.append((x, y, score))

    # Direct start-end distance
    d_start_end = math.dist(
        (start_x, start_y),
        (end_x, end_y)
    )

    # Always feasible
    tmax = budget_factor * d_start_end

    with open(filename, "w") as f:

        f.write(f"{tmax:.2f}\t1\n")

        for x, y, score in nodes:
            f.write(
                f"{x:.3f}\t{y:.3f}\t{score}\n"
            )



for n in list(range(1, 11, 1)):

    # generate_orienteering_instance(
    #     filename=f"train_seed{n}.txt",
    #     n_nodes=50,
    #     budget_factor=2.5,
    #     seed=n
    # )

    generate_orienteering_instance(
            filename=f"examples/example_instance.txt",
            n_nodes=10,
            budget_factor=7,
            seed=4110111
        )