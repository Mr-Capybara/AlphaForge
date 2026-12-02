"""Export the frozen Forge zoo without native factor screening or weighting."""
import pandas as pd
from alphax_benchmark.plan10_export import main


def load_pool(path):
    from gan.utils import load_pickle
    zoo = load_pickle(str(path))
    names = list(zoo.exprs_str)
    expressions = list(zoo.exprs)
    csv = pd.read_csv(path.parent / 'csv_zoo_final.csv')
    if sorted(names) != sorted(csv.exprs.tolist()):
        raise ValueError('Native Forge zoo and frozen CSV disagree')
    return names, expressions


if __name__ == '__main__':
    main(load_pool)
