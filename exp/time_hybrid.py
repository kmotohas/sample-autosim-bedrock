"""Pilot one real training epoch and four validation windows under an eight-CPU affinity."""
import argparse
import json
import os
from pathlib import Path

from baselines.hybrid import Hybrid, train
from data import mapped, training_subset


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))[:8]
    os.sched_setaffinity(0, cpus)
    with mapped(args.directory/'train_pool.npz') as pool, mapped(args.directory/'val.npz') as val:
        training, _ = training_subset(pool, 16, args.directory/'condition_order.json')
        pilot_val = {key: value[:1] for key, value in val.items() if value.ndim}
        stats = train(Hybrid(0, 'cpu'), training, pilot_val, 1, 0)['training']
        predicted = 3*(stats['update_seconds']*384/16 + stats['validation_seconds']*len(val['condition_id']))
        print(json.dumps(dict(cpus=cpus, validation_conditions=len(val['condition_id']), pilot=stats,
                              projected_training_and_validation_seconds=predicted), indent=2))
