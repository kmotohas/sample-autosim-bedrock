"""Fit six seed-zero configurations, retain the winner, then fit seeds one and two."""

import json
from copy import copy

from models import WIDTH
from train import fit, parser


def tune(args):
    runs = []
    for lr in (3e-4, 1e-4, 3e-5):
        for width in (WIDTH[args.model], 2 * WIDTH[args.model]):
            trial = copy(args)
            trial.seed, trial.lr, trial.width = 0, lr, width
            trial.out = args.out / f'seed0-lr{lr}-w{width}'
            report = fit(trial)
            runs.append(dict(path=trial.out.name, lr=lr, width=width, score=report['best_score']))
    valid = [run for run in runs if run['score'] is not None]
    if not valid:
        raise RuntimeError('all six validation rollouts failed')
    winner = min(valid, key=lambda run: run['score'])
    (args.out / 'choice.json').write_text(json.dumps(dict(winner=winner, grid=runs), indent=2))
    for seed in (1, 2):
        trial = copy(args)
        trial.seed, trial.lr, trial.width = seed, winner['lr'], winner['width']
        trial.out = args.out / f'seed{seed}'
        fit(trial)


if __name__ == '__main__':
    tune(parser().parse_args())
