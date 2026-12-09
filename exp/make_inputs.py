"""Trusted projection of a truth archive onto the interface §3 inference boundary."""
import argparse
from pathlib import Path

import numpy as np

from data import conditions, frames, mapped, windows


def make_inputs(source, output):
    if source.resolve() == output.resolve():
        raise ValueError('output cannot overwrite truth')
    with mapped(source) as data:
        pairs = list(windows(data))
        rows, ids, starts = map(np.asarray, zip(*pairs))
        np.savez(output, frames=np.stack([frames(data, row, slice(start, start+4)) for row, _, start in pairs]),
                 condition_id=ids, start=starts, solid_mask=data['solid_mask'][rows],
                 dt=data['dt'][rows], scalars=conditions(data)[rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    make_inputs(args.truth, args.out or args.truth.with_name(args.truth.stem + '_inputs.npz'))
