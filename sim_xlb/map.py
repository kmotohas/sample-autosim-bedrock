"""One row per condition, paired grids within a child, four independent wake signals."""

from itertools import product
import os
import numpy as np

from .records import trace
from .tunnel import Case
from .validate import parser, write

CASES = list(product((0.,25.),(.25,.4),(2.4,5.),(600.,1500.,3000.)))


def evaluate(index,collision):
    angle,clearance,height,reynolds = CASES[index]
    rows = []
    for cells in (48,96):
        record = trace(Case(dx=.6/cells,height=height,reynolds=reynolds,clearance=clearance,angle=angle,collision=collision),15)
        frequencies = record['frequencies']
        record['agreement'] = bool(record['stationary'] and record['cycles']>=15 and min(record['powers'])>=.65
                                   and np.ptp(frequencies)<=.03*np.median(frequencies))
        rows.append(record)
    medium,fine = rows
    matched = bool(all(row['agreement'] for row in rows) and abs(medium['st']/fine['st']-1)<=.03
                   and abs(medium['cd']/fine['cd']-1)<=.05 and abs(medium['cl']/fine['cl']-1)<=.10)
    return dict(index=index,angle=angle,clearance=clearance,height=height,reynolds=reynolds,
                collision=collision,medium=medium,fine=fine,shedding_consistent=matched)


if __name__ == '__main__':
    args = parser(len(CASES))
    write(args.out/f'{args.index:04d}.json',evaluate(args.index,os.environ['COLLISION']))
