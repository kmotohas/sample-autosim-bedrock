"""Pre-production gate: sensitivity of the vehicle wake to the inlet distance.

Fixed production setup (KBC, 5.0 m tunnel, 48 cells per body height, clearance 0.25 m, Re_L 1500).
Children: (slant 0 deg, 25 deg) x (upstream 2H, 8H, 16H), H = 0.6 m body height.
Gate (pre-registered): choose the shortest upstream distance whose St and mean Cd differ by
less than 1% from the 16H run, at BOTH slants. `python -m sim_xlb.upstream report DIR` decides.
"""

from itertools import product
import json
import sys
from pathlib import Path

from .records import trace
from .tunnel import Case
from .validate import parser, write

CASES = list(product((0., 25.), (2, 8, 16)))


def case(index):
    angle, upstream_h = CASES[index]
    front = .6*upstream_h
    return Case(dx=.6/48, angle=angle, clearance=.25, reynolds=1500., front=front,
                length=front+5.2, height=5., collision='kbc')


def evaluate(index):
    angle, upstream_h = CASES[index]
    record = trace(case(index), 15)
    return dict(index=index, angle=angle, upstream_h=upstream_h, **record)


def report(directory):
    rows = {(row['angle'], row['upstream_h']): row
            for row in (json.loads(path.read_text()) for path in sorted(Path(directory).glob('*.json')))}
    table, passing = [], {}
    for angle in (0., 25.):
        base = rows.get((angle, 16))
        for upstream_h in (2, 8, 16):
            row = rows.get((angle, upstream_h))
            if not row or not base:
                table.append(dict(angle=angle, upstream_h=upstream_h, missing=True))
                continue
            d_st, d_cd = row['st']/base['st']-1, row['cd']/base['cd']-1
            d_cl = row['cl']/base['cl']-1
            ok = abs(d_st) < .01 and abs(d_cd) < .01
            passing.setdefault(upstream_h, []).append(ok)
            table.append(dict(angle=angle, upstream_h=upstream_h, st=row['st'], cd=row['cd'], cl=row['cl'],
                              d_st=d_st, d_cd=d_cd, d_cl=d_cl, within_gate=ok))
    complete = all(len(passing.get(h, [])) == 2 for h in (2, 8, 16))
    chosen = min((h for h in (2, 8, 16) if all(passing.get(h, [False]))), default=None) if complete else None
    return dict(rows=table, complete=complete, chosen_upstream_h=chosen)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'report':
        print(json.dumps(report(sys.argv[2]), indent=2))
    else:
        args = parser(len(CASES))
        write(args.out/f'{args.index:04d}.json', evaluate(args.index))
