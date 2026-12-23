"""Render a complete array's results, refusing partial or mismatched case sets."""

import argparse
import csv
import json
import sys

from pathlib import Path
from . import map as shedding
from . import validate


def report(mode,directory):
    indices = {'validate':range(validate.DOMAIN_START),'domain':range(validate.DOMAIN_START,len(validate.CASES)),
               'map':range(len(shedding.CASES))}[mode]
    output = csv.writer(sys.stdout)
    rows = [json.loads((directory/f'{index:04d}.json').read_text()) for index in indices]
    for index,row in zip(indices,rows):
        if row['index']!=index: raise ValueError('index mismatch')
    if mode=='domain':
        output.writerow(['index','collision','Re','Xu_D','Xd_D','lateral','St','Cd','Cl_rms','stationary',
                         'within_Qu_tolerances','steps','trace_seconds','effective_LUPS'])
        for row in rows:
            output.writerow([row['index'],row['collision'],*row['args'],*[row[key] for key in
                ('st','cd','cl','stationary','within_qu_tolerances','steps','trace_seconds','effective_lups')]])
        return
    if mode=='map':
        output.writerow(['collision','slant_deg','clearance_m','height_m','Re_L','St_medium','St_fine','consistent'])
        for row in rows:
            output.writerow([row[key] for key in ('collision','angle','clearance','height','reynolds')]+
                            [row['medium']['st'],row['fine']['st'],row['shedding_consistent']])
        return
    output.writerow(['collision','case','parameters','St','Cd','Cl_rms','D80/D40_minus_one_St_Cd_Cl',
                     'range_St','shear_nu','pulse_return_over_incident','within_tolerances'])
    coarse = {}
    for row in rows:
        collision,kind,args = row['collision'],row['kind'],row['args']
        delta,band = [],''
        if kind=='cylinder':
            reynolds,diameter,blockage = args
            band = '0.164–0.166' if reynolds==100 else '0.19–0.20'
            key = collision,reynolds,blockage
            values = [row[name] for name in ('st','cd','cl')]
            if diameter==40: coarse[key] = values
            else: delta = [fine/base-1 if fine is not None and base else None for fine,base in zip(values,coarse[key])]
        output.writerow([collision,kind,args,*[row.get(name) for name in ('st','cd','cl')],delta,band,
                         row.get('observed'),row.get('return_over_incident'),row.get('passed')])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('mode',choices=('map','validate','domain'))
    cli.add_argument('directory',type=Path)
    args = cli.parse_args()
    report(args.mode,args.directory)
