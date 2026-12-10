"""Short matched-time screen at the low-clearance, 40 degree corner; not a pilot."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np

from cfd.solver_v2 import Grid, PhysicalTunnel
from .run_pilot import params


def screen(settings):
    speed, reynolds, closure = settings
    condition = dict(params(4), reynolds_number=reynolds, inflow_speed=reynolds/20)
    tunnel = PhysicalTunnel(condition, Grid(1.5, speed, smagorinsky=closure, sponge_heights=0., ramp_times=0.))
    stride = round(tunnel.height/speed)
    envelope, after_warmup = [1., 1., 0.], None
    first = None
    for time in range(1, 121):
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            for _ in range(stride):
                tunnel.step()
        density, ux, uy = tunnel.moments()
        if not np.isfinite(density).all() or density.min() <= 0:
            return settings, time, 'invalid', first, envelope, after_warmup
        low, high, mach = float(density.min()), float(density.max()), float(np.hypot(ux, uy).max()*np.sqrt(3))
        envelope = [min(envelope[0], low), max(envelope[1], high), max(envelope[2], mach)]
        if time*stride*speed >= 10*tunnel.grid.shape[1]:
            if after_warmup is None:
                after_warmup = [low, high, mach]
            else:
                after_warmup = [min(after_warmup[0], low), max(after_warmup[1], high), max(after_warmup[2], mach)]
        if first is None and (low < .97 or high > 1.03 or mach > .2):
            first = time
    return settings, time, 'finite', first, envelope, after_warmup


if __name__ == '__main__':
    configurations = [(speed, 1000, closure) for speed in (.03, .02) for closure in (0., .16)]
    configurations += [(.03, 800, 0.), (.03, 600, 0.)]
    with ProcessPoolExecutor(len(configurations)) as pool:
        for row in pool.map(screen, configurations):
            print(*row, flush=True)
