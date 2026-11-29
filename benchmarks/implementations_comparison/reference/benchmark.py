import time

import numpy as np

from reference.mpdata import solver_mpdata, cyclic

def run(psi, Cx, Cy, metadata, iters):
    hlo = metadata["halo"]

    if hlo > 0:
        Cx = np.pad(Cx, ((0, 0), (hlo, hlo)), mode="wrap")
        Cy = np.pad(Cy, ((hlo, hlo), (0, 0)), mode="wrap")

    times = []

    solver = solver_mpdata(bcx=cyclic, bcy=cyclic, nx=metadata["size_x"], ny=metadata["size_y"], n_iters=metadata["n_iters"])
    solver.state()[:] = psi
    solver.courant(0)[:, :] = Cx
    solver.courant(1)[:, :] = Cy
    solver.solve(metadata["steps"])

    for _ in range(iters):
        solver = solver_mpdata(bcx=cyclic, bcy=cyclic, nx=metadata["size_x"], ny=metadata["size_y"], n_iters=metadata["n_iters"])
        solver.state()[:] = np.copy(psi)
        solver.courant(0)[:, :] = Cx
        solver.courant(1)[:, :] = Cy

        start = time.perf_counter()
        solver.solve(metadata["steps"])
        end = time.perf_counter()

        times.append(end - start)

    return solver.state(), times