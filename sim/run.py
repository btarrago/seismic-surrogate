"""Run one nonlinear response history analysis of a shear building under a scaled record."""
import time
import numpy as np
import openseespy.opensees as ops

from .structures import build_model, Building, STORY_H, DAMPING, G

COLLAPSE_DRIFT = 0.10   # peak interstory drift ratio treated as collapse
MAX_WALL_S = 60.0       # wall-clock cap per run


def run_one(b: Building, acc_g, dt, scale, tail_s=5.0):
    """Return a dict with peak drift per story, residual drift, collapse flag, and status.

    acc_g : ground acceleration (g), unscaled
    scale : amplitude factor applied to the record
    """
    t0 = time.time()
    p = build_model(b)
    n = b.n_stories

    # Rayleigh damping, 5% in modes 1 and min(3, n), on committed tangent stiffness
    lam = ops.eigen("-fullGenLapack", min(3, n))
    w1, wj = np.sqrt(lam[0]), np.sqrt(lam[-1])
    a0 = 2 * DAMPING * w1 * wj / (w1 + wj)
    a1 = 2 * DAMPING / (w1 + wj)
    ops.rayleigh(a0, 0.0, 0.0, a1)

    acc = np.concatenate([np.asarray(acc_g, float), np.zeros(int(tail_s / dt))])
    ops.timeSeries("Path", 1, "-dt", dt, "-values", *acc.tolist(), "-factor", G * scale)
    ops.pattern("UniformExcitation", 1, 1, "-accel", 1)

    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-8, 50)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")

    nsteps = len(acc)
    peak = np.zeros(n)
    status, t_now = "ok", 0.0
    disp_prev = np.zeros(n + 1)
    algos = [("Newton",), ("NewtonLineSearch", 0.8), ("ModifiedNewton", "-initial"), ("KrylovNewton",)]

    def drifts():
        d = np.array([0.0] + [ops.nodeDisp(i, 1) for i in range(1, n + 1)])
        return np.diff(d) / STORY_H

    for step in range(nsteps):
        ok = ops.analyze(1, dt)
        if ok != 0:
            # fallbacks: other algorithms, then sub-stepping
            for alg in algos[1:]:
                ops.algorithm(*alg)
                ok = ops.analyze(1, dt)
                if ok == 0:
                    break
            if ok != 0:
                ops.algorithm("NewtonLineSearch", 0.8)
                ok = ops.analyze(10, dt / 10)
            ops.algorithm("Newton")
        if ok != 0:
            status = "nonconverged"
            break
        dr = np.abs(drifts())
        np.maximum(peak, dr, out=peak)
        if peak.max() > COLLAPSE_DRIFT:
            status = "collapse_drift"
            break
        if time.time() - t0 > MAX_WALL_S:
            status = "timeout"
            break

    residual = np.abs(drifts()).max() if status == "ok" else np.nan
    collapsed = status in ("collapse_drift", "nonconverged")
    return {
        "bid": b.bid,
        "scale": scale,
        "peak_drift": peak.tolist(),
        "max_drift": float(peak.max()),
        "residual_drift": float(residual),
        "collapse": bool(collapsed),
        "status": status,
        "wall_s": round(time.time() - t0, 3),
    }
