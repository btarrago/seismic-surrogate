"""Parametric nonlinear shear buildings in OpenSeesPy.

Each building is a stack of lumped floor masses connected by story springs.
Story spring = bilinear hysteresis (Steel01) in parallel with a negative-stiffness
P-Delta spring, so buildings can lose lateral stability and collapse.

Fixed for all buildings (simplified scope): uniform floor mass and story height,
uniform elastic story stiffness, 5% Rayleigh damping, no strength degradation.
Varied: number of stories, T1, base shear strength ratio, post-yield stiffness ratio.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.stats import qmc

G = 9.81
FLOOR_MASS = 1.0e5      # kg per floor (value cancels out of drift results)
STORY_H = 3.66          # m (12 ft)
DAMPING = 0.05

# Parameter ranges for sampling
RANGES = {
    "n_stories": (3, 12),
    "T1": None,                 # set from height, see sample_buildings
    "gamma": (0.05, 0.30),      # base shear at yield / total weight
    "alpha": (0.0, 0.05),       # post-yield stiffness ratio (before P-Delta)
}


@dataclass
class Building:
    bid: int
    n_stories: int
    T1: float
    gamma: float
    alpha: float

    # derived quantities, filled by build_properties()
    def properties(self):
        n = self.n_stories
        m = FLOOR_MASS
        # elastic stiffness of a uniform shear building with mass m per floor: tune k to hit T1
        K0 = np.diag(np.r_[2 * np.ones(n - 1), 1.0]) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
        lam1 = np.linalg.eigvalsh(K0)[0]
        k = m * (2 * np.pi / self.T1) ** 2 / lam1
        # story yield strengths follow an ELF-type (inverted triangle) story shear distribution
        W = n * m * G
        heights = STORY_H * np.arange(1, n + 1)
        cvx = heights / heights.sum()
        story_shear_shape = np.cumsum(cvx[::-1])[::-1]       # fraction of base shear carried by each story
        Fy = self.gamma * W * story_shear_shape
        # P-Delta: gravity load above each story / story height
        P = m * G * np.arange(n, 0, -1)
        kpd = P / STORY_H
        return dict(k=k, Fy=Fy, kpd=kpd, m=m)


def sample_buildings(n, seed=0, start_id=0):
    """Latin hypercube over (stories, T1 scatter, first-story yield drift, alpha).

    T1 follows the ASCE 7 approximate-period trend for the height (steel MRF coefficients),
    times a scatter factor in [0.6, 1.6]. Strength is set through the first-story yield drift
    (log-uniform 0.4%-1.5%, typical of real frames) and converted to the base shear ratio gamma;
    combinations giving gamma outside [0.04, 0.5] are redrawn."""
    rng = np.random.default_rng(seed)
    s = qmc.LatinHypercube(d=4, seed=seed).random(n)
    out = []
    for i, (u_n, u_t, u_y, u_a) in enumerate(s):
        while True:
            ns = int(np.floor(3 + u_n * 10))                 # 3..12
            Ta = 0.028 * (ns * 12.0) ** 0.8                  # ASCE 7 Ct, x for steel MRF
            T1 = Ta * np.exp(np.log(0.6) + u_t * (np.log(1.6) - np.log(0.6)))
            theta_y = np.exp(np.log(0.004) + u_y * (np.log(0.015) - np.log(0.004)))
            b = Building(start_id + i, ns, round(float(T1), 4), 1.0, round(float(u_a * 0.05), 4))
            p = b.properties()                               # gamma=1 -> Fy per unit gamma
            gamma = theta_y * p["k"] * STORY_H / p["Fy"][0]
            if 0.04 <= gamma <= 0.5:
                b.gamma = round(float(gamma), 4)
                out.append(b)
                break
            u_t, u_y = rng.random(), rng.random()            # redraw period and yield drift
    return out


def build_model(b: Building):
    """Build the OpenSeesPy model for building b. Returns its properties dict."""
    import openseespy.opensees as ops
    p = b.properties()
    n = b.n_stories
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(0, 0.0)
    ops.fix(0, 1)
    for i in range(1, n + 1):
        ops.node(i, 0.0)
        ops.mass(i, p["m"])
        # Steel01 with hardening b defined relative to elastic stiffness; P-Delta added in parallel
        ops.uniaxialMaterial("Steel01", 100 + i, float(p["Fy"][i - 1]), float(p["k"]), float(b.alpha))
        ops.uniaxialMaterial("Elastic", 200 + i, -float(p["kpd"][i - 1]))
        ops.uniaxialMaterial("Parallel", i, 100 + i, 200 + i)
        ops.element("zeroLength", i, i - 1, i, "-mat", i, "-dir", 1)
    return p


def modal_periods(b: Building, nmodes=3):
    """Periods from OpenSees eigen analysis (elastic, includes P-Delta softening)."""
    import openseespy.opensees as ops
    build_model(b)
    nm = min(nmodes, b.n_stories)
    lam = ops.eigen("-fullGenLapack", nm)
    return [2 * np.pi / np.sqrt(l) for l in lam]


def as_dict(b: Building):
    return asdict(b)
