"""The eight reference configurations in mechanism_evolution.m."""

from dataclasses import dataclass

import numpy as np

from .dynamics import Mechanism
from .geometry import parallelogram_origami


NAMES = {1: "four-bar", 2: "perturbed-square", 3: "rotating-squares",
         4: "kagome", 5: "miura", 6: "parallelogram", 7: "eggbox", 8: "morph"}


@dataclass
class Example:
    name: str
    model: Mechanism
    duration: float
    reverse: bool


def _matlab_pairs(values):
    """Only example literals use MATLAB labels; public connectivity is zero-based."""
    return np.asarray(values, dtype=int) - 1


def _random_vectors(n, seed):
    if not isinstance(n, (int, np.integer)) or n < 2 or n % 2:
        raise ValueError("n must be a positive even integer")
    # Reproduce the construction, not MATLAB's implementation of normrnd.
    rng = np.random.default_rng(seed)
    positive = rng.normal(np.pi/4, np.pi/12, n) + np.repeat([0., np.pi/2], n//2)
    negative = rng.normal(-np.pi/4, np.pi/12, n-2) + np.repeat([0., np.pi/2], n//2-1)
    vec = np.zeros((3, 2*n))
    for axis in range(2):
        for i in range(n-1):
            theta = positive[axis*n//2 + i//2] if i % 2 == 0 else negative[axis*(n//2-1) + i//2]
            vec[:2, axis*n+i] = [np.cos(theta), np.sin(theta)]
        vec[:2, axis*n:axis*n+n-1] /= n * np.sqrt(2)/2
        vec[:, axis*n+n-1] = np.eye(3)[:, axis] - vec[:, axis*n:axis*n+n-1].sum(axis=1)
    mountain = rng.normal(.5, .2, n//2)
    valley = rng.normal(-.5, .2, n//2-1)
    vec[2, n::2] = mountain
    vec[2, n+1:-1:2] = valley
    vec[2, -1] = -vec[2, n:-1].sum()
    return vec


def make_example(case=8, *, n=6, seed=3, center=(.25, .4), theta=np.pi/2,
                 xi=.05*np.pi/4, flattening=True, shear=False, morph_mode=None):
    """Create a reference example by name or number.

    Random parallelogram cells use NumPy's seeded generator; save/import x for
    comparisons with MATLAB's different normal random-number generator.
    Eigenvector signs are canonical in Python. Example direction flags account
    for this convention; use an explicit e0 to match a particular MATLAB run.
    morph_mode='miura' or 'eggbox' selects the newer shared transition reference
    and opposite initial directions; None retains the older GitHub reference.
    """
    if isinstance(case, str):
        lookup = {name: number for number, name in NAMES.items()}
        case = int(case) if case.isdigit() else lookup.get(case)
    if case not in NAMES:
        raise ValueError(f"Unknown example; choose 1–8 or one of {tuple(NAMES.values())}")
    if morph_mode is not None and (case != 8 or morph_mode not in ('miura', 'eggbox')):
        raise ValueError("morph_mode must be 'miura' or 'eggbox' and requires the Morph example")
    panels = None
    if case == 1:
        x = np.array([[0., 0.], [1., 0.], [1+np.cos(theta), np.sin(theta)],
                      [np.cos(theta), np.sin(theta)]])
        x[np.abs(x) < 1e-15] = 0.
        bars = _matlab_pairs([[1,2], [3,4], [1,4], [2,3]])
        pairs = _matlab_pairs([[1,2], [4,3], [1,4]])
        boundary = _matlab_pairs([[1,2], [1,4]])
        duration, reverse = 1., False
    elif case == 2:
        x = np.array([[0.,0.], [1.,0.], [2.,0.], [2.,1.], [1.,1.],
                      [0.,1.], [0.,2.], [1.,2.], [2.,2.]])
        x[4] += center
        bars = _matlab_pairs([[1,2], [2,3], [3,4], [4,5], [5,6], [6,7],
                             [7,8], [8,9], [2,5], [1,6], [5,8], [4,9]])
        pairs = _matlab_pairs([[1,3], [6,4], [7,9], [1,7], [2,8]])
        boundary = _matlab_pairs([[1,3], [1,7]])
        duration, reverse = 1., False
    elif case == 3:
        c, s = np.cos(xi), np.sin(xi)
        x = .5/(c+s) * np.array([[0.,0.], [c,-s], [s+c,c-s], [2*s+c,-s],
             [2*s+2*c,0.], [s+2*c,c], [2*s+2*c,2*c], [2*s+c,2*c+s],
             [s+c,c+s], [c,2*c+s], [0.,2*c], [s,c]])
        bars = _matlab_pairs([[1,2], [2,3], [3,4], [4,5], [5,6], [6,7],
             [7,8], [8,9], [9,10], [10,11], [11,12], [1,12], [3,12],
             [3,6], [6,9], [9,12], [1,3], [3,5], [7,9], [9,11]])
        pairs = _matlab_pairs([[1,5], [11,7], [2,10], [4,8]])
        boundary = _matlab_pairs([[1,5], [2,10]])
        duration, reverse = .511, False
    elif case == 4:
        angle = np.pi/2 + .99*np.pi/6
        x = np.zeros((8,2))
        x[1] = [1.,0.]
        x[2] = x[1] + [np.cos(angle), -np.sin(angle)]
        x[3] = x[2] + [np.cos(np.pi/3), np.sin(np.pi/3)]
        x[4] = x[3] + [-np.cos(np.pi/3+angle), np.sin(np.pi/3+angle)]
        x[5] = x[4] - [1.,0.]
        x[6] = x[4] - x[2]
        x[7] = [np.cos(np.pi/3), np.sin(np.pi/3)]
        bars = _matlab_pairs([[1,2], [2,3], [3,4], [4,5], [5,6], [6,7],
                             [7,8], [1,8], [2,8], [6,8]])
        pairs = _matlab_pairs([[1,3], [8,4], [7,5], [1,6], [2,5]])
        boundary = _matlab_pairs([[1,3], [1,6]])
        duration, reverse = 1.4, False
    else:
        if case == 5:
            vec = np.array([[1.,1.,0.,0.], [.2,-.2,1.,1.], [0.,0.,1.,-1.]])/2
            duration, reverse = (.31, False) if flattening else (.4, True)
        elif case == 6:
            vec = _random_vectors(n, seed)
            duration, reverse = .5, True
        else:
            vec = np.array([[1.,1.,0.,0.], [0.,0.,1.,1.], [.5,-.5,.5,-.5]])/2
            duration, reverse = (.346, False) if flattening else (3.58, True)
        grid_n = n if case == 6 else 2
        x, panels, bars, pairs = parallelogram_origami(grid_n, vec)
        boundary = np.array([pairs[0], pairs[grid_n+1]])
        if case == 5 and shear:
            x = np.array([[0.,0.,0.], [.636828212556466,.301327900039711,1.51674513879982e-5],
                [.902368927062183,0.,0.], [1.29418604239371,.223710694618478,.217593713193951],
                [1.02860453621252,.525027541972545,.217608511651365],
                [.391817115331531,.223710694618478,.217593713193951],
                [.783611624891224,.447462290995219,0.], [1.42043983744769,.748790191034930,0.],
                [1.68598055195341,.447462290995219,0.]]).ravel()
            duration = 3.4
        if case == 8:
            alpha, beta, phi = np.pi/3, 4*np.pi/18, 8*np.pi/18
            if morph_mode is None:
                psi = np.arccos(np.cos(2*alpha) + 2*(np.cos(beta)-np.cos(alpha)*np.cos(phi))**2/np.sin(phi)**2)
            else:
                # The newer MATLAB examples branch from psi=2*beta, where v2_x=0.
                # Both named modes use exactly this same reference geometry.
                psi = 2*beta
            b = abs(np.cos(alpha)/np.cos(beta))
            v1 = [np.sqrt(np.cos(psi/2)**2-np.cos(alpha)**2)/np.cos(psi/2), 0., np.cos(alpha)/np.cos(psi/2)]
            v2 = [b*np.sqrt(np.cos(psi/2)**2-np.cos(beta)**2)/np.cos(psi/2), 0., -b*np.cos(beta)/np.cos(psi/2)]
            v3 = [0., np.sin(psi/2), np.cos(psi/2)]
            v4 = [0., np.sin(psi/2), -np.cos(psi/2)]
            x, _, _, _ = parallelogram_origami(2, np.array([v1,v2,v3,v4]).T)
            duration, reverse = 1., True
            if morph_mode is not None:
                duration, reverse = (1.209, True) if morph_mode == 'miura' else (1.368, False)
    name = NAMES[case] if morph_mode is None else f'morph-{morph_mode}'
    return Example(name, Mechanism(x, bars, pairs, panels, boundary), duration, reverse)
