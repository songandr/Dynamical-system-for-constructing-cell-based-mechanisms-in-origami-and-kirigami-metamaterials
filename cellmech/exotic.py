"""Exploratory non-planar periodic kirigami cells with cuts and rigid plates.

These are geometric candidates, not claimed literature novelties. A candidate
must pass the stiffness/GH screens and a finite-motion rigidity check before it
is described as a mechanism. Every face here is a convex triangle or quad.
"""

from dataclasses import dataclass
import numpy as np

from .dynamics import Mechanism


@dataclass
class Candidate:
    name: str
    model: Mechanism
    description: str
    holes: tuple
    plates: tuple
    seed: int


PATTERNS = {
    'saddle-window': (4, ((1,1),), (), 'A corrugated saddle with one open quadrilateral window.'),
    'twin-window': (6, ((1,1),(4,4)), ((2,3),), 'Two separated apertures coupled through a rigid quadrilateral.'),
    'pinwheel': (6, ((1,1),(1,4),(4,1),(4,4)), ((2,2),(2,3),(3,2)),
                 'Four apertures around an asymmetric cluster of rigid plates.'),
    'serpentine': (6, ((2,1),(2,2),(3,2),(3,3)), ((0,1),(0,4),(1,4),(4,0),(4,4),(5,2)),
                   'A connected zigzag slot with six rigid plates balancing its flexibility.'),
    'six-eye': (6, ((1,1),(1,3),(1,5),(4,0),(4,2),(4,4)), ((0,2),(2,0),(2,4),(3,2),(5,3)),
               'Six staggered windows linked by a mixed triangle-and-quad membrane.'),
}


def make_candidate(name='pinwheel', *, seed=0, amplitude=.22):
    if name not in PATTERNS:
        raise ValueError(f'Unknown candidate; choose {tuple(PATTERNS)}')
    n, holes, plates, description = PATTERNS[name]
    rng = np.random.default_rng(seed)
    # Unique torus vertices; boundary copies are generated exactly afterwards.
    row, col = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    u, v = col.ravel()/n, row.ravel()/n
    xy = np.column_stack((u,v)) + rng.normal(0,.065/n,(n*n,2))
    phase = .35*seed
    z = amplitude * (np.sin(2*np.pi*u + .55*np.sin(2*np.pi*v)+phase)
                     * np.cos(2*np.pi*v-phase)
                     + .3*np.sin(4*np.pi*v+2*np.pi*u))
    z += rng.normal(0, .13*amplitude, n*n)

    def unique(r,c):
        return (r % n)*n + c % n

    def xy_at(r,c):
        return xy[unique(r,c)] + [c//n, r//n]

    # Quad planarity is linear in heights when x/y are held fixed. Project only
    # the initial heights, never the dynamics, onto these geometric constraints.
    constraints = []
    for r,c in plates:
        corners = [(r,c),(r,c+1),(r+1,c+1),(r+1,c)]
        plane = np.column_stack((np.array([xy_at(*p) for p in corners]),np.ones(4)))
        weights = np.array([(-1)**i*np.linalg.det(np.delete(plane,i,axis=0)) for i in range(4)])
        weights /= np.linalg.norm(weights)
        equation = np.zeros(n*n)
        for w,p in zip(weights,corners):
            equation[unique(*p)] += w
        constraints.append(equation)
    if constraints:
        a = np.array(constraints)
        z -= a.T @ np.linalg.lstsq(a @ a.T, a @ z, rcond=None)[0]

    def node(r,c):
        return r*(n+1)+c

    points = np.array([[*xy_at(r,c),z[unique(r,c)]] for r in range(n+1) for c in range(n+1)])
    points -= points[0]
    panels = []
    # Different diagonal choices break lattice symmetries without changing the
    # number of bars. Every unmerged triangle is rigid by its three edge lengths.
    diagonals = rng.integers(0,2,(n,n))
    for r in range(n):
        for c in range(n):
            if (r,c) in holes:
                continue
            a,b,d,e = node(r,c),node(r,c+1),node(r+1,c+1),node(r+1,c)
            if (r,c) in plates:
                panels.append(np.array([a,b,d,e]))
            elif diagonals[r,c]:
                panels.extend((np.array([a,b,d]),np.array([a,d,e])))
            else:
                panels.extend((np.array([a,b,e]),np.array([b,d,e])))
    bars = np.array(sorted({tuple(sorted((p[i],p[(i+1)%len(p)])))
                            for p in panels for i in range(len(p))}))
    pairs = np.array([[node(r,0),node(r,n)] for r in range(n+1)]
                     + [[node(0,c),node(n,c)] for c in range(n)])
    boundary = np.array([[node(0,0),node(0,n)],[node(0,0),node(n,0)]])
    model = Mechanism(points,bars,pairs,tuple(panels),boundary)
    return Candidate(name,model,description,holes,plates,seed)


def nonplanar_kirigami_reference():
    """The user's newer local MATLAB test 10, transcribed without modification."""
    x = np.array([[0.,0.,0.], [1.,0.,0.], [1.5,.866025403784439,0.],
        [2.42498380420824,1.10120656141742,.298487495628985],
        [1.92498380420824,1.96723196520186,.298487495628985],
        [1.25881904510252,2.69078345443299,.117662286775130],
        [.258819045102521,2.69078345443299,.117662286775130],
        [-.666164759105717,2.4556022968,-.180825208853856],
        [0.,1.73205080756888,0.],[-.5,.866025403784439,0.],[1.,1.73205080756888,0.]])
    panels = tuple(np.array(p)-1 for p in ([1,2,3,11,9,10],[3,4,5,11],
                   [5,6,11],[6,7,9,11],[7,8,9]))
    pairs = np.array([[1,4],[10,5],[1,7],[2,6],[8,3]])-1
    bars = np.array([[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9],
                     [9,10],[1,10],[3,11],[9,11],[5,11],[6,11],[7,9]])-1
    return Mechanism(x,bars,pairs,panels,np.array([[1,4],[1,7]])-1)
