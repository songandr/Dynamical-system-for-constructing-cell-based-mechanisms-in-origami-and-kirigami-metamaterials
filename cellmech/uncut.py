"""Cut-free exploratory quad and mixed-polygon origami references."""

import numpy as np
from scipy.linalg import null_space

from .dynamics import Mechanism
from .geometry import parallelogram_origami


def periodic_edge_counts(model,tol=1e-9):
    """Count polygon-edge incidences on the periodic quotient, including shifts."""
    points=model.x.reshape(-1,3)
    lattice=model.lattice(model.x)
    coeff=points@np.linalg.pinv(lattice).T
    shifts=np.floor(coeff+tol).astype(int)
    canonical=points-shifts@lattice.T
    ids={};labels=[]
    for point in canonical:
        key=tuple(np.rint(point/tol).astype(int))
        if key not in ids:ids[key]=len(ids)
        labels.append(ids[key])
    counts={}
    for panel in model.panels:
        for a,b in zip(panel,np.roll(panel,-1)):
            i,j=labels[a],labels[b]
            delta=shifts[b]-shifts[a]
            forward=(i,j,*delta)
            backward=(j,i,*(-delta))
            key=min(forward,backward)
            counts[key]=counts.get(key,0)+1
    return counts


def quad_sheet(n=6,*,seed=0,compatible=True):
    """Irregular n×n parallelogram sheet, with no removed cells.

    Two horizontal edge directions are repeated with nonuniform lengths.
    compatible=False perturbs these directions independently as a control.
    A zero mode is still checked numerically rather than assumed from the recipe.
    """
    if not isinstance(n,int) or n<2 or n%2:
        raise ValueError('n must be a positive even integer')
    rng=np.random.default_rng(seed)
    a=np.array([1.,.45,0.]);b=np.array([.8,-.35,0.])
    vec=np.zeros((3,2*n))
    for i in range(n):
        vec[:,i]=(a if i%2==0 else b)*rng.uniform(.7,1.3)/n
        if not compatible:
            vec[1,i]+=rng.normal(0,.13/n)
        vec[:,n+i]=[rng.uniform(-.4,.4)/n,rng.uniform(.7,1.3)/n,
                     (-1)**i*rng.uniform(.3,1.)/n]
    x,panels,bars,pairs=parallelogram_origami(n,vec)
    points=x.reshape(-1,3)
    ordered=[]
    for p in panels:
        xy=points[p,:2]-points[p,:2].mean(axis=0)
        ordered.append(p[np.argsort(np.arctan2(xy[:,1],xy[:,0]))])
    return Mechanism(x,bars,pairs,tuple(ordered),np.array([pairs[0],pairs[n+1]]))


def mixed_polygon_sheet(kind='hexagon',*,seed=0,n=6):
    """An uncut periodic triangle mesh containing genuine planar 5–10-gons.

    These candidates are deliberately not labeled mechanisms. Planarity is
    imposed in the initial geometry; their stiffness spectrum determines
    whether any shape-changing zero mode survives.
    """
    if kind in ('heptagon','octagon','nonagon','decagon'):
        return _higher_polygon_sheet(kind,seed=seed,n=n)
    if kind not in ('hexagon','pentagon') or n<4:
        raise ValueError("Use kind='hexagon' or 'pentagon' and n>=4")
    rng=np.random.default_rng(seed)
    r,c=np.meshgrid(np.arange(n),np.arange(n),indexing='ij')
    u,v=c.ravel()/n,r.ravel()/n
    xy=np.column_stack((u,v))+rng.normal(0,.025/n,(n*n,2))
    z=.18*np.sin(2*np.pi*u+.3*seed)*np.cos(2*np.pi*v)+rng.normal(0,.025,n*n)
    patches=[(1,1),(n-2,n-3)]
    merged={};skip=set();large=[]
    def unique(r,c):return r%n*n+c%n
    def node(r,c):return r*(n+1)+c
    for row,col in patches:
        # Put both mid-edge vertices outward so the new polygon is convex and
        # has genuine extra corners, rather than collinear quad subdivisions.
        xy[unique(row,col+1),1]=(row-.14)/n
        xy[unique(row+1,col+1),1]=(row+1.14)/n
        a,b,d,e,f,g=[(row,col),(row,col+1),(row,col+2),
                     (row+1,col+2),(row+1,col+1),(row+1,col)]
        if kind=='hexagon':
            poly=[a,b,d,e,f,g]
            merged[(row,col)]=[poly]
        else:
            poly=[b,d,e,f,g]
            merged[(row,col)]=[poly,[a,b,g]]
        large.append(poly)
        skip.update(((row,col),(row,col+1)))
    constraints=[]
    for poly in large:
        xy_poly=np.array([xy[unique(*p)]+[p[1]//n,p[0]//n] for p in poly])
        a=np.column_stack((xy_poly,np.ones(len(poly))))
        for weights in null_space(a.T).T:
            equation=np.zeros(n*n)
            for w,p in zip(weights,poly):equation[unique(*p)]+=w
            constraints.append(equation)
    constraints=np.array(constraints)
    z-=constraints.T@np.linalg.lstsq(constraints@constraints.T,constraints@z,rcond=None)[0]
    points=np.array([[*(xy[unique(r,c)]+[c//n,r//n]),z[unique(r,c)]]
                     for r in range(n+1) for c in range(n+1)])
    points-=points[0]
    panels=[]
    for r in range(n):
        for c in range(n):
            if (r,c) in merged:
                panels.extend(np.array([node(*p) for p in poly]) for poly in merged[(r,c)])
            if (r,c) in skip:continue
            a,b,d,e=node(r,c),node(r,c+1),node(r+1,c+1),node(r+1,c)
            panels.extend((np.array([a,b,d]),np.array([a,d,e])))
    bars=np.array(sorted({tuple(sorted((p[i],p[(i+1)%len(p)]))) for p in panels for i in range(len(p))}))
    pairs=np.array([[node(r,0),node(r,n)] for r in range(n+1)]
                   +[[node(0,c),node(n,c)] for c in range(n)])
    boundary=np.array([[node(0,0),node(0,n)],[node(0,0),node(n,0)]])
    return Mechanism(points,bars,pairs,tuple(panels),boundary)


def _higher_polygon_sheet(kind,*,seed,n):
    sides={'heptagon':7,'octagon':8,'nonagon':9,'decagon':10}[kind]
    width=(sides+1)//2-1 if sides%2 else sides//2-1
    if n<width+2:raise ValueError('Grid is too small for this polygon patch')
    rng=np.random.default_rng(seed)
    r,c=np.meshgrid(np.arange(n),np.arange(n),indexing='ij')
    u,v=c.ravel()/n,r.ravel()/n
    xy=np.column_stack((u,v))+rng.normal(0,.025/n,(n*n,2))
    z=.18*np.sin(2*np.pi*u+.3*seed)*np.cos(2*np.pi*v)+rng.normal(0,.025,n*n)
    patches=[(1,1),(n-2,n-width-1)]
    large=[];merged={};skip=set()
    def unique(r,c):return r%n*n+c%n
    def node(r,c):return r*(n+1)+c
    for row,col in patches:
        for k in range(1,width):
            bulge=.32*np.sin(np.pi*k/width)/n
            xy[unique(row,col+k),1]=row/n-bulge
            xy[unique(row+1,col+k),1]=(row+1)/n+bulge
        polygon=([(row,col+k) for k in range(width+1)]
                 +[(row+1,col+k) for k in range(width,-1,-1)])
        if sides%2:
            corner=[polygon[0],polygon[1],polygon[-1]]
            polygon=polygon[1:]
            merged[row,col]=[polygon,corner]
        else:merged[row,col]=[polygon]
        large.append(polygon)
        skip.update((row,col+k) for k in range(width))
    equations=[]
    for polygon in large:
        p=np.array([xy[unique(*v)] for v in polygon])
        for weights in null_space(np.column_stack((p,np.ones(len(p)))).T).T:
            equation=np.zeros(n*n)
            for w,vertex in zip(weights,polygon):equation[unique(*vertex)]+=w
            equations.append(equation)
    equations=np.array(equations)
    z-=equations.T@np.linalg.lstsq(equations@equations.T,equations@z,rcond=None)[0]
    points=np.array([[*(xy[unique(r,c)]+[c//n,r//n]),z[unique(r,c)]]
                     for r in range(n+1) for c in range(n+1)])
    points-=points[0]
    panels=[]
    for r in range(n):
        for c in range(n):
            if (r,c) in merged:panels.extend(np.array([node(*v) for v in p]) for p in merged[r,c])
            if (r,c) in skip:continue
            a,b,d,e=node(r,c),node(r,c+1),node(r+1,c+1),node(r+1,c)
            panels.extend((np.array([a,b,d]),np.array([a,d,e])))
    bars=np.array(sorted({tuple(sorted((p[i],p[(i+1)%len(p)]))) for p in panels for i in range(len(p))}))
    pairs=np.array([[node(r,0),node(r,n)] for r in range(n+1)]
                   +[[node(0,c),node(n,c)] for c in range(n)])
    return Mechanism(points,bars,pairs,tuple(panels),np.array([[node(0,0),node(0,n)],[node(0,0),node(n,0)]]))
