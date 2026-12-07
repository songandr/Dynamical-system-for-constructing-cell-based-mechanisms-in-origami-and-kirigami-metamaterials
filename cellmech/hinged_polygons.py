"""Mechanism-aware embeddings of the existing mixed-polygon topologies.

Two straight periodic hinge lines separate corrugated bands. The polygon and
triangle connectivity is unchanged. This guarantees an explicit finite folding
family; a separate GH check is required to establish uniqueness at a reference.
"""

import numpy as np
from scipy.linalg import null_space

from .dynamics import Mechanism
from .uncut import mixed_polygon_sheet


def seed_hinged_reference(kind='pentagon',*,seed=0,angle=.4,amplitude=.07):
    n=6;base=mixed_polygon_sheet(kind,seed=seed)
    points=base.x.reshape(n+1,n+1,3)
    xy=points[:n,:n,:2].reshape(-1,2).copy()
    for row in (0,3):
        xy[row*n:(row+1)*n,0]=np.arange(n)/n
        xy[row*n:(row+1)*n,1]=row/n
    xy[:,1]/=np.cos(angle)
    rng=np.random.default_rng(seed)
    z=rng.normal(0,amplitude,n*n)
    fixed=np.array([r*n+c for r in (0,3) for c in range(n)])
    z[fixed]=0.;free=np.setdiff1d(np.arange(n*n),fixed)
    ids=np.array([(r%n)*n+c%n for r in range(n+1) for c in range(n+1)])
    local=np.array([[*(xy[(r%n)*n+c%n]+[c//n,(r//n)/np.cos(angle)]),z[(r%n)*n+c%n]]
                    for r in range(n+1) for c in range(n+1)])
    equations=[]
    for panel in base.panels:
        if len(panel)==3:continue
        weights=null_space(np.column_stack((local[panel,:2],np.ones(len(panel)))).T)
        for w in weights.T:
            row=np.zeros(n*n)
            for vertex,value in zip(panel,w):row[ids[vertex]]+=value
            equations.append(row)
    a=np.array(equations)[:,free]
    z[free]-=a.T@np.linalg.lstsq(a@a.T,a@z[free],rcond=None)[0]
    local[:,2]=z[ids]
    world=local.copy();h=.5/np.cos(angle)
    for row in range(n+1):
        section=slice(row*(n+1),(row+1)*(n+1));band=0 if row<=3 else 1
        y=local[section,1]-band*h;v=local[section,2]
        theta=angle if band==0 else -angle
        world[section,1]=np.cos(theta)*y-np.sin(theta)*v+band*.5
        world[section,2]=np.sin(theta)*y+np.cos(theta)*v+band*.5*np.tan(angle)
    return Mechanism(world,base.bars,base.periodic_pairs,base.panels,base.boundary_pairs)


class HingedFamily:
    """An explicit isometric family of a compatible 6×6 mixed-polygon cell."""
    def __init__(self,model,angle=.4):
        self.model=model;self.angle=angle;self.h=.5/np.cos(angle)
        self.reference=model.x.reshape(7,7,3)
        self.local=self.reference.copy()
        for row in range(7):
            band=0 if row<=3 else 1
            y=self.reference[row,:,1]-band*.5
            z=self.reference[row,:,2]-band*.5*np.tan(angle)
            a=angle if band==0 else -angle
            self.local[row,:,1]=np.cos(a)*y+np.sin(a)*z
            self.local[row,:,2]=-np.sin(a)*y+np.cos(a)*z

    def points(self,angle):
        world=self.local.copy()
        for row in range(7):
            band=0 if row<=3 else 1
            y,z=self.local[row,:,1],self.local[row,:,2]
            a=angle if band==0 else -angle
            world[row,:,1]=np.cos(a)*y-np.sin(a)*z+band*self.h*np.cos(angle)
            world[row,:,2]=np.sin(a)*y+np.cos(a)*z+band*self.h*np.sin(angle)
        return world.reshape(-1,3)

    def points_at_time(self,t,*,reverse=False):
        stretch=1.+(-t if reverse else t)
        cosine=stretch*np.cos(self.angle)
        if abs(cosine)>1:
            raise ValueError('Requested time exceeds this folding branch')
        return self.points(np.arccos(cosine))


def hinge_constraints(design,angle=.4):
    rows=[];values=[]
    for row in (0,3):
        for column in range(6):
            index=row*6+column
            if index==0:continue
            for axis,value in ((1,row/6),(2,0. if row==0 else .5*np.tan(angle))):
                equation=np.zeros(len(design.q0));equation[3*(index-1)+axis]=1.
                rows.append(equation);values.append(value)
    return np.array(rows),np.array(values)


def optimize_hinged_reference(kind='pentagon',*,seed=1,angle=.4,gh_margin=1e-4):
    """Find a nearby hinge-compatible embedding of the same mixed topology.

    Minimize weighted coordinate change to the locked reference, with explicit
    planar-face, hinge-line, quality and GH constraints. This is a structured
    geometry search, not a claim that unconstrained eigenvalue minimization
    alone found a finite-flexible pattern.
    """
    from scipy.optimize import minimize,Bounds
    from .optimization import PeriodicDesign
    d=PeriodicDesign(mixed_polygon_sheet(kind,seed=seed))
    start=PeriodicDesign(seed_hinged_reference(kind,seed=seed,angle=angle)).q0
    matrix,rhs=hinge_constraints(d,angle)
    weights=np.tile([1.,1.,.5],len(start)//3)
    fun=lambda q:np.mean((weights*(q-d.q0))**2)
    jac=lambda q:2*weights**2*(q-d.q0)/len(q)
    extent=np.tile([.09,.09,.5],len(start)//3)
    lower=np.minimum(d.q0-extent,start-.02);upper=np.maximum(d.q0+extent,start+.02)
    constraints=[dict(type='eq',fun=lambda q:matrix@q-rhs,jac=lambda q:matrix),
        dict(type='eq',fun=d.coplanarity,jac=lambda q:d.coplanarity(q,jac=True)),
        dict(type='ineq',fun=d.quality),
        dict(type='ineq',fun=lambda q:np.array([d.evaluate(q)['gh_min']/gh_margin-1]),
             jac=lambda q:d.evaluate(q)['gh_gradient'][None,:]/gh_margin)]
    result=minimize(fun,start,jac=jac,method='SLSQP',bounds=Bounds(lower,upper),
                    constraints=constraints,options=dict(ftol=1e-14,maxiter=500))
    if (not result.success or abs(d.coplanarity(result.x)).max()>1e-9
        or abs(matrix@result.x-rhs).max()>1e-9 or d.quality(result.x).min() < -1e-8
        or d.evaluate(result.x)['gh_min'] < gh_margin*(1-1e-7)):
        raise RuntimeError(f'Geometry optimization did not produce a feasible design: {result.message}')
    base=d.model
    model=Mechanism(d.points(result.x),base.bars,base.periodic_pairs,base.panels,base.boundary_pairs)
    model.initial_state(require_zero_mode=True)
    return model,result,d
