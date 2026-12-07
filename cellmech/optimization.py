"""Geometry optimization helpers with an analytic effective-mode gradient."""

from itertools import combinations
import numpy as np

from .geometry import construct_x
from .stiffness import cross_matrix, condensed_stiffness


def stiffness_energy_gradient(model,x,u):
    """Gradient of u.T @ K(x) @ u at fixed u, using the rigid-fit envelope."""
    points=np.asarray(x).reshape(-1,3)
    velocity=np.asarray(u).reshape(-1,3)
    gradient=np.zeros_like(points)
    for panel in model.panels:
        r=points[panel]-points[panel].mean(axis=0)
        v=velocity[panel]-velocity[panel].mean(axis=0)
        crosses=np.array([cross_matrix(p) for p in r])
        h=sum(a.T@a for a in crosses)
        omega=np.linalg.solve(h,sum(a.T@b for a,b in zip(crosses,v)))
        residual=v-crosses@omega
        local=-4*np.cross(omega,residual)
        local-=local.mean(axis=0)
        np.add.at(gradient,panel,local)
    return gradient.ravel()


class PeriodicDesign:
    """Optimize unique vertices of a square periodic reference, anchoring node 0.

    The lattice, topology, and panel memberships remain fixed. Larger polygons
    have explicit coplanarity equations; minimum projected areas and convex
    turns prevent collapse and loss of genuine polygon corners.
    """
    def __init__(self,model,n=6):
        self.model=model;self.n=n
        self.ids=np.array([(r%n)*n+c%n for r in range(n+1) for c in range(n+1)])
        self.offsets=np.array([[c//n,r//n,0.] for r in range(n+1) for c in range(n+1)])
        points=model.x.reshape(-1,3)
        unique=np.zeros((n*n,3))
        for i,index in enumerate(self.ids):unique[index]=points[i]-self.offsets[i]
        self.anchor=unique[0].copy()
        self.q0=unique.ravel()[3:].copy()
        self.large=[p for p in model.panels if len(p)>3]
        self.planarity=[]
        for panel in self.large:
            tri=max(combinations(panel,3),key=lambda p:np.linalg.norm(np.cross(points[p[1]]-points[p[0]],points[p[2]]-points[p[0]])))
            diameter=max(np.linalg.norm(points[a]-points[b]) for a,b in combinations(panel,2))
            self.planarity.extend(((*tri,int(v)),diameter**3) for v in panel if v not in tri)
        self.triangles=[p for p in model.panels if len(p)==3]
        self._cache=None

    def points(self,q):
        unique=np.r_[self.anchor,q].reshape(-1,3)
        return unique[self.ids]+self.offsets

    def pullback(self,gradient):
        a=np.zeros((self.n*self.n,3))
        np.add.at(a,self.ids,np.asarray(gradient).reshape(-1,3))
        return a.ravel()[3:]

    def evaluate(self,q):
        if self._cache is not None and np.array_equal(q,self._cache[0]):return self._cache[1]
        points=self.points(q);x=points.ravel()
        k=self.model.stiffness(x)
        xmap=construct_x(x,3)[:,:3]
        c,p,gh=condensed_stiffness(k,xmap,self.model.null_basis)
        values,vectors=np.linalg.eigh(c)
        e=vectors[:,0];u=p@xmap@e
        gradient=stiffness_energy_gradient(self.model,x,u).reshape(-1,3)
        tensor=np.array([[e[0],e[2]/2,0.],[e[2]/2,e[1],0.],[0.,0.,0.]])
        gradient+=2*(k@u).reshape(-1,3)@tensor
        ghvalues,ghvectors=np.linalg.eigh(gh)
        w=self.model.null_basis@ghvectors[:,0]
        ghgradient=stiffness_energy_gradient(self.model,x,w)
        result=dict(eigenvalues=values,strain=e,velocity=u,gradient=self.pullback(gradient),
                    gh_min=ghvalues[0],gh_gradient=self.pullback(ghgradient))
        self._cache=(np.array(q).copy(),result)
        return result

    def objective(self,q):return float(self.evaluate(q)['eigenvalues'][0])
    def objective_jac(self,q):return self.evaluate(q)['gradient']

    def coplanarity(self,q,jac=False):
        points=self.points(q);values=[];derivatives=[]
        for (a,b,c,d),scale in self.planarity:
            v,w,z=points[b]-points[a],points[c]-points[a],points[d]-points[a]
            values.append(np.dot(v,np.cross(w,z))/scale)
            if jac:
                g=np.zeros_like(points)
                g[b]=np.cross(w,z)/scale;g[c]=np.cross(z,v)/scale;g[d]=np.cross(v,w)/scale
                g[a]=-g[b]-g[c]-g[d]
                derivatives.append(self.pullback(g))
        return np.array(derivatives) if jac else np.array(values)

    def quality(self,q):
        p=self.points(q)
        triangles=np.array(self.triangles)
        a=p[triangles[:,1],:2]-p[triangles[:,0],:2]
        b=p[triangles[:,2],:2]-p[triangles[:,0],:2]
        areas=a[:,0]*b[:,1]-a[:,1]*b[:,0]
        turns=[]
        for panel in self.large:
            edges=np.roll(p[panel,:2],-1,axis=0)-p[panel,:2]
            following=np.roll(edges,-1,axis=0)
            cross=edges[:,0]*following[:,1]-edges[:,1]*following[:,0]
            turns.extend(cross/(np.linalg.norm(edges,axis=1)*np.linalg.norm(following,axis=1)))
        lengths=np.linalg.norm(p[self.model.bars[:,1]]-p[self.model.bars[:,0]],axis=1)
        heights=p[:,2]
        return np.r_[areas/.01-.08, lengths/.1-.3,
                     np.array(turns)-np.sin(np.deg2rad(4.)), np.std(heights)/.1-.65]
