"""Joint reference/multiple-isometric-state optimization for mixed polygons."""

import numpy as np
from scipy.sparse import coo_matrix

from .optimization import PeriodicDesign
from .dynamics import Mechanism,integrate
from .diagnostics import rigidity_pairs


class FiniteDesign:
    """Fit finite states at prescribed nonzero macroscopic strain progress.

    Shared reference panel distances and explicit plane equations are used at
    every frame. Successful collocation is only a candidate: the dynamical ODE
    and additional configurations must validate a finite mechanism afterwards.
    """
    def __init__(self,design,q_reference,times=(-.06,-.03,-.003,.003,.03,.06),tether=1e-5):
        self.d=design;self.nq=len(q_reference);self.block=self.nq+3
        self.times=np.array(times);self.tether=tether
        self.q_reference=np.array(q_reference)
        x=design.points(q_reference).ravel();base=design.model
        model=Mechanism(x,base.bars,base.periodic_pairs,base.panels,base.boundary_pairs)
        self.e0=model.initial_state()[:3]
        pairs=rigidity_pairs(model)
        self.pairs=pairs
        p=x.reshape(-1,3)
        self.lengths2=np.sum((p[pairs[:,0]]-p[pairs[:,1]])**2,axis=1)
        blocks=[];progress=[]
        for time in times:
            r=integrate(model,abs(time),reverse=time<0,rtol=1e-8,atol=1e-10,max_step=.002,require_zero_mode=True)
            q=r.y[:,-1];s=q[3:6]
            blocks.append(np.r_[self.unique(q[6:].reshape(-1,3),s),s])
            progress.append((s-[1,1,0])@self.e0)
        self.progress=np.array(progress)
        self.initial=np.r_[q_reference,*blocks]
        self.tether_scale=np.tile([.055,.055,.22],self.nq//3)

    def unique(self,p,s):
        tensor=np.array([[s[0],s[2]/2,0],[s[2]/2,s[1],0],[0,0,1.]])
        a=p-self.d.offsets@tensor.T
        unique=np.zeros((self.d.n*self.d.n,3))
        for i,index in enumerate(self.d.ids):unique[index]=a[i]
        return unique.ravel()[3:]

    def points(self,block):
        unique=np.r_[self.d.anchor,block[:self.nq]].reshape(-1,3)
        s=block[-3:]
        tensor=np.array([[s[0],s[2]/2,0],[s[2]/2,s[1],0],[0,0,1.]])
        return unique[self.d.ids]+self.d.offsets@tensor.T

    def plane(self,p,offset,weight,rows,cols,vals,residual):
        for (a,b,c,d),scale in self.d.planarity:
            v,w,z=p[b]-p[a],p[c]-p[a],p[d]-p[a]
            row=len(residual);residual.append(weight*np.dot(v,np.cross(w,z))/scale)
            gradients=[np.cross(w,z),np.cross(z,v),np.cross(v,w)]
            gradients.insert(0,-sum(gradients))
            for vertex,g in zip((a,b,c,d),gradients):
                g=g*weight/scale
                self.add_vertex(row,vertex,g,offset,rows,cols,vals)

    def add_vertex(self,row,vertex,g,offset,rows,cols,vals):
        index=self.d.ids[vertex]
        if index:
            for axis in range(3):
                rows.append(row);cols.append(offset+3*(index-1)+axis);vals.append(g[axis])
        if offset:
            a,b=self.d.offsets[vertex,:2]
            macro=[g[0]*a,g[1]*b,(g[0]*b+g[1]*a)/2]
            for j,value in enumerate(macro):
                rows.append(row);cols.append(offset+self.nq+j);vals.append(value)

    def evaluate(self,parameters,jac=False):
        x=self.d.points(parameters[:self.nq]);pairs=self.pairs
        dx=x[pairs[:,0]]-x[pairs[:,1]]
        lengthx=np.sum(dx*dx,axis=1)
        residual=[];rows=[];cols=[];values=[]
        self.plane(x,0,10.,rows,cols,values,residual)
        for index,progress in enumerate(self.progress):
            offset=self.nq+index*self.block
            p=self.points(parameters[offset:offset+self.block])
            delta=p[pairs[:,0]]-p[pairs[:,1]]
            weight=1/max(abs(progress),.001)
            for i,(a,b) in enumerate(pairs):
                row=len(residual)
                residual.append(weight*(delta[i]@delta[i]-lengthx[i])/(2*self.lengths2[i]))
                g0=weight*dx[i]/self.lengths2[i]
                g1=weight*delta[i]/self.lengths2[i]
                self.add_vertex(row,a,-g0,0,rows,cols,values)
                self.add_vertex(row,b,g0,0,rows,cols,values)
                self.add_vertex(row,a,g1,offset,rows,cols,values)
                self.add_vertex(row,b,-g1,offset,rows,cols,values)
            self.plane(p,offset,10*weight,rows,cols,values,residual)
            row=len(residual)
            s=parameters[offset+self.nq:offset+self.block]
            residual.append(10*weight*((s-[1,1,0])@self.e0-progress))
            for j in range(3):
                rows.append(row);cols.append(offset+self.nq+j);values.append(10*weight*self.e0[j])
        # Small first-stage geometry tether; set to zero for final refinement.
        delta=(parameters[:self.nq]-self.q_reference)/self.tether_scale
        for j,value in enumerate(delta):
            rows.append(len(residual));cols.append(j);values.append(self.tether/self.tether_scale[j])
            residual.append(self.tether*value)
        quality=self.d.quality(parameters[:self.nq])
        active=np.flatnonzero(quality<0.)
        if len(active) and jac:
            quality_jac=np.zeros((len(active),self.nq));h=1e-6
            for j in range(self.nq):
                q=parameters[:self.nq].copy();q[j]+=h
                qp=self.d.quality(q)[active];q[j]-=2*h
                quality_jac[:,j]=(qp-self.d.quality(q)[active])/(2*h)
        for j,value in enumerate(quality):
            row=len(residual);residual.append(.3*min(value,0.))
            if jac and value<0:
                position=int(np.flatnonzero(active==j)[0])
                for k,v in enumerate(.3*quality_jac[position]):
                    rows.append(row);cols.append(k);values.append(v)
        if jac:
            return coo_matrix((values,(rows,cols)),shape=(len(residual),len(parameters))).tocsr()
        return np.array(residual)

    def fun(self,q):return self.evaluate(q)
    def jac(self,q):return self.evaluate(q,jac=True)
