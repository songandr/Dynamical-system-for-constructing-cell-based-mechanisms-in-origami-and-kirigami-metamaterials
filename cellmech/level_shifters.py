"""Active triangle/pentagon/hexagon origami from level-shifter chains.

Literature benchmark: Evans, Lang, Magleby & Howell (2015),
doi:10.1098/rsos.150067, Figures 22 and 24. Mixed chain-orientation sequences
are generated variations, not claimed novel. Unlike coplanar corner clipping,
these constructions admit motion at every periodic panel interface.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation

from .dynamics import Mechanism
from .distributed import periodic_hinges


PATTERNS = {
    'pentagon': (1, 1),
    'hexagon': (1, -1),
    'mixed-paired': (1, 1, -1, -1),
    'mixed-isolated': (1, 1, 1, -1),
}


def flat_pattern(signs=(1,1), *, ny=2, alpha=np.pi/6):
    """Build the planar crease graph, then walk its actual polygonal faces.

    Each chain has alternating triangles of heights h and k with h*k=1.
    Equal neighboring orientations introduce a split pentagonal interface;
    opposite orientations introduce a hexagonal interface. All vertices have
    degree four on the periodic quotient. Uniform scaling sets flat ell_1=1.
    """
    signs=tuple(signs);nx=len(signs)
    if nx<2 or any(s not in (-1,1) for s in signs) or ny<2:
        raise ValueError('Use at least two chains, signs +/-1, and ny>=2')
    if not 0<alpha<np.pi/4:
        raise ValueError('alpha must be between 0 and pi/4')
    h=np.tan(alpha);k=1/h;height=h+k
    gap=2*h/(k-h);spacing=2+2*gap
    graph={};coordinates={}

    def orientation(j):return signs[j%nx]

    def point(key):
        kind,j,r=key
        if kind=='P':return np.array([(j+.5)*spacing,r*height,0.])
        offset,dy={'T':(0,0),
                   'L':(-1,h if orientation(j)==1 else k),
                   'R':(1,h if orientation(j)==1 else k)}[kind]
        return np.array([j*spacing+offset,r*height+dy,0.])

    def edge(a,b):
        graph.setdefault(a,set()).add(b);graph.setdefault(b,set()).add(a)
        coordinates[a]=point(a);coordinates[b]=point(b)

    for j in range(-3,nx+4):
        for r in range(-3,ny+4):
            for side in ('L','R'):
                edge(('T',j,r),(side,j,r))
                edge(('T',j,r+1),(side,j,r))
            edge(('L',j,r),('R',j,r))
            if orientation(j)==orientation(j+1):
                shift=int(orientation(j)==-1)
                edge(('R',j,r),('P',j,r+shift))
                edge(('L',j+1,r),('P',j,r+shift))
                edge(('P',j,r),('P',j,r+1))
            else:
                edge(('R',j,r),('L',j+1,r-orientation(j)))

    neighbors={a:sorted(bs,key=lambda b:np.arctan2(*(coordinates[b]-coordinates[a])[[1,0]]))
               for a,bs in graph.items()}
    visited=set();faces=[]
    for a in graph:
        for b in sorted(graph[a]):
            if (a,b) in visited:continue
            current=start=(a,b);cycle=[]
            for _ in range(2000):
                u,v=current
                if current in visited:break
                visited.add(current);cycle.append(u)
                adjacent=neighbors[v];i=adjacent.index(u)
                current=(v,adjacent[(i-1)%len(adjacent)])
                if current==start:
                    p=np.array([coordinates[q] for q in cycle]);center=p.mean(axis=0)
                    area=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
                    if (area>1e-8 and -1e-8<=center[0]<nx*spacing-1e-8
                        and -1e-8<=center[1]<ny*height-1e-8):faces.append(cycle)
                    break
    used=sorted({q for face in faces for q in face});ids={q:i for i,q in enumerate(used)}
    points=np.array([coordinates[q] for q in used])/(nx*spacing)
    panels=tuple(np.array([ids[q] for q in face]) for face in faces)
    pairs=[];boundary=[]
    for shift in ([1.,0,0],[0,ny*height/(nx*spacing),0]):
        added=[]
        for i,p in enumerate(points):
            distances=np.linalg.norm(points-p-shift,axis=1);j=int(np.argmin(distances))
            if distances[j]<1e-10:added.append((i,j))
        if not added:raise RuntimeError('Missing periodic boundary representatives')
        pairs.extend(added);boundary.append(added[0])
    edges=np.array(sorted({tuple(sorted((a,b))) for face in panels
                           for a,b in zip(face,np.roll(face,-1))}))
    return Mechanism(points,edges,np.array(pairs),panels,np.array(boundary))


def _vertex_branches(rays):
    """Finite degree-four branches in half-angle tangent coordinates.

    Enumerate the sine/cosine multiplier forms and sign conventions, retaining
    only branches whose spherical rotation products close at two finite
    parameters. Zero multipliers are excluded: they give inactive creases.
    """
    theta=np.arctan2(rays[:,1],rays[:,0]);relative=(theta-theta[0])%(2*np.pi)
    sectors=np.diff(np.r_[relative,2*np.pi]);a,b=sectors[:2]
    candidates=[]
    for numerator,denominator in ((np.sin((a+b)/2),np.sin((a-b)/2)),
                                  (np.cos((a+b)/2),np.cos((a-b)/2))):
        if abs(denominator)>1e-10:
            k=numerator/denominator
            if abs(k)>1e-10:candidates.extend((k,-k,1/k,-1/k))
    found=[]
    for k in candidates:
        for opposite in (-1,1):
            for paired in (-1,1):
                v=np.array([1.,k,opposite,paired*k]);valid=True
                for t in (.13,.7):
                    rotation=np.eye(3)
                    for ray,angle in zip(rays,2*np.arctan(t*v)):
                        rotation=rotation@Rotation.from_rotvec(ray*angle).as_matrix()
                    if np.linalg.norm(rotation-np.eye(3))>1e-10:valid=False
                if valid and not any(np.linalg.norm(v-u)<1e-8 for u in found):found.append(v)
    return found


def branch_assignments(model, *, max_solutions=32):
    """Match local finite folding branches around all periodic vertices.

    Local closure is insufficient for a translational unit cell: some returned
    assignments have rotational monodromy. Reference construction below rejects
    them by checking actual repeated-node translation vectors.
    """
    hinges=periodic_hinges(model);points=model.x.reshape(-1,3);lattice=model.lattice(model.x)
    inverse=np.linalg.pinv(lattice)
    canonical=points-np.floor(points@inverse.T+1e-9).astype(int)@lattice.T
    ids={};labels=[]
    for p in canonical:
        key=tuple(np.round(p,10))
        if key not in ids:ids[key]=len(ids)
        labels.append(ids[key])
    incidences=[[] for _ in ids];edge_ids={}

    def edge_key(a,b):
        shift=np.rint(inverse@(points[b]-points[a]-(canonical[b]-canonical[a]))).astype(int)
        return min((labels[a],labels[b],*shift),(labels[b],labels[a],*(-shift)))

    for i,hinge in enumerate(hinges):
        a,b=hinge['edge'];vector=points[b]-points[a];vector/=np.linalg.norm(vector)
        incidences[labels[a]].append((i,vector));incidences[labels[b]].append((i,-vector))
        edge_ids[edge_key(a,b)]=i
    constraints=[]
    for incidence in incidences:
        if len(incidence)!=4:raise ValueError('Expected degree-four periodic vertices')
        incidence.sort(key=lambda pair:np.arctan2(pair[1][1],pair[1][0]))
        constraints.append((np.array([q[0] for q in incidence]),
                            _vertex_branches(np.array([q[1] for q in incidence]))))
    assigned=np.full(len(hinges),np.nan);visited=np.zeros(len(constraints),bool);answers=[]

    def search():
        if len(answers)>=max_solutions:return
        if visited.all():answers.append(assigned.copy());return
        j=max(np.flatnonzero(~visited),key=lambda j:np.isfinite(assigned[constraints[j][0]]).sum())
        edges,branches=constraints[j];known=np.isfinite(assigned[edges]);old=assigned[edges].copy()
        visited[j]=True
        for vector in branches:
            scale=assigned[edges[known]][0]/vector[known][0] if known.any() else 1.
            if known.any() and np.max(abs(scale*vector[known]-assigned[edges[known]]))>1e-8:continue
            assigned[edges]=scale*vector;search();assigned[edges]=old
        visited[j]=False
    search()
    ordinary={tuple(sorted((int(a),int(b)))):edge_ids[edge_key(a,b)] for a,b in model.bars}
    return hinges,answers,ordinary


@dataclass
class LevelShifter:
    flat: Mechanism
    weights: np.ndarray
    edge_ids: dict
    reference_parameter: float
    model: Mechanism | None = None
    search_records: tuple = ()

    def points(self,parameter, *, return_errors=False):
        """Fold actual panels by finite hinge rotations and check loop closure.

        The flat root panel fixes the initial pose. A final rigid rotation puts
        the two lattice translations in the xy plane. This is a geometric
        family; neither an ODE step nor panel-distance projection is used.
        """
        model=self.flat;flat=model.x.reshape(-1,3);owners={}
        for j,face in enumerate(model.panels):
            for a,b in zip(face,np.roll(face,-1)):
                owners.setdefault(tuple(sorted((a,b))),[]).append(j)
        poses={0:(np.eye(3),np.zeros(3))};queue=[0];closure=0.
        for j in queue:
            rotation,translation=poses[j]
            for a,b in zip(model.panels[j],np.roll(model.panels[j],-1)):
                key=tuple(sorted((a,b)))
                for neighbor in owners[key]:
                    if neighbor==j:continue
                    axis=flat[b]-flat[a];axis/=np.linalg.norm(axis)
                    angle=2*np.arctan(parameter*self.weights[self.edge_ids[key]])
                    r=rotation@Rotation.from_rotvec(axis*angle).as_matrix()
                    t=rotation@flat[a]+translation-r@flat[a]
                    if neighbor in poses:
                        closure=max(closure,np.linalg.norm(r-poses[neighbor][0]),np.linalg.norm(t-poses[neighbor][1]))
                    else:poses[neighbor]=(r,t);queue.append(neighbor)
        if len(poses)!=len(model.panels):raise ValueError('Stored panel patch is disconnected')
        points=np.zeros_like(flat);counts=np.zeros(len(flat))
        for j,(rotation,translation) in poses.items():
            for i in model.panels[j]:points[i]+=rotation@flat[i]+translation;counts[i]+=1
        if np.any(counts==0):raise ValueError('Unused unconstrained node')
        points/=counts[:,None]
        lattice=model.lattice(points)
        normal=np.cross(lattice[:,0],lattice[:,1]);normal/=np.linalg.norm(normal)
        axis=lattice[:,0]/np.linalg.norm(lattice[:,0]);basis=np.array([axis,np.cross(normal,axis),normal])
        points=points@basis.T;points-=points[0]
        pairs=model.periodic_pairs;translations=points[pairs[:,1]]-points[pairs[:,0]]
        periodic=0.
        for vector in model.lattice(model.x).T:
            mask=np.linalg.norm(flat[pairs[:,1]]-flat[pairs[:,0]]-vector,axis=1)<1e-9
            periodic=max(periodic,float(np.ptp(translations[mask],axis=0).max()))
        return (points,float(closure),periodic) if return_errors else points


@lru_cache(maxsize=32)
def make_level_shifter(pattern='pentagon', *, alpha=np.pi/6, opening=.5, ny=None):
    """Select an all-active, translational, simple-mechanism folded reference.

    opening is max |tan(rho/2)|, avoiding initialization at the singular flat
    state. All returned geometry is rigidly folded from the planar pattern.
    Treat cached models as immutable, just as other reference constructors.
    """
    if pattern not in PATTERNS:raise ValueError(f'Choose {tuple(PATTERNS)}')
    if not 0<opening<=1.5:raise ValueError('Use 0 < opening <= 1.5')
    ny=(4 if pattern.startswith('mixed-') else 2) if ny is None else ny
    flat=flat_pattern(PATTERNS[pattern],alpha=alpha,ny=ny)
    _,assignments,edge_ids=branch_assignments(flat)
    records=[]
    for index,weights in enumerate(assignments):
        weights=weights/max(abs(weights));family=LevelShifter(flat,weights,edge_ids,opening)
        points,closure,periodic=family.points(opening,return_errors=True)
        row=dict(branch=index,closure_error=closure,periodic_error=periodic)
        if max(closure,periodic)>1e-9:
            row['accepted']=False;records.append(row);continue
        model=Mechanism(points,flat.bars,flat.periodic_pairs,flat.panels,flat.boundary_pairs)
        try:model.initial_state(require_zero_mode=True)
        except (ValueError,np.linalg.LinAlgError) as error:
            row.update(accepted=False,reason=str(error));records.append(row);continue
        row['accepted']=True;records.append(row)
        family.model=model;family.search_records=tuple(records)
        return family
    raise RuntimeError(f'No acceptable translational active branch: {records}')
