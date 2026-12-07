"""Mixed-polygon refinements with inherited, spatially distributed folding.

Corner triangles and central polygons partition a compatible quad mesh without
cuts. Their finite motion is inherited by fixed affine interpolation of edge
points. This changes panel connectivity, but does not create a new kinematic
family. Positive GH stiffness must be checked for each selected reference.
"""

from dataclasses import dataclass
import numpy as np

from .dynamics import Mechanism
from .uncut import quad_sheet


@dataclass
class DistributedCell:
    model: Mechanism
    parent: Mechanism
    interpolation: np.ndarray
    panel_parents: np.ndarray
    pattern: str
    n: int

    def lift(self, parent_points):
        """Lift parent coordinates (or velocities) by fixed affine weights."""
        return self.interpolation @ np.asarray(parent_points).reshape(-1,3)


def distributed_cell(pattern='pentagon', *, n=4, seed=0, fraction=.28):
    """Cut-free triangular/5–8-gon panelizations of a compatible quad sheet.

    Selection is periodic at the stored cell boundaries. Fractions are varied
    per periodic vertex to avoid relying on regular corner-clipping lengths.
    The original nodes remain the corner-triangle vertices.
    """
    if pattern not in ('pentagon','hexagon','mixed','octagon'):
        raise ValueError('Choose pentagon, hexagon, mixed or octagon')
    if not .1 <= fraction <= .38:
        raise ValueError('fraction must be between .1 and .38')
    parent=quad_sheet(n,seed=seed)
    xyz=parent.x.reshape(-1,3)
    rng=np.random.default_rng(seed+701)
    fractions=fraction*rng.uniform(.85,1.15,(n,n))

    def rc(i):
        r,c=divmod(int(i),n+1)
        return r%n,(c if r%2==0 else n-c)%n

    def chosen(i):
        r,c=rc(i)
        if pattern=='pentagon':return r%2==0 and c%2==0
        if pattern=='hexagon':return (r+c)%2==0
        if pattern=='mixed':return (r+c)%2==0 and (r,c)!=(0,0)
        return True

    weights=list(np.eye(len(xyz)))
    edge_nodes={}
    def endpoint(a,b):
        if not chosen(a):return int(a)
        key=(int(a),int(b))
        if key not in edge_nodes:
            t=fractions[rc(a)]
            w=np.zeros(len(xyz));w[a]=1-t;w[b]=t
            edge_nodes[key]=len(weights);weights.append(w)
        return edge_nodes[key]

    panels=[];owners=[]
    for j,face in enumerate(parent.panels):
        central=[]
        for k,a in enumerate(face):
            previous=endpoint(a,face[k-1])
            following=endpoint(a,face[(k+1)%4])
            if chosen(a):
                central.extend([previous,following])
                panels.append(np.array([a,following,previous]));owners.append(j)
            else:central.append(int(a))
        panels.append(np.array(central));owners.append(j)
    weights=np.array(weights)
    points=weights@xyz
    pairs=[]
    for shift in parent.lattice(parent.x).T:
        for j,p in enumerate(points):
            distances=np.linalg.norm(points-p-shift,axis=1)
            i=int(np.argmin(distances))
            if distances[i]<1e-10:pairs.append((j,i))
    bars=np.array(sorted({tuple(sorted((a,b))) for face in panels
                          for a,b in zip(face,np.roll(face,-1))}))
    model=Mechanism(points,bars,np.array(pairs),tuple(panels),parent.boundary_pairs)
    return DistributedCell(model,parent,weights,np.array(owners),pattern,n)


def periodic_hinges(model, *, tol=1e-9):
    """One record per edge of the periodic quotient, with incident panel IDs.

    Boundary copies are identified with their lattice shifts, so seam counts
    and activity metrics do not double count the unit-cell boundary.
    """
    points=model.x.reshape(-1,3)
    lattice=model.lattice(model.x)
    shifts=np.floor(points@np.linalg.pinv(lattice).T+tol).astype(int)
    canonical=points-shifts@lattice.T
    labels=[];ids={}
    for point in canonical:
        key=tuple(np.rint(point/tol).astype(int))
        if key not in ids:ids[key]=len(ids)
        labels.append(ids[key])
    result={}
    for j,face in enumerate(model.panels):
        for a,b in zip(face,np.roll(face,-1)):
            delta=shifts[b]-shifts[a]
            key=min((labels[a],labels[b],*delta),(labels[b],labels[a],*(-delta)))
            if key not in result:result[key]=dict(edge=[int(a),int(b)],panels=[])
            result[key]['panels'].append(j)
    return list(result.values())


def fold_angles(model, positions, hinges=None):
    """Signed normal-to-normal angles along fixed, consistently oriented edges."""
    hinges=periodic_hinges(model) if hinges is None else hinges
    points=np.asarray(positions).reshape(-1,3)
    normals=[]
    for face in model.panels:
        p=points[face]
        normal=np.cross(p-p.mean(axis=0),np.roll(p,-1,axis=0)-p.mean(axis=0)).sum(axis=0)
        normals.append(normal/np.linalg.norm(normal))
    normals=np.array(normals)
    angles=[]
    for hinge in hinges:
        if len(hinge['panels'])!=2:
            raise ValueError('Fold activity requires exactly two panels per periodic edge')
        a,b=hinge['edge'];i,j=hinge['panels']
        tangent=points[b]-points[a];tangent/=np.linalg.norm(tangent)
        angles.append(np.arctan2(tangent@np.cross(normals[i],normals[j]),normals[i]@normals[j]))
    return np.array(angles)


def folding_activity(model, positions, *, threshold_degrees=.5):
    """Finite-angle participation and connected components of inactive seams.

    Components group panels that stay mutually coplanar/at fixed dihedral
    along the sampled path. Compare sixteen parent-face groups against the
    two rigid bands of the earlier controls. These are path-dependent metrics,
    not a proof of irreducibility or a count of independent degrees of freedom.
    """
    hinges=periodic_hinges(model)
    angles=np.unwrap([fold_angles(model,p,hinges) for p in positions],axis=0)
    changes=np.max(np.abs(angles-angles[0]),axis=0)
    active=changes>np.deg2rad(threshold_degrees)
    energy=changes**2
    energy[changes<1e-12]=0.
    participation=float(energy.sum()**2/(len(energy)*(energy@energy))) if energy@energy else 0.
    roots=list(range(len(model.panels)))
    def root(a):
        while roots[a]!=a:
            roots[a]=roots[roots[a]];a=roots[a]
        return a
    for hinge,moving in zip(hinges,active):
        if not moving:
            a,b=map(root,hinge['panels']);roots[b]=a
    sizes={}
    for i in range(len(roots)):
        key=root(i);sizes[key]=sizes.get(key,0)+1
    components=len(sizes)
    touched={j for h,moving in zip(hinges,active) if moving for j in h['panels']}
    return dict(hinges=hinges,max_angle_changes=changes,
        threshold_degrees=float(threshold_degrees),active=active,
        active_edges=int(active.sum()),total_edges=len(active),
        active_fraction=float(active.mean()),participation_ratio=participation,
        active_panel_fraction=len(touched)/len(model.panels),
        fixed_dihedral_components=components,
        fixed_dihedral_component_sizes=sorted(sizes.values(),reverse=True),
        all_seams_active=bool(active.all()),
        minimum_change_degrees=float(np.rad2deg(changes.min())),
        maximum_change_degrees=float(np.rad2deg(changes.max())),
        median_change_degrees=float(np.rad2deg(np.median(changes))))
