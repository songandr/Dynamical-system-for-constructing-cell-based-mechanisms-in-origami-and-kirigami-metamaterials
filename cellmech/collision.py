"""Sampled, zero-thickness strict triangle-interior intersection checks."""

import itertools
import numpy as np


def _cross2(a,b):
    return a[0]*b[1]-a[1]*b[0]


def _coplanar_overlap(a,b,normal,tol):
    axis = int(np.argmax(np.abs(normal)))
    p = [v.copy() for v in np.delete(a,axis,axis=1)]
    q = np.delete(b,axis,axis=1)
    if _cross2(q[1]-q[0],q[2]-q[0]) < 0:
        q = q[::-1]
    for u,v in zip(q,np.roll(q,-1,axis=0)):
        previous = p[-1] if p else None
        clipped = []
        for current in p:
            d0 = _cross2(v-u,previous-u)
            d1 = _cross2(v-u,current-u)
            inside0,inside1 = d0 >= 0, d1 >= 0
            if inside0 != inside1:
                clipped.append(previous + d0/(d0-d1)*(current-previous))
            if inside1:
                clipped.append(current)
            previous = current
        p = clipped
        if len(p)<3:
            return False
    area = abs(sum(_cross2(p[i],p[(i+1)%len(p)]) for i in range(len(p))))/2
    return area > tol*max(np.ptp(q,axis=0).max(),tol)


def triangles_intersect(a,b,*,tol=1e-9):
    """Detect strict interior overlap; shared edges/vertices alone are allowed."""
    a,b = np.asarray(a),np.asarray(b)
    normals = [np.cross(t[1]-t[0],t[2]-t[0]) for t in (a,b)]
    for normal in normals:
        if np.linalg.norm(normal) < tol*tol:
            raise ValueError('Degenerate triangle in collision screen')
        normal /= np.linalg.norm(normal)
    da = (a-b[0]) @ normals[1]
    db = (b-a[0]) @ normals[0]
    if (np.all(da>tol) or np.all(da < -tol) or np.all(db>tol) or np.all(db < -tol)):
        return False
    if max(np.abs(da).max(),np.abs(db).max()) < tol:
        return _coplanar_overlap(a,b,normals[0],tol)
    for source,target,normal in ((a,b,normals[1]),(b,a,normals[0])):
        u,v = target[1]-target[0],target[2]-target[0]
        gram = np.array([[u@u,u@v],[u@v,v@v]])
        for start,end in zip(source,np.roll(source,-1,axis=0)):
            d0,d1 = (start-target[0])@normal,(end-target[0])@normal
            if abs(d0-d1)<tol:
                continue
            s = d0/(d0-d1)
            if not tol<s<1-tol:
                continue
            p = start+s*(end-start)-target[0]
            bary = np.linalg.solve(gram,[p@u,p@v])
            if min(bary)>tol and bary.sum()<1-tol:
                return True
    return False


def periodic_intersections(model,y,*,radius=1,tol=1e-9,limit=10):
    """Check one cell against the surrounding (2*radius+1)^2 translations.

    Convex polygons are fan-triangulated. Returns a bounded list of strict
    interior intersections, including panel and neighbor-cell identifiers.
    This is a configuration screen, not continuous collision detection.
    """
    points = np.asarray(y).reshape(-1,3)
    indices,owners = [],[]
    for i,panel in enumerate(model.panels):
        # The exploratory generators provide boundary-ordered convex polygons.
        for j in range(1,len(panel)-1):
            indices.append([panel[0],panel[j],panel[j+1]])
            owners.append(i)
    triangles = points[np.asarray(indices)]
    lower,upper = triangles.min(axis=1),triangles.max(axis=1)
    lattice = model.lattice(y)
    owners = np.array(owners)
    collisions=[]
    for offset in itertools.product(range(-radius,radius+1),repeat=2):
        shift = lattice @ offset
        other = triangles+shift
        for i,a in enumerate(triangles):
            possible=np.flatnonzero(np.all(upper[i]+tol >= lower+shift,axis=1)
                                   & np.all(upper+shift+tol >= lower[i],axis=1))
            for j in possible:
                if offset==(0,0) and (j<=i or owners[i]==owners[j]):
                    continue
                if triangles_intersect(a,other[j],tol=tol):
                    collisions.append({'panels':[int(owners[i]),int(owners[j])],
                                       'offset':list(offset)})
                    if len(collisions)>=limit:
                        return collisions
    return collisions
