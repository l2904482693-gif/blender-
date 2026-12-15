# SPDX-License-Identifier: GPL-3.0-or-later
"""Display-space organization, before legacy style and temporal operations."""
import numpy as np

LUMA = np.array([.2126, .7152, .0722], np.float32)


def components(mask, diagonal=True):
    """Sparse flood fill. Coordinates never wrap at the image boundary."""
    points = set(zip(*np.nonzero(mask)))
    steps = ((0,1),(0,-1),(1,0),(-1,0))
    if diagonal:
        steps += ((1,1),(1,-1),(-1,1),(-1,-1))
    while points:
        group = [points.pop()]
        for y,x in group:
            for dy,dx in steps:
                q = y+dy,x+dx
                if q in points:
                    points.remove(q)
                    group.append(q)
        yield np.asarray(group).T


def surface(scene, alpha, hits):
    # Unknown hits are locked. Use depth curvature to allow planar inclines.
    ids = np.zeros(alpha.shape,np.int64)
    depth = np.zeros(alpha.shape,np.float32)
    for y,x,z,obj,slot,_ in hits(scene,alpha>.995,None):
        ids[y,x] = (obj<<32)+slot
        depth[y,x] = z
    safe = ids!=0
    for axis in (0,1):
        for k in (-1,1):
            safe &= ids==np.roll(ids,k,axis)
        safe &= abs(np.roll(depth,1,axis)+np.roll(depth,-1,axis)-2*depth)<.004*abs(depth)+1e-5
    safe[[0,-1],:] = False
    safe[:,[0,-1]] = False
    for k in (-1,1):
        safe &= np.roll(ids,(1,k),(0,1))==ids
        safe &= np.roll(ids,(-1,k),(0,1))==ids
    return safe,ids


def sample(px, source, safe, strength):
    # Use the actual center tap on coherent thin strokes or sharp color splits.
    h,w = safe.shape
    for i in range(0,h,48):
        taps = source[3*i:3*(i+48)].reshape(-1,3,w,3,4)
        mid = taps[:,1,:,1,:3]
        close = np.max(abs(taps[...,:3]-mid[:,None,:,None,:]),axis=-1)<.045
        count = close.sum(axis=(1,3))
        stroke = (close[:,0].any(-1)&close[:,2].any(-1)) | (close[:,:,:,0].any(1)&close[:,:,:,2].any(1))
        pick = (count<8)&(count>=3)&stroke & safe[i:i+48] & (taps[...,3].min((1,3))>.995)
        dst = px[i:i+48,:,:3]
        dst[pick] += (mid[pick]-dst[pick])*strength


def rails(rgb, safe, ids, strength, width):
    # Thin valleys bounded by matching flanks. Both axes use identical logic.
    y = rgb@LUMA
    mask = safe & (y>.08)
    mask[:2]=False
    mask[-2:]=False
    for k in (-2,2):
        flank = np.roll(y,k,0)
        mask &= (flank-y>.105)&(np.roll(ids,k,0)==ids)
    mask &= abs(np.roll(y,2,0)-np.roll(y,-2,0))<.065
    tracks=[]
    for rows,cols in components(mask):
        length=int(np.ptp(cols))+1
        if length<14 or len(rows)>length*1.45: continue
        x,ind,n=np.unique(cols,return_inverse=True,return_counts=True)
        if len(x)!=length or n.max()>2: continue
        line=np.bincount(ind,weights=rows)/n
        u=x-x.mean()
        m=u@(line-line.mean())/(u@u)
        err=line-line.mean()-m*u
        if abs(m)>1.01 or max(abs(err))>1.12 or np.std(err)>.49: continue
        if np.ptp(ids[rows,cols]) or np.ptp(y[rows,cols])>.14: continue
        tracks.append((m,x,line,n,ids[rows[0],cols[0]]))
    for m,x,line,n,key in tracks:
        nearby=[a for a,b,c,_,k in tracks if k==key and abs(a-m)*len(x)<.45
                and abs(c.mean()-line.mean())<48 and abs(x.mean()-b.mean())<len(x)*.6]
        slope=np.median(nearby)
        fit=line.mean()+slope*(x-x.mean())
        target=np.rint(fit).astype(int)
        # Never extend endpoints, bridge holes, or change a junction.
        for j in range(2,len(x)-2):
            col=x[j]
            old=int(np.floor(line[j]))
            new=target[j]
            if n[j]>1 and not width: continue
            if old==new and n[j]==1: continue
            if abs(old-new)>1 or not safe[new,col]: continue
            if not mask[new,col] and abs(y[new,col]-y[old+2,col])>.075: continue
            ink=rgb[old,col].copy()
            for row in range(old,old+n[j]):
                if row!=new:
                    fill=rgb[old+(-2 if row<new else 2),col]
                    rgb[row,col]+=strength*(fill-rgb[row,col])
            rgb[new,col]+=strength*(ink-rgb[new,col])


def clusters(rgb,safe,amount):
    # Local votes identify weak outliers, then connected support separates
    # speckles from runs. A real neighbor supplies the representative color.
    original=rgb.copy()
    for start in range(1,len(rgb)-1,128):
        end=min(start+128,len(rgb)-1)
        tile=original[start-1:end+1]
        center=tile[1:-1,1:-1]
        neighbors=np.stack([tile[i:i+len(center),j:j+center.shape[1]]
                            for i in range(3) for j in range(3) if (i,j)!=(1,1)])
        mean=neighbors.mean(axis=0)
        distance=np.max(abs(neighbors-mean),axis=-1)
        spread=np.median(distance,axis=0)
        tol=np.clip(.012+spread*1.6,.018,.042)
        votes=(distance<tol).sum(axis=0)
        diff=center-mean
        dev=np.max(abs(diff),axis=2)
        flat=safe[start:end,1:-1] & (votes>=6) & (spread<.024)
        flat &= (dev<.092) & (np.ptp(diff,axis=2)<.032)
        isolated=flat & (dev>tol)
        for r,c in components(isolated):
            if len(r)>2: flat[r,c]=False
        # Protect directional detail even if it occupies just one pixel in width.
        for j in range(4):
            aligned=np.maximum(abs(neighbors[j]-center),abs(neighbors[7-j]-center))
            flat &= ~((aligned.max(axis=2)<.015)&(dev>.015))
        r,c=np.nonzero(flat)
        best=distance[:,r,c].argmin(axis=0)
        rgb[r+start,c+1]+=amount*(neighbors[best,r,c]-center[r,c])


def organize(px,src,factor,p,scene,hits):
    strength=p.pcs/100
    from .accel import build
    hits=build(scene,hits)
    safe,ids=surface(scene,px[...,3],hits)
    target=None
    if p.pcs_strips:
        from .strips import plan
        target=plan(px,ids,p)
    # Legacy neighborhood operators can propagate a correction back to a
    # locked pixel. Reserve their read radius before modifying the source.
    for _ in range(int(p.clean)+int(p.outline)+int(bool(p.directional))):
        safe=np.logical_and.reduce([np.roll(safe,(dy,dx),(0,1))
                                    for dy in (-1,0,1) for dx in (-1,0,1)])
    rgb=px[...,:3]
    light=rgb@LUMA
    safe &= np.ptp(rgb,axis=2)<.4
    safe &= (light>.09)&(light<.94)
    if p.shadow_guard: safe &= light>p.shadow_limit/100-.12
    if p.keep_lights: safe &= rgb.max(axis=2)<p.lamp_cut/100
    if factor==3 and p.pcs_sample: sample(px,src,safe,strength)
    if p.pcs_color:
        clusters(rgb,safe,strength*p.pcs_color/100)
    if p.pcs_line:
        for view,guard,keys in ((rgb,safe,ids),(rgb.swapaxes(0,1),safe.T,ids.T)):
            rails(view,guard,keys,strength*p.pcs_line/100,p.pcs_width)
    return target
