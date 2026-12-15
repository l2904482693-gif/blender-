import numpy as np
from penrose_pixel.coherence import surface,components,LUMA

def stats(image,slopes):
    rgb=image[...,:3].astype(float)
    y=rgb@LUMA
    ok=image[...,3]==255
    ok[[0,-1]]=False
    ok[:,[0,-1]]=False
    delta=np.stack([abs(y-np.roll(y,(i,j),(0,1))) for i in (-1,0,1) for j in (-1,0,1) if i or j])
    singles=(delta.min(axis=0)>6)&ok
    # Fraction of foreground pixels belonging to tiny 4-connected brightness bins.
    bins=np.floor(y/16)
    sizes=[len(r) for v in np.unique(bins[ok]) for r,c in components((bins==v)&ok,False)]
    shadows=[len(r) for r,c in components((y<85)&ok)]
    result=dict(isolated=int(singles.sum()),fragment_pct=100*sum(n for n in sizes if n<=3)/max(1,sum(sizes)),
                dark_largest_share=max(shadows,default=0)/max(1,sum(shadows)))
    if slopes:
        errs=[]
        reverse=0
        gaps=0
        for i,m in enumerate(slopes):
            for j in (-6,6):
                offsets=[]
                for x in range(16,99):
                    ref=24+i*48+j+m*(x-58)
                    if ref<3 or ref>140: continue
                    center=round(ref)
                    col=y[center-2:center+3,x]
                    if col.min()>120: gaps+=1
                    pos=center-2+int(col.argmin())
                    offsets.append(pos)
                    errs.append(abs(pos-ref))
                reverse+=int((np.diff(offsets)*m<0).sum())
        result.update(line_mae=float(np.mean(errs)),reversals=reverse,gaps=gaps)
    return result

def report(a,b,name,s,pp,slopes):
    line=slopes if name=='panel' else None
    safe,ids=surface(s,a[...,3]/255,pp.camera_hits)
    delta=np.max(abs(a.astype(float)-b),axis=-1)
    changed=int(((delta>0)&~safe).sum())
    if line:
        assert changed==0
        assert np.array_equal(a[20,115:176:20],b[20,115:176:20])
    return dict(before=stats(a,line),after=stats(b,line),guard_changes=changed,
                mean_abs_rgb=float(abs(a[...,:3].astype(float)-b[...,:3]).mean()),
                changed=int((delta>0).sum()))
