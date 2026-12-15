import bpy,sys,json,time
import numpy as np
from pathlib import Path
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
from penrose_pixel.coherence import surface,LUMA
from penrose_pixel.strips import plan
pp.register()
out=root/'work'/'strips'
out.mkdir(exist_ok=True)
def save(name,arr,scale):
    with (out/(name+'.png')).open('wb') as f:
        pp.write_png(f,arr,scale)
summary={}
for name,file in [('station','Habitat_09'),('gear','Linkage180'),('panel','work/p0/Panel')]:
    bpy.ops.wm.open_mainfile(filepath=str(root/(file+'.blend')))
    s=bpy.context.scene
    p=s.penrose_pixel
    p.crisp=True
    p.coverage=35
    p.directional=0
    p.pcs=80
    raw=np.load(root/'work'/'p0'/(name+'.npz'))
    h,w=raw['a'].shape[:2]
    p.width=w
    src=raw['data'].reshape(h*3,w*3,4)
    im=pp.sample_grid(src,3,p)
    _,ids=surface(s,im[...,3],pp.camera_hits)
    frames=[]
    for value in (0,80):
        p.pcs_strips=value
        frames.append(pp.process_frame(src,h*3,w*3,3,p,s,None))
    a,b=frames
    changed=np.any(a!=b,axis=2)
    print(name,'affected',changed.sum())
    assert np.array_equal(a[...,3],b[...,3])
    assert not np.any(changed&(ids==0))
    save(name,np.hstack(frames),3)
    summary[name]={'changed':int(changed.sum())}
    if name=='station':
        save('wing',np.hstack([f[34:80,36:116] for f in frames]),8)
        for k,(x0,y0) in enumerate(((56,80),(65,72))):
            key=ids[h-1-y0,x0]
            yy,xx=np.indices(ids.shape)
            track=(ids==key)&(xx>=x0+2)&(xx<x0+33)&(abs(h-1-yy-y0-.577*(xx-x0))<2)
            assert track.sum()>20 and key
            stats=[]
            for f in frames:
                light=f[...,:3]@LUMA
                means=np.array([light[track[:,x],x].mean() for x in np.unique(xx[track])])
                stats.append([float(np.std(means)),float(np.abs(np.diff(means)).mean()),float(means.mean())])
            print('TRACK',k,track.sum(),changed[track].sum(),stats)
            assert stats[1][1]<stats[0][1]*.82
            assert abs(stats[1][2]-stats[0][2])<6
            summary[name][str(k)]=stats
    else:
        assert not changed.any()
(out/'metrics.json').write_text(json.dumps(summary,indent=2))
print('STRIP PASS')
