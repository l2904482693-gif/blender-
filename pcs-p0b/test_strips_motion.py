import bpy,sys,json,time
import numpy as np
from pathlib import Path
from mathutils import Matrix
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
pp.register()
orig=pp.process_frame
out=root/'work'/'strips'
summary={}
for name,first,n in [('slow',1,16),('fast',37,12),('orbit',1,16)]:
    orbit=name=='orbit'
    bpy.ops.wm.open_mainfile(filepath=str(root/('Habitat_09.blend' if orbit else 'Linkage180.blend')))
    s=bpy.context.scene
    p=s.penrose_pixel
    p.pcs_strips=0
    if orbit:
        p.look='MOVE'
        bpy.ops.penrose.look(action='APPLY')
        p.motion_hold=65
        p.edge_hold=80
        p.shadow_guard=True
        p.width=256
    cam=s.camera
    start=cam.matrix_world.copy()
    hist=[{},{}]
    frames=[]
    times=[]
    def compare(data,h,w,f,cfg,scene,_):
        pair=[]
        for i in range(2):
            p.pcs=80
            p.pcs_strips=80*i
            t=time.perf_counter()
            pair.append(orig(data,h,w,f,p,s,hist[i]))
            times.append(time.perf_counter()-t)
        a,b=pair
        assert np.array_equal(a[...,3],b[...,3])
        frames.append(np.stack(pair)[...,:3]@np.array([.2126,.7152,.0722]))
        with (out/f'{name}_{s.frame_current:03d}.png').open('wb') as stream:
            pp.write_png(stream,np.hstack(pair),3)
        return b
    pp.process_frame=compare
    for i in range(n):
        s.frame_set(i+first)
        if orbit:
            cam.matrix_world=Matrix.Rotation(.003*i,4,'Z')@start
        bpy.context.view_layer.update()
        pp.render_pixels(s,p,reference=True)
    pp.process_frame=orig
    s.frame_set(first)
    assert np.array_equal(pp.render_pixels(s,p,history=hist[1],reference=True),
                          pp.render_pixels(s,p,history={},reference=True))
    d=np.diff(frames,axis=0)
    flips=(d[:-1]*d[1:]<0)&(np.minimum(abs(d[:-1]),abs(d[1:]))>3)
    summary[name]=dict(frames=n,flip_pct=(100*flips.mean(axis=(0,2,3))).tolist(),
                       ms=(np.mean(np.reshape(times,(-1,2)),axis=0)*1000).tolist())
    print('MOTION',name,summary[name])
(out/'motion.json').write_text(json.dumps(summary,indent=2))
print('MOTION PASS')
