import bpy,sys,time,json
import numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
from p0_metrics import report
pp.register()
out=root/'work'/'p0'
bpy.ops.wm.open_mainfile(filepath=str(root/'Habitat_09.blend'))
s=bpy.context.scene
cam=s.camera
assert cam.data.type=='ORTHO'
meshes=[o for o in s.objects if o.type=='MESH' and not o.hide_render]
span=cam.data.ortho_scale
basis=cam.matrix_world.to_3x3().normalized()
for x in range(-2,3):
    for y in range(-1,2):
        if x==y==0: continue
        shift=Matrix.Translation(basis@Vector((.68*span*x,.45*span*y,0)))
        for ob in meshes:
            clone=ob.copy()
            clone.parent=None
            clone.animation_data_clear()
            s.collection.objects.link(clone)
            clone.matrix_world=shift@ob.matrix_world
cam.data.ortho_scale=span*3.6
p=s.penrose_pixel
p.width=512
p.crisp=True
p.coverage=35
bpy.context.view_layer.update()
orig=pp.process_frame
def run(data,h,w,f,p,s,hist):
    images=[]
    times=[]
    for strength in (0,80):
        p.pcs=strength
        t=time.perf_counter()
        images.append(orig(data,h,w,f,p,s,None))
        times.append(time.perf_counter()-t)
    a,b=images
    with (out/'array_AB.png').open('wb') as fp:
        pp.write_png(fp,np.hstack(images),2)
    result=report(a,b,'array',s,pp,None)
    result.update(meshes=len(meshes)*15,seconds=times)
    print('ARRAY',result)
    (out/'array.json').write_text(json.dumps(result,indent=2))
    assert np.array_equal(a[...,3],b[...,3])
    assert result['guard_changes']==0
    return b
pp.process_frame=run
pp.render_pixels(s,p,reference=True)
print('ARRAY PASS')
