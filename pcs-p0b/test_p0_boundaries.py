"""Extra P0 acceptance checks using a rotated opaque panel and split material."""
import sys,bpy,numpy as np, math
from pathlib import Path
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
from penrose_pixel.coherence import rails,surface
pp.register()
out=root/'work'/'p0'
bpy.ops.wm.open_mainfile(filepath=str(out/'Panel.blend'))
s=bpy.context.scene
p=s.penrose_pixel
p.crisp=True
p.coverage=35
p.width=192
plane=next(o for o in s.objects if o.type=='MESH' and len(o.data.polygons)==1)
bpy.ops.object.select_all(action='DESELECT')
bpy.context.view_layer.objects.active=plane
plane.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.subdivide(number_cuts=1)
bpy.ops.object.mode_set(mode='OBJECT')
second=plane.data.materials[0].copy()
plane.data.materials.append(second)
for poly in plane.data.polygons:
    poly.material_index=int(poly.center.x>0)
s.render.film_transparent=True
s.render.image_settings.media_type='MULTI_LAYER_IMAGE'
s.render.image_settings.file_format='OPEN_EXR_MULTILAYER'
for degrees in (0,35,90):
    s.camera.rotation_euler.z=math.radians(degrees)
    bpy.context.view_layer.update()
    p.pcs=80
    a,b=np.split(pp.render_pixels(s,p,reference=True,compare=True),2,axis=1)
    assert s.render.image_settings.file_format=='OPEN_EXR_MULTILAYER'
    assert np.array_equal(a[...,3],b[...,3])
    guard,ids=surface(s,a[...,3]/255,pp.camera_hits)
    assert len(np.unique(ids[ids!=0]))>=3
    assert np.array_equal(a[~guard],b[~guard])
    assert np.any(a!=b)
    with (out/f'angle{degrees}_AB.png').open('wb') as f:
        pp.write_png(f,np.hstack([a,b]),3)
    print('GUARD',degrees,int((~guard).sum()),'changed',int(np.any(a!=b,axis=2).sum()))
# Two separate parallel ridges with actual double-width blemishes.
a=np.full((48,96,3),.63,np.float32)
x=np.arange(6,90)
for offset in [5,23]:
    y=np.rint(offset+x*.15).astype(int)
    a[y,x]=.25
    a[y[8::11]+1,x[8::11]]=.25
safe=np.ones(a.shape[:2],bool)
ids=safe.astype(np.int64)
for swap in [False,True]:
    b=a.copy() if not swap else a.transpose(1,0,2).copy()
    view=b if not swap else b.transpose(1,0,2)
    rails(view,safe,ids,1,True)
    assert ((view[:,x,0]<.4).sum(axis=0)==2).all()
    assert np.all(view[:,0]==.63)
print('WIDTH PASS')
pp.unregister()
