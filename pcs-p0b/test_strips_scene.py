"""Independent orthographic/perspective fixture with dark and bright strips."""
import bpy,sys,math
from pathlib import Path
import numpy as np
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
from penrose_pixel.coherence import LUMA,surface
pp.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='CYCLES'
s.cycles.samples=4
s.cycles.use_denoising=False
s.view_settings.view_transform='Standard'
s.render.resolution_x=192
s.render.resolution_y=144
s.render.film_transparent=True
bpy.ops.object.camera_add(location=(0,0,12))
cam=s.camera=bpy.context.object
cam.data.ortho_scale=9.6
cam.data.lens=45
def plate(x,y,z,h,w,angle,value):
    bpy.ops.mesh.primitive_plane_add(size=1,location=(x,y,z))
    ob=bpy.context.object
    ob.scale=(w,h,1)
    ob.rotation_euler.z=math.radians(angle)
    mat=bpy.data.materials.new('Plate')
    mat.use_nodes=True
    tree=mat.node_tree
    e=tree.nodes.new('ShaderNodeEmission')
    e.inputs[0].default_value=(value*.87,value,value*1.03,1)
    tree.links.new(e.outputs[0],tree.nodes.get('Material Output').inputs[0])
    ob.data.materials.append(mat)
plate(0,0,0,6.8,9.1,0,.24)
for value,y in [(.64,1.6),(.053,-1.6)]:
    for offset in (-.38,.38):
        plate(0,y+offset,.04,.066,7.7,12,value)
plate(0,0,.08,.060,6.4,72,.056)
plate(-1.6,0,.12,5.8,.42,0,.32)
p=s.penrose_pixel
p.width=192
p.pcs=80
p.crisp=True
p.coverage=35
p.outline=True
p.bands=False
p.clean=False
for mode in ('ORTHO','PERSP'):
    cam.data.type=mode
    if mode=='PERSP':
        cam.rotation_euler.x=.15
        cam.location.y=-1.8
    bpy.context.view_layer.update()
    def capture(data,h,w,f,p,s,history):
        pair=[]
        for amount in (0,80):
            p.pcs_strips=amount
            pair.append(orig(data,h,w,f,p,s,None))
        a,b=pair
        assert np.array_equal(a[...,3],b[...,3])
        _,ids=surface(s,a[...,3]/255,pp.camera_hits)
        diff=np.any(a!=b,axis=2)
        assert not diff[ids==0].any()
        # No changes on the flat ground or the foreground occluder.
        for key in (ids[70,10],ids[72,64]):
            assert not diff[ids==key].any()
        print(mode,'bright/dark changed',diff[72:].sum(),diff[:72].sum())
        assert diff[72:].sum()>40 and diff[:72].sum()>40
        with (root/'work'/'strips'/(mode+'.png')).open('wb') as fp:
            pp.write_png(fp,np.hstack(pair),3)
        return b
    orig=pp.process_frame
    pp.process_frame=capture
    pp.render_pixels(s,p,reference=True)
    pp.process_frame=orig
print('SCENE PASS')
