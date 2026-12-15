"""Run in factory Blender. Baseline uses pristine module and saves raw samples."""
import bpy, sys, time, json, struct
import numpy as np
from pathlib import Path
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
pp.register()
out=root/'work'/'p0'
out.mkdir(exist_ok=True)
base='--baseline' in sys.argv
W,H=192,144
slopes=[.16,-.31,.48]
def panel():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    r=s.render
    r.engine='CYCLES'
    s.cycles.samples=4
    s.cycles.use_denoising=False
    r.resolution_x=W
    r.resolution_y=H
    s.view_settings.view_transform='Standard'
    s.render.filter_size=.5
    bpy.ops.object.camera_add(location=(0,0,10))
    s.camera=bpy.context.object
    s.camera.data.type='ORTHO'
    s.camera.data.ortho_scale=W/20
    bpy.ops.mesh.primitive_plane_add(size=2)
    o=bpy.context.object
    o.scale=(W/40,H/40,1)
    tex=np.ones((H*3,W*3,4),np.float32)
    rng=np.random.default_rng(12)
    noise=rng.normal(0,.009,(H,W))
    noise+=rng.choice([0,.056,-.056],(H,W),p=[.91,.045,.045])
    tex[:,:,:3]=np.array([.26,.36,.46])+noise.repeat(3,0).repeat(3,1)[...,None]
    # Three groups of parallel recessed seams with subpixel texture distortion.
    for i,m in enumerate(slopes):
        x=np.arange(14,102)
        for j in (-6,6):
            pos=24+48*i+j+m*(x-58)+rng.normal(0,.24,len(x))
            for col,row in zip(x,pos):
                y=round(row*3+1)
                tex[y-1:y+2,3*col:3*col+3,:3]=[.053,.078,.106]
    for x in (115,135,155,175):
        tex[60:63,3*x:3*x+3,:3]=[1,.31,.02]
    image=bpy.data.images.new('Baked panel',W*3,H*3,float_buffer=True)
    image.pixels.foreach_set(tex.ravel())
    image.pack()
    def emission(obj,color=None):
        mat=bpy.data.materials.new('Surface')
        mat.use_nodes=True
        tree=mat.node_tree
        e=tree.nodes.new('ShaderNodeEmission')
        if color:
            e.inputs[0].default_value=(*color,1)
        else:
            t=tree.nodes.new('ShaderNodeTexImage')
            t.image=image
            t.interpolation='Closest'
            tree.links.new(t.outputs[0],e.inputs[0])
        tree.links.new(e.outputs[0],tree.nodes.get('Material Output').inputs[0])
        obj.data.materials.append(mat)
        mat.pass_index=obj.pass_index=len(bpy.data.materials)
    emission(o)
    bpy.ops.mesh.primitive_cube_add(size=1,location=(2.5,.3,.25))
    cover=bpy.context.object
    cover.scale=(2.2,2,.2)
    cover.rotation_euler.z=.29
    emission(cover,(.23,.32,.4))
    bpy.context.view_layer.update()
    if base:
        bpy.ops.wm.save_as_mainfile(filepath=str(out/'Panel.blend'))
        v=bpy.context.view_layer
        for name in ['z','normal','material_index','object_index','uv','vector','diffuse_color','shadow']:
            setattr(v,'use_pass_'+name,True)
        r.image_settings.media_type='MULTI_LAYER_IMAGE'
        r.image_settings.file_format='OPEN_EXR_MULTILAYER'
        r.filepath=str(out/'passes.exr')
        bpy.ops.render.render(write_still=True)
        with open(r.filepath,'rb') as f:
            def string():
                b=bytearray()
                while (c:=f.read(1)) and c!=b'\0': b.extend(c)
                return b.decode()
            multipart=bool(struct.unpack('<II',f.read(8))[1]&4096)
            channels=[]
            while True:
                name=string()
                if not name: break
                while name:
                    kind=string()
                    size=struct.unpack('<I',f.read(4))[0]
                    end=f.tell()+size
                    if kind=='chlist':
                        while (ch:=string()):
                            channels.append(ch)
                            f.read(16)
                    f.seek(end)
                    name=string()
                if not multipart: break
        print('EXR',channels)
        (out/'channels.json').write_text(json.dumps(channels,indent=2))
        assert any('.Normal.' in c for c in channels)
        bpy.ops.wm.open_mainfile(filepath=str(out/'Panel.blend'))
    return bpy.context.scene

def save(name,a):
    with (out/(name+'.png')).open('wb') as f: pp.write_png(f,a,3)
orig=pp.process_frame
def bench(name,s,width):
    p=s.penrose_pixel
    p.width=width
    p.crisp=True
    p.coverage=35
    p.directional=0
    def capture(data,h,w,f,cfg,scene,hist):
        file=out/(name+'.npz')
        if base:
            a=orig(data,h,w,f,cfg,scene,None)
            np.savez_compressed(file,data=data,a=a)
            save(name+'_180',a)
            return a
        frozen=np.load(file)
        raw=frozen['data']
        a=frozen['a']
        print('INPUT',name,float(np.mean(abs(data-raw))))
        assert np.array_equal(orig(raw,h,w,f,cfg,scene,None),a)
        p.pcs=80
        t=time.perf_counter()
        b=orig(raw,h,w,f,cfg,scene,None)
        dt=time.perf_counter()-t
        save(name+'_AB',np.hstack((a,b)))
        save(name+'_pcs',b)
        from p0_metrics import report
        result=report(a,b,name,scene,pp,slopes)
        result['seconds']=dt
        print('RESULT',name,result)
        (out/(name+'.json')).write_text(json.dumps(result,indent=2))
        assert np.array_equal(a[...,3],b[...,3])
        return b
    pp.process_frame=capture
    pp.render_pixels(s,p,reference=True)
    pp.process_frame=orig

if base: s=panel()
else:
    bpy.ops.wm.open_mainfile(filepath=str(out/'Panel.blend'))
    s=bpy.context.scene
bench('panel',s,W)
for name,file,width in [('station','Habitat_09',256),('gear','Linkage180',160)]:
    bpy.ops.wm.open_mainfile(filepath=str(root/(file+'.blend')))
    bench(name,bpy.context.scene,width)
print('P0 PASS')
