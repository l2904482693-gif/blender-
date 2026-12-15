import bpy,sys,tempfile,numpy as np
from pathlib import Path
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
pp.register()
p=bpy.context.scene.penrose_pixel
p.motion_hold=65
p.shadow_guard=True
p.shadow_keep=100
hist={}
for i in range(12):
    a=np.full((16,36,4),.14+(-1)**i*.01,np.float32)
    a[...,3]=1
    a[:,0,3]=0
    a[6,2*i+1,:3]=1
    ref=a.copy()
    pp.settle_frame(a,ref[...,:3].copy(),p,hist,None)
    p.edge_hold=80
    pp.damp_reversal(a,ref[...,:3],p,hist,None)
    assert np.array_equal(ref,a)
print('DARK ALPHA TRAIL PASS')
bpy.ops.wm.open_mainfile(filepath=str(root/'Habitat_09.blend'))
s=bpy.context.scene
p=s.penrose_pixel
p.width=256
p.scale=1
p.look='MOVE'
bpy.ops.penrose.look(action='APPLY')
p.exempt=None
p.shadow_guard=p.glow=True
p.glow_mat=bpy.data.materials['Habitat lights']
p.glow_cut=85
p.glow_power=55
p.glow_radius=3
cam=s.camera
from mathutils import Matrix
bpy.context.view_layer.update()
start=cam.matrix_world.copy()
axis=cam.matrix_world.col[0].xyz.normalized()
out=root/'work'/'anim180'
out.mkdir(exist_ok=True)
histories=[{},{}]
frames=[[],[]]
with tempfile.TemporaryDirectory() as tmp:
    p.folder=tmp
    for i in range(48):
        s.frame_set(i+1)
        cam.matrix_world=Matrix.Rotation(.003*i,4,'Z')@start
        bpy.context.view_layer.update()
        pair=[]
        for k in range(2):
            p.motion_hold=65
            p.edge_hold=80
            p.directional=65*k
            p.glow_fade=24
            path=pp.render_pixels(s,p,history=histories[k])
            im=bpy.data.images.load(str(path),check_existing=False)
            im.colorspace_settings.name='Non-Color'
            w,h=im.size
            a=np.array(im.pixels[:],np.float32).reshape(h,w,4)
            bpy.data.images.remove(im)
            pair.append(a)
            frames[k].append(a[...,:3]@np.array([.2126,.7152,.0722]))
        assert np.array_equal(pair[0][...,3],pair[1][...,3])
        with (out/f'f{i:03d}.png').open('wb') as f:
            pp.write_png(f,np.rint(np.hstack(pair)*255).astype(np.uint8),3)
    for seq in frames:
        d=np.diff(seq,axis=0)*255
        print('FLIPS',((d[1:]*d[:-1]<0)&(np.minimum(abs(d[1:]),abs(d[:-1]))>3)).sum(),'MAD',np.abs(d).mean())
        edge=np.hypot(np.diff(np.array(seq),axis=1)[:,:,:-1],np.diff(np.array(seq),axis=2)[:,:-1,:])
        print('EDGE',edge.sum(),'PANEL',np.sum((d[1:,:,:100]*d[:-1,:,:100]<0)&(np.minimum(abs(d[1:,:,:100]),abs(d[:-1,:,:100]))>3)))
    assert not np.array_equal(frames[0][0],frames[0][-1])
    s.frame_set(60)
    assert pp.render_pixels(s,p,history=histories[1]).read_bytes()==pp.render_pixels(s,p,history={}).read_bytes()
    print('RESET PASS')
pp.unregister()



