import bpy,sys,numpy as np,math,tempfile
from math import sin,cos,pi
from pathlib import Path
from mathutils import Vector
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
pp.register()
s=bpy.context.scene
D=bpy.data
for o in list(s.objects): D.objects.remove(o,do_unlink=True)
def material(name,color):
    m=D.materials.new(name)
    m.diffuse_color=(*color,1)
    m.use_nodes=True
    n=m.node_tree.nodes.get('Principled BSDF')
    n.inputs['Base Color'].default_value=(*color,1)
    n.inputs['Metallic'].default_value=.32
    return m
gold=material('Amber',(.86,.34,.058))
steel=material('Ice',(.25,.65,.76))
navy=material('Indigo',(.018,.042,.085))
dark=material('Oxide',(.054,.12,.16))
white=material('Porcelain',(.9,.83,.57))
def finish(o,m,parent=None,bevel=.02):
    o.data.materials.append(m)
    o.parent=parent
    if bevel:
        mod=o.modifiers.new('Chamfer','BEVEL')
        mod.width=bevel
        mod.segments=1
    return o
def disc(parent,m,x,y,z,r,d):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=r,depth=d,location=(x,y,z))
    return finish(bpy.context.object,m,parent,min(.025,d*.2))
def wheel(name,n,x,m,arms):
    r=n*.09
    ob=D.objects.new(name,None)
    s.collection.objects.link(ob)
    ob.location.x=x
    vertices=[]
    faces=[]
    for i in range(n):
        for t,dr in [(-.5,-.21),(-.32,-.21),(-.24,.01),(-.135,.18),(.135,.18),(.24,.01),(.32,-.21)]:
            ang=2*pi*(i+t)/n
            for rr,z in [(r-.53,-.12),(r+dr,-.12),(r+dr,.12),(r-.53,.12)]:
                vertices.append((rr*cos(ang),rr*sin(ang),z))
    for a in range(0,len(vertices),4):
        b=(a+4)%len(vertices)
        for k in range(4):
            j=(k+1)%4
            faces.append((a+k,b+k,b+j,a+j))
    mesh=D.meshes.new(name)
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    rim=D.objects.new(name+' rim',mesh)
    s.collection.objects.link(rim)
    finish(rim,m,ob,.022)
    for i in range(arms):
        a=i*2*pi/arms
        l=r-.46
        bpy.ops.mesh.primitive_cube_add(size=1,location=(l*.5*cos(a),l*.5*sin(a),0))
        o=bpy.context.object
        o.dimensions=(l,.16,.16)
        bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
        o.rotation_euler.z=a
        finish(o,m,ob)
        disc(ob,white if i==0 else navy,(r-.366)*cos(a),(r-.366)*sin(a),.138,.084 if i==0 else .052,.042)
    for rad,z,ma in [(.54,.01,m),(.4,.10,dark),(.30,.16,m),(.19,.22,navy),(.075,.27,white)]:
        disc(ob,ma,0,0,z,rad,.14)
    return ob
a=wheel('Driver 24',24,-1.45,gold,8)
b=wheel('Follower 16',16,2.15,steel,6)
bpy.ops.mesh.primitive_plane_add(size=30,location=(0,0,-.42))
finish(bpy.context.object,navy,None,0)
for x,y in [(-3.9,-2.2),(-3.9,2.2),(3.9,-2.2),(3.9,2.2)]:
    disc(None,dark,x,y,-.38,.11,.06)
    disc(None,steel,x,y,-.35,.044,.04)
for xyz,power,tint in [((-4,5,8),6,(1,.91,.76)),((4,-3,3),2,(.45,.69,1))]:
    bpy.ops.object.light_add(type='SUN',location=xyz)
    o=bpy.context.object
    o.rotation_euler=(-Vector(xyz)).to_track_quat('-Z','Y').to_euler()
    o.data.energy=power
    o.data.color=tint
bpy.ops.object.camera_add(location=(0,0,12))
s.camera=bpy.context.object
s.camera.data.type='ORTHO'
s.camera.data.ortho_scale=8.8
s.render.resolution_x=1600
s.render.resolution_y=900
s.render.fps=24
s.frame_start=1
s.frame_end=72
p=s.penrose_pixel
p.look='MOVE'
bpy.ops.penrose.look(action='APPLY')
p.width=224
p.scale=3
p.motion_hold=65
p.edge_hold=80
p.shadow_guard=True
p.mechanical=True
p.folder='//'
theta=0
for i in range(72):
    speed=.012 if i<18 else (.012+.004*(i-18) if i<36 else (.08 if i<48 else (-.054 if i<66 else 0)))
    theta+=speed
    for o,v in [(a,theta),(b,pi/16-theta*1.5)]:
        o.rotation_euler.z=v
        o.keyframe_insert(data_path='rotation_euler',frame=i+1)
def box(name,dim,mat):
    bpy.ops.mesh.primitive_cube_add(size=1)
    ob=bpy.context.object
    ob.name=name
    ob.dimensions=dim
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    return finish(ob,mat,None,.035)
jade=material('Jade',(.05,.39,.32))
rod=box('Connecting rod',(4.1,.26,.13),jade)
guide=box('Guide',(3.45,.22,.12),dark)
guide.location=(2.28,0,.38)
slider=box('Slider',(.54,.60,.16),gold)
pin=disc(None,white,0,0,.7,.19,.16)
end=disc(None,white,0,0,.7,.15,.16)
for i in range(1,73):
    s.frame_set(i)
    t=a.rotation_euler.z-1.15
    x=-1.45+1.18*cos(t)
    y=1.18*sin(t)
    dx=math.sqrt(4.1**2-y**2)
    rod.location=(x+dx/2,y/2,.59)
    rod.rotation_euler.z=math.atan2(-y,dx)
    slider.location=(x+dx,0,.49)
    pin.location=(x,y,.72)
    end.location=(x+dx,0,.72)
    for part in [rod,pin,end,slider]:
        part.keyframe_insert(data_path='location',frame=i)
    rod.keyframe_insert(data_path='rotation_euler',frame=i)
s.frame_set(1)
p.directional=65
p.width=160
p.rigid_track=True
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':
        v=area.spaces.active
        v.region_3d.view_perspective='CAMERA'
        v.shading.color_type='MATERIAL'
        v.overlay.show_overlays=False
bpy.ops.wm.save_as_mainfile(filepath=str(root/'Linkage180.blend'))
out=root/'work'/'link180'
out.mkdir(exist_ok=True)
orig=pp.process_frame
hist=[{},{}]
counts=np.zeros(6,np.int64)
def bench(data,rh,rw,factor,cfg,scene,history):
    old=hist[1].get('rigid_map')
    p.rigid_track=False
    fresh=orig(data,rh,rw,factor,cfg,scene,{})
    left=orig(data,rh,rw,factor,cfg,scene,hist[0])
    p.rigid_track=True
    right=orig(data,rh,rw,factor,cfg,scene,hist[1])
    assert np.array_equal(left[...,3],right[...,3])
    if old:
        keys,faces,_=hist[1]['rigid_map']
        valid=hist[1]['edge_valid']
        reject=~valid
        changed=keys!=old[0]
        counts[0]+=valid.sum()
        counts[1]+=(valid&changed).sum()
        counts[2]+=(reject&changed).sum()
        counts[3]+=np.any(left!=fresh,axis=2)[reject&changed].sum()
        counts[4]+=np.any(right!=fresh,axis=2)[reject&changed].sum()
        counts[5]+=np.any(left!=right,axis=2).sum()
    with (out/f'f{scene.frame_current:03d}.png').open('wb') as f:
        pp.write_png(f,np.hstack([left,right]),4)
    return right
pp.process_frame=bench
for i in range(1,73):
    s.frame_set(i)
    pp.render_pixels(s,p,history=hist[1],reference=True)
print('COUNTS',counts)
assert counts[1]>1000 and counts[2]>1000 and counts[4]==0 and counts[3]>0
pp.process_frame=orig
s.frame_set(10)
assert np.array_equal(pp.render_pixels(s,p,history=hist[1],reference=True),pp.render_pixels(s,p,history={},reference=True))
print('TRACK PASS')
pp.unregister()

