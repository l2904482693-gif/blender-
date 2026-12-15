import bpy,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import penrose_pixel as pp
pp.register()
p=bpy.context.scene.penrose_pixel
a=np.full((198,29,4),.45,np.float32)
a[...,3]=1
a[:,8,:3]=.95
a[2:9,12:19,:3]=.2
a[5,15,:3]=.23
a[10,15,3]=.5
a[10,15,:3]=.49
a[30,15,:3]=(.6,.38,.35)
a[96:98,22,:3]=.52
b=a.copy()
pp.directional_light(b,p)
assert np.array_equal(a,b)
p.directional=65
p.shadow_guard=True
p.shadow_limit=40
pp.directional_light(b,p)
assert np.array_equal(a[...,3],b[...,3])
assert np.array_equal(a[:,8],b[:,8])
for i in (5,10,30):
    assert np.array_equal(a[i,15],b[i,15])
assert .45<b[96,22,0]<.52 and np.array_equal(b[96,22],b[97,22])
print('DIRECTION PASS')
pp.unregister()
