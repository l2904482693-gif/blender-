"""Measure the manually selected solar wing crop, from lossless paired PNG files."""
from pathlib import Path
import bpy,numpy as np,json
out=Path(__file__).parent/'work'/'strips'
samples=[]
for file in sorted(out.glob('orbit_*.png')):
    im=bpy.data.images.load(str(file),check_existing=False)
    im.colorspace_settings.name='Non-Color'
    w,h=im.size
    data=np.empty(w*h*4,np.float32)
    im.pixels.foreach_get(data)
    bpy.data.images.remove(im)
    left,right=np.split(data.reshape(h,w,4)[1::3,1::3,:3],2,axis=1)
    samples.append(np.stack([left,right])[:,34:80,36:116]@np.array([.2126,.7152,.0722])*255)
assert len(samples)==16
a=np.array(samples)
changes=np.count_nonzero(abs(a[:,0]-a[:,1])>.1,axis=(1,2))
d=np.diff(a,axis=0)
flips=(d[:-1]*d[1:]<0)&(np.minimum(abs(d[:-1]),abs(d[1:]))>3)
stats=dict(changed=changes.tolist(),flips=flips.sum(axis=(0,2,3)).tolist(),
           mean_abs_delta=abs(d).mean(axis=(0,2,3)).tolist())
print(stats)
(out/'wing_motion.json').write_text(json.dumps(stats,indent=2))
