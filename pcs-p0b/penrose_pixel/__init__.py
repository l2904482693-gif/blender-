# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
import numpy as np
import tempfile
import struct
import zlib
from pathlib import Path
from bpy.props import FloatProperty, EnumProperty, BoolProperty, IntProperty, PointerProperty, StringProperty

def chunk(stream, tag, data):
    stream.write(struct.pack('>I',len(data)) + tag + data +
                 struct.pack('>I',zlib.crc32(tag+data)))


def write_png(stream, rgba, scale):
    h,w = rgba.shape[:2]
    stream.write(b'\x89PNG\r\n\x1a\n')
    chunk(stream,b'IHDR',struct.pack('>IIBBBBB',w*scale,h*scale,8,6,0,0,0))
    chunk(stream,b'sRGB',b'\x00')
    encoder = zlib.compressobj(5)
    for row in rgba[::-1]:
        line = b'\0' + np.repeat(row,scale,axis=0).tobytes()
        buf = encoder.compress(line*scale)
        if buf:
            chunk(stream,b'IDAT',buf)
    chunk(stream,b'IDAT',encoder.flush())
    chunk(stream,b'IEND',b'')


def directional_light(px, p):
    """Reduce small luminance reversals along continuous surface directions."""
    if not p.directional or min(px.shape[:2]) < 3:
        return
    # Keep one unmodified halo row between strips. No temporal samples here.
    lum=np.array([.2126,.7152,.0722],np.float32)
    halo=px[:1].copy()
    for start in range(1,len(px)-1,96):
        end=min(start+96,len(px)-1)
        tile=np.concatenate((halo,px[start:end+1]))
        halo=tile[-2:-1].copy()
        rgb=tile[...,:3]
        y=rgb@lum
        c=y[1:-1,1:-1]
        hue=rgb/np.maximum(rgb.max(axis=2,keepdims=True),.01)
        opaque=tile[...,3]>.995
        total=np.zeros_like(c)
        support=np.zeros_like(c)
        for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
            a=(slice(1+dy,len(y)-1+dy),slice(1+dx,y.shape[1]-1+dx))
            b=(slice(1-dy,len(y)-1-dy),slice(1-dx,y.shape[1]-1-dx))
            # Both neighbors must agree in brightness and share the center hue.
            weight=np.clip(1-abs(y[a]-y[b])/.09,0,1)
            for n in (a,b):
                diff=np.max(abs(hue[n]-hue[1:-1,1:-1]),axis=2)
                weight*=opaque[n]*np.clip(1-diff/.18,0,1)
            delta=(y[a]+y[b])*.5-c
            weight*=np.clip((.18-abs(delta))/.09,0,1)
            total+=delta*weight
            support+=weight
        # Fade across thresholds to avoid popping on slowly rotating surfaces.
        gain=np.clip(support,0,1)*np.clip((c-.12)/.18,0,1)
        gain*=opaque[1:-1,1:-1]*(p.directional/100)
        if p.shadow_guard:
            gain*=np.clip((c-p.shadow_limit/100+.12)/.12,0,1)
        adjustment=total/np.maximum(support,1)*gain
        dst=px[start:end,1:-1,:3]
        scale=1+adjustment/np.maximum(c,.01)
        scale=np.minimum(scale,np.maximum(1,1/np.maximum(dst.max(axis=2),.01)))
        dst*=scale[...,None]


def refine(px, cfg, cleaning):
    # Use bounded strips to keep scratch memory independent of image height.
    src = np.pad(px, ((1,1),(1,1),(0,0)), mode='edge')
    h,w = px.shape[:2]
    for y in range(0,h,64):
        dest = px[y:y+64]
        rows = len(dest)
        center = src[y+1:y+1+rows,1:-1]
        if cleaning:
            around = np.stack([src[y+i:y+i+rows,j:j+w] for i in range(3)
                               for j in range(3) if (i,j)!=(1,1)])
            same = np.abs(around[...,3]-center[...,3]) < .03
            delta = np.max(np.abs(around[...,:3]-center[...,:3]),axis=-1)
            isolated = (same.all(axis=0) & ((delta < .055).sum(axis=0)<2))
            if cfg.clusters:
                # Keep connected strokes, saturated signal lights and strong accents.
                isolated &= (center[...,:3].max(axis=-1)<.8)
                isolated &= ((delta < .095).sum(axis=0)==0)
            yy,xx = np.nonzero(isolated)
            if not yy.size:
                continue
            candidates = around[:,yy,xx,:3]
            median = np.median(candidates,axis=0)
            distance = np.max(np.abs(candidates-median),axis=-1)
            keep = (distance < .105).sum(axis=0)>=6
            if cfg.clusters:
                keep &= (distance < .075).sum(axis=0)>=7
                keep &= np.max(np.abs(center[yy,xx,:3]-median),axis=-1)<.32
            indices = np.flatnonzero(keep)
            near = candidates[distance.argmin(axis=0)[keep],indices]
            yy,xx = yy[keep],xx[keep]
            dest[yy,xx,:3] += (near-center[yy,xx,:3])*(cfg.cleanup/100)
        else:
            # Dark side of high-contrast edges and inner rim of transparent cutouts.
            lum = np.array([.2126,.7152,.0722],dtype=np.float32)
            patch = src[y:y+rows+2]
            luma = patch[...,:3] @ lum
            edge = np.zeros((rows,w),np.float32)
            for i,j in ((0,1),(1,0),(1,2),(2,1)):
                alpha = patch[i:i+rows,j:j+w,3]
                delta = luma[i:i+rows,j:j+w]-luma[1:-1,1:-1]
                if cfg.edge_mode != 'RIM':
                    if cfg.edge_mode == 'LONG':
                        # Require support on the same edge in a neighboring row/column.
                        a,b = (1,0) if i==1 else (0,1)
                        def parallel(sign):
                            r,c = sign*a,sign*b
                            return (luma[i+r:i+r+rows,j+c:j+c+w] -
                                    luma[1+r:1+r+rows,1+c:1+c+w])
                        delta = np.minimum(delta,np.maximum(parallel(-1),parallel(1)))
                    np.maximum(edge,delta*alpha,out=edge)
                np.maximum(edge,center[...,3]-alpha,out=edge)
            weight = np.clip((edge-cfg.threshold/255)/.12,0,1)
            dest[...,:3] *= 1-weight[...,None]*(cfg.ink/100)


def apply_style(pixels,settings,skip_clean=False,scene=None):
    if settings.clean and not skip_clean:
        refine(pixels,settings,True)
    if settings.bands:
        # Quantize HSV value with one shared RGB multiplier, leaving alpha intact.
        rgb = pixels[:,:,:3]
        value = rgb.max(axis=2,keepdims=True)
        n = settings.levels - 1
        target = np.rint(value*n)/n
        rgb *= 1 + (settings.mix/100) * (target/np.maximum(value,1e-8)-1)
    directional_light(pixels,settings)
    if settings.outline:
        exempt = settings.exempt if scene is not None else None
        if exempt:
            base=pixels[...,:3].copy()
        refine(pixels,settings,False)
        if exempt:
            protect_material(pixels,base,exempt,scene)


def inspect_values(px, p):
    if p.check_mode == 'COLOR':
        return
    rgb = px[..., :3]
    y = rgb[..., 0]*.2126 + rgb[..., 1]*.7152 + rgb[..., 2]*.0722
    if p.check_mode == 'THREE':
        y = np.where(y < .33, .08, np.where(y < .67, .5, .94))
    elif p.check_mode == 'LIGHT':
        y = (y >= p.light_cut/100).astype(np.float32)
    rgb[:] = y[..., None]


def sample_grid(src, factor, cfg):
    center = src[factor//2::factor,factor//2::factor].astype(np.float32)
    if factor == 1 or not cfg.coverage:
        return center
    # Mix with a 3x3 tent filter. Keep alpha exact and reject transparent RGB.
    blend = cfg.coverage/100
    for y in range(0,len(center),64):
        block = center[y:y+64]
        total = np.zeros_like(block)
        for i,wi in enumerate((1,2,1)):
            for j,wj in enumerate((1,2,1)):
                tap = src[y*3+i:(y+len(block))*3:3,j::3]
                weight = tap[...,3:4].astype(np.float32)*(wi*wj)
                total[...,:3] += tap[...,:3]*weight
                total[...,3:4] += weight
        rgb = block[...,:3]
        mean = np.divide(total[...,:3],total[...,3:4],out=rgb.copy(),where=total[...,3:4]>0)
        rgb += blend*(mean-rgb)
    return center


def edge_coverage(px,src,amount):
    # Only resample cells containing a contrast edge. Preserve the center alpha.
    for start in range(0,len(px),48):
        block=px[start:start+48]
        taps=src[start*3:(start+len(block))*3].reshape(len(block),3,len(block[0]),3,4)
        gray=taps[...,:3]@np.array([.2126,.7152,.0722],np.float32)
        span=np.ptp(gray,axis=(1,3))
        uniform=np.ptp(taps[...,3],axis=(1,3))<.001
        w=np.clip((span-.035)/.12,0,1)*uniform*(block[...,3]>.01)*(amount/200)
        # Retain thin ridges and valleys when both opposite taps differ.
        mid=gray[:,1,:,1]
        ridge=np.zeros_like(mid)
        for i,j in ((0,1),(1,0),(0,0),(0,2)):
            a=mid-gray[:,i,:,j]
            b=mid-gray[:,2-i,:,2-j]
            ridge=np.maximum(ridge,np.where(a*b>0,np.minimum(abs(a),abs(b)),0))
        w*=1-.8*np.clip(ridge/.12,0,1)
        rgb=block[...,:3]
        rgb+=(taps[...,:3].mean(axis=(1,3))-rgb)*w[...,None]


def mechanical_motion(px,src,history):
    # Measure moving boundaries before styling. RGB alone misses fine repeating teeth.
    h,w=px.shape[:2]
    sig=np.empty((h,w,6),np.float32)
    for start in range(0,h,48):
        b=px[start:start+48]
        t=src[start*3:(start+len(b))*3].reshape(len(b),3,w,3,4)
        y=t[...,:3]@np.array([.2126,.7152,.0722],np.float32)
        out=sig[start:start+len(b)]
        out[...,:4]=b
        out[...,4]=(y[:,:,:,2]-y[:,:,:,0]).mean(axis=1)
        out[...,5]=(y[:,2]-y[:,0]).mean(axis=2)
        # Integrate the footprint inside the pixel, without bleeding across alpha.
        a=t[...,3:4]
        total=a.sum(axis=(1,3))
        avg=(t[...,:3]*a).sum(axis=(1,3))/np.maximum(total,1e-7)
        mix=np.clip((np.ptp(y,axis=(1,3))-.025)/.12,0,1)*.82
        mix*=np.ptp(t[...,3],axis=(1,3))<.001
        b[...,:3]+=(avg-b[...,:3])*mix[...,None]
    prev=history.get('mechanical')
    history['mechanical']=sig
    if prev is None:
        return np.ones((h,w),np.float32)
    diff=np.max(abs(sig-prev),axis=2)
    q=np.pad(diff,1)
    motion=np.maximum.reduce((diff,q[:-2,1:-1],q[2:,1:-1],q[1:-1,:-2],q[1:-1,2:]))
    return np.clip((.095-motion)/.075,0,1)


def stabilize(px,history,key,strength):
    # Reject abrupt changes, clamp history to the current local RGB range.
    prev = history.get('pixels')
    if strength and history.get('key')==key and prev is not None and prev.shape==px.shape:
        rgb = px[...,:3]
        diff = np.max(np.abs(prev-px),axis=2)
        weight = np.clip(1-diff/.16,0,1)*(strength/100)
        weight *= history.get('trust',1)
        padded = np.pad(rgb,((1,1),(1,1),(0,0)),mode='edge')
        adj = (rgb,padded[:-2,1:-1],padded[2:,1:-1],padded[1:-1,:-2],padded[1:-1,2:])
        clipped = np.clip(prev[...,:3],np.minimum.reduce(adj),np.maximum.reduce(adj))
        rgb += weight[...,None]*(clipped-rgb)
    history.update(key=key,pixels=px.copy())


def detail_pass(px, cfg, history, key, scene=None):
    # Work on unstyled pixels. Correspondences use a five-pixel cross.
    strength = cfg.detail / 100
    rgb = px[...,:3]
    height,width = px.shape[:2]
    gray = rgb @ np.array([.2126,.7152,.0722],np.float32)
    pad = np.pad(gray,1,mode='edge')
    u,d,l,r = pad[:-2,1:-1],pad[2:,1:-1],pad[1:-1,:-2],pad[1:-1,2:]
    # Thin ridges/valleys have evidence on both sides. A single edge does not.
    ridge = np.maximum(np.maximum(np.minimum(gray-u,gray-d),np.minimum(gray-l,gray-r)),0)
    valley = np.maximum(np.maximum(np.minimum(u-gray,d-gray),np.minimum(l-gray,r-gray)),0)
    mask = np.clip((np.maximum(ridge,valley)-.018)/.105,0,1)*strength
    prev = history.get('raw')
    same = history.get('detail_key')==key and prev is not None and prev.shape==px.shape
    history['raw'] = px.copy()
    history['detail_key'] = key
    support = np.ones_like(mask)
    if same and cfg.temporal:
        # Match only when a neighboring patch improves on the stationary match.
        old = np.pad(prev,((1,1),(1,1),(0,0)),mode='edge')
        old_gray = old[...,:3] @ np.array([.2126,.7152,.0722],np.float32)
        best = np.full_like(gray,np.inf)
        aligned = prev.copy()
        for i,j in ((1,1),(0,1),(2,1),(1,0),(1,2),(0,0),(0,2),(2,0),(2,2)):
            if 'rigid_map' in history and (i,j)!=(1,1):
                continue
            diff = np.abs(old_gray[i:i+height,j:j+width]-gray)
            q = np.pad(diff,1,mode='edge')
            score = diff*.4 + .15*(q[:-2,1:-1]+q[2:,1:-1]+q[1:-1,:-2]+q[1:-1,2:])
            if (i,j)!=(1,1):
                score += .014
            take = score < best
            np.copyto(aligned,old[i:i+height,j:j+width],where=take[...,None])
            np.minimum(best,score,out=best)
        support = np.clip(1-best/.18,0,1)
        support = 1-(1-support)*history.get('trust',1)
        delta = np.max(np.abs(px-aligned),axis=2)
        weight = np.clip(1-delta/.19,0,1)*support*(cfg.temporal/100)
        weight *= history.get('trust',1)
        weight *= (1-.8*mask)*(aligned[...,3]==px[...,3])
        lo = np.minimum.reduce((gray,u,d,l,r))
        hi = np.maximum.reduce((gray,u,d,l,r))
        yold = aligned[...,:3] @ np.array([.2126,.7152,.0722],np.float32)
        weight *= (yold>=lo-1e-5)&(yold<=hi+1e-5)
        rgb += (aligned[...,:3]-rgb)*weight[...,None]
    protect = mask*(.55+.45*support)
    # Compensate for lost subpixel contrast without changing the hue or alpha.
    if cfg.crisp and cfg.coverage:
        boost = np.clip((ridge-valley)*.12,-.05,.05)*protect*(cfg.coverage/100)
        rgb *= (1+boost/np.maximum(gray,.06))[...,None]
        np.clip(rgb,0,1,out=rgb)
    if cfg.clean:
        original = rgb.copy()
        refine(px,cfg,True)
        rgb += (original-rgb)*protect[...,None]
    apply_style(px,cfg,skip_clean=True,scene=scene)



def damp_reversal(px,raw,p,history,lights):
    # Avoid damping monotonic movement. Only limit small direction reversals.
    prev=history.get('edge_prev')
    older=history.get('edge_older')
    if older is not None:
        rgb=px[...,:3]
        lum=np.array([.2126,.7152,.0722],np.float32)
        delta=rgb-prev[...,:3]
        flip=(delta@lum)*((prev[...,:3]-older[...,:3])@lum)<0
        stable=(px[...,3]==prev[...,3])&(px[...,3]==older[...,3])&(px[...,3]>0)
        w=np.clip(1-np.max(abs(delta),axis=2)/.16,0,1)*flip*stable*(p.edge_hold/100)
        # Extra damping is restricted to small reversals, before all protection masks.
        strength=p.directional/100
        if strength:
            w+=strength*w*(1-w)
        w*=history.get('trust',1)
        if p.shadow_guard:
            w*=1-np.clip((p.shadow_limit/100-raw@lum)/.12,0,1)*(p.shadow_keep/100)**6
        if lights is not None:
            w[lights]=0
        if p.glow:
            w[raw.max(axis=2)>=p.glow_cut/100]=0
        limit=.025+.035*strength
        rgb-=np.clip(delta*w[...,None],-limit,limit)
    history['edge_older']=prev
    history['edge_prev']=px.copy()


def settle_frame(px,raw,p,history,lights):
    # Compare input AND output so that a moving highlight cannot leave a trail.
    prev=history.get('finished')
    if prev is not None:
        rgb=px[...,:3]
        diff=np.max(np.abs(raw-history['sample']),axis=2)
        change=np.max(np.abs(rgb-prev[...,:3]),axis=2)
        weight=np.clip(1-diff/.12,0,1)*np.clip(1-change/.18,0,1)
        weight*=p.motion_hold/100
        weight*=history.get('trust',1)
        weight*=(px[...,3]==prev[...,3])&(px[...,3]>0)
        if lights is not None:
            weight[lights]=0
        if p.shadow_guard:
            y=raw @ np.array([.2126,.7152,.0722],np.float32)
            weight*=1-np.clip((p.shadow_limit/100-y)/.12,0,1)*(p.shadow_keep/100)**6
        if p.glow:
            weight[raw.max(axis=2)>=p.glow_cut/100]=0
        # Limit the correction per channel, particularly on dark panel seams.
        rgb+=np.clip((prev[...,:3]-rgb)*weight[...,None],-.022,.022)
    history['finished']=px.copy()
    history['sample']=raw


def pixel_lighting(px, raw, p, scene, animate=False):
    rgb=px[...,:3]
    y=raw @ np.array([.2126,.7152,.0722],np.float32)
    dark=np.clip((p.shadow_limit/100-y)/.12,0,1)
    dark*=dark*(3-2*dark)
    protect=dark*(p.shadow_keep/100) if p.shadow_guard else np.zeros_like(y)
    if p.shadow_guard:
        if p.shadow_steps:
            # Quantize only the unprotected component. Never scale a black pixel up.
            v=rgb.max(axis=2)
            step=p.shadow_limit/100/p.shadow_steps
            target=np.rint(v/step)*step
            rgb*= (1+dark*(target-v)/np.maximum(v,step))[...,None]
            np.clip(rgb,0,1,out=rgb)
        rgb+=(raw-rgb)*protect[...,None]
        if p.shadow_keep==100:
            np.copyto(rgb,raw,where=(protect==1)[...,None])
    if not p.glow or not p.glow_power or (p.glow_mat and scene is None):
        return
    peak=raw.max(axis=2)
    fade=1
    if animate and p.glow_fade:
        fade=np.clip(.5+(peak-p.glow_cut/100)/(p.glow_fade/100),0,1)
        fade=fade*fade*(3-2*fade)
        mask=(fade>0)&(px[...,3]>.01)
    else:
        mask=(peak>=p.glow_cut/100)&(px[...,3]>.01)
    if p.glow_mat:
        selected=np.zeros_like(mask)
        for iy,ix,_,_,_,match in camera_hits(scene,mask,p.glow_mat):
            selected[iy,ix]=match
        mask=selected
    if not mask.any():
        return
    if isinstance(fade,np.ndarray):
        rgb[mask]+=(raw[mask]-rgb[mask])*fade[mask,None]
    else:
        rgb[mask]=raw[mask]
    # Propagate whole RGB triples. Each ring inherits the strongest neighbor.
    color=np.where(mask[...,None],raw,0)
    strength=np.where(mask,peak*px[...,3]*fade,0)
    reached=mask.copy()
    h,w=mask.shape
    for ring in range(1,p.glow_radius+1):
        q=np.pad(strength,1)
        c=np.pad(color,((1,1),(1,1),(0,0)))
        for i,j in ((0,1),(1,0),(2,1),(1,2)):
            s=q[i:i+h,j:j+w]
            take=(s>strength)&~reached
            strength[take]=s[take]
            color[take]=c[i:i+h,j:j+w][take]
        new=(strength>0)&~reached
        visible=new&(px[...,3]>0)
        gain=(p.glow_power/100)*((p.glow_radius+1-ring)/p.glow_radius)**2
        rgb[visible]+=(1-rgb[visible])*color[visible]*(gain*(1-protect[visible])*strength[visible])[:,None]
        reached|=new


def process_frame(data,rh,rw,factor,settings,scene,history):
    pixels = sample_grid(data.reshape(rh,rw,4),factor,settings)
    if settings.pcs:
        from .coherence import organize
        strip_target=organize(pixels,data.reshape(rh,rw,4),factor,settings,scene,camera_hits)
    animate=history is not None
    settle=animate and settings.motion_hold
    if animate:
        frame=scene.frame_current
        stamp=(scene.camera.as_pointer(),pixels.shape,scene.frame_step,settings.motion_hold,settings.edge_hold,settings.crisp,settings.mechanical,settings.rigid_track,settings.directional,settings.pcs,settings.pcs_line,settings.pcs_color,settings.pcs_sample,settings.pcs_width,settings.pcs_strips)
        if history.get('next')!=(stamp,frame):
            history.clear()
        history['next']=(stamp,frame+scene.frame_step)
    if settings.shadow_guard or settings.glow or settle or (animate and settings.edge_hold):
        raw_rgb=pixels[...,:3].copy()
    lights = None
    if settings.keep_lights:
        lights = (pixels[...,3] > .01) & (pixels[...,:3].max(axis=2) >= settings.lamp_cut/100)
        source_lights = pixels[lights,:3].copy()
    if animate and factor==3 and settings.mechanical:
        if settings.rigid_track:
            valid=reproject_rigid(pixels,scene,history)
        history['trust']=mechanical_motion(pixels,data.reshape(rh,rw,4),history)
        if settings.rigid_track:
            # Cleaning, directional filtering and outlining each read a one-cell neighborhood. Keep
            # history out of those inputs as well as the uncovered cell itself.
            interior=valid
            for _ in range(int(settings.clean)+int(settings.outline)+int(bool(settings.directional))):
                q=np.pad(interior,1,mode='edge')
                interior=np.logical_and.reduce([q[i:i+valid.shape[0],j:j+valid.shape[1]]
                                                for i in range(3) for j in range(3)])
            trusted=history['trust']*valid
            history['trust']*=interior
    elif animate and factor==3 and settings.edge_hold:
        edge_coverage(pixels,data.reshape(rh,rw,4),settings.edge_hold)
    if history is not None and settings.detail and (settings.temporal or settings.clean or (settings.crisp and settings.coverage)):
        key = (scene.camera.as_pointer(),settings.crisp,settings.coverage,settings.temporal,settings.detail)
        detail_pass(pixels,settings,history,key,scene)
    else:
        if history is not None and settings.temporal:
            stabilize(pixels,history,(scene.camera.as_pointer(),settings.crisp,settings.coverage),settings.temporal)
        apply_style(pixels,settings,scene=scene)
    if settings.depth_blocks or settings.local_mat:
        spatial_blocks(pixels,settings,scene,lights)
    if lights is not None:
        pixels[lights,:3] = source_lights
    if settings.shadow_guard or settings.glow:
        pixel_lighting(pixels,raw_rgb,settings,scene,animate)
        if lights is not None:
            pixels[lights,:3]=source_lights
    if animate and factor==3 and settings.mechanical and settings.rigid_track:
        history['trust']=trusted
    if settle:
        settle_frame(pixels,raw_rgb,settings,history,lights)
    if animate and factor==3 and settings.edge_hold:
        damp_reversal(pixels,raw_rgb,settings,history,lights)
    if settings.pcs and strip_target is not None:
        from .strips import apply
        apply(pixels,strip_target,settings.pcs*settings.pcs_strips/10000)
    rgba = np.rint(np.clip(pixels,0,1)*255).astype(np.uint8)
    return rgba


def render_pixels(scene, settings, sequence=None, history=None, reference=False, compare=False):
    r = scene.render
    w = settings.width
    h = round(w*r.resolution_y/r.resolution_x)
    if not scene.camera:
        raise ValueError('请先设置活动相机')
    if not 4 <= h <= 2160:
        raise ValueError('画幅过窄或过高，请调整宽度或画幅比例')
    if r.use_multiview or r.use_border:
        raise ValueError('请先关闭多视图或渲染区域')
    if bpy.app.is_job_running('RENDER'):
        raise ValueError('请等待当前渲染结束')
    folder = sequence or Path(bpy.path.abspath(settings.folder)).resolve()
    if not reference and (not settings.folder or not folder.is_dir()):
        raise ValueError('请选择已有的输出目录')
    # Sample the center of each logical pixel on an odd-sized grid.
    factor = 3 if settings.crisp else 1
    rw,rh = w*factor,h*factor
    fmt = r.image_settings
    old = [(obj,key,getattr(obj,key)) for obj,key in [
        (r,'resolution_x'),(r,'resolution_y'),(r,'resolution_percentage'),
        (r,'filepath'),(r,'use_file_extension'),(r,'use_compositing'),
        (r,'use_sequencer'),(fmt,'media_type'),(fmt,'file_format'),(fmt,'color_mode'),(fmt,'color_depth')]]
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp)/'frame.png')
        try:
            r.resolution_x,r.resolution_y,r.resolution_percentage = rw,rh,100
            r.filepath = path
            r.use_file_extension = True
            r.use_compositing = r.use_sequencer = False
            fmt.media_type='IMAGE'
            fmt.file_format,fmt.color_mode,fmt.color_depth = 'PNG','RGBA','8'
            if 'FINISHED' not in bpy.ops.render.render(write_still=True):
                raise RuntimeError('渲染已取消')
        finally:
            for obj,key,value in old:
                setattr(obj,key,value)
        image = bpy.data.images.load(path,check_existing=False)
        try:
            image.colorspace_settings.name = 'Non-Color'
            data = np.empty(rw*rh*4,np.float32)
            image.pixels.foreach_get(data)
        finally:
            bpy.data.images.remove(image)
    if compare and reference and settings.pcs and history is None:
        class Original:
            pcs=0
            def __getattr__(self,key):
                return getattr(settings,key)
        before=process_frame(data,rh,rw,factor,Original(),scene,None)
        after=process_frame(data,rh,rw,factor,settings,scene,None)
        return np.hstack((before,after))
    rgba=process_frame(data,rh,rw,factor,settings,scene,history)
    if reference:
        return rgba
    if sequence:
        out = sequence / f'Pixel_{scene.frame_current:06d}.png'
        with out.open('xb') as stream:
            write_png(stream,rgba,settings.scale)
        return out
    for i in range(10000):
        out = folder / f'Pixel_{scene.frame_current:04d}_{i:03d}.png'
        try:
            stream = out.open('xb')
        except FileExistsError:
            continue
        with stream:
            write_png(stream,rgba,settings.scale)
        return out
    raise RuntimeError('同帧文件过多，请更换输出目录')


_tex = _off = None
_reference = None
_preview_area = None
_handle = None
_error = ''


def _changed(self, context):
    for area in context.screen.areas if context and context.screen else ():
        if area.type == 'VIEW_3D':
            area.tag_redraw()


def _stop():
    global _tex, _off, _reference
    _reference = None
    _tex = _off = None
    global _handle, _preview_area
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, 'WINDOW')
    _handle = _preview_area = None


@bpy.app.handlers.persistent
def _before_load(*args):
    _stop()


_drawing = False
def _draw_preview():
    global _drawing
    if _drawing:
        return
    _drawing=True
    try:
        _draw_impl()
    finally:
        _drawing=False

def live_style(px,p):
    raw=px[...,:3].copy()
    apply_style(px,p)
    if p.shadow_guard or (p.glow and not p.glow_mat):
        pixel_lighting(px,raw,p,None)
    if p.keep_lights:
        lights=raw.max(axis=2)>=p.lamp_cut/100
        px[lights,:3]=raw[lights]


def _draw_impl():
    global _error
    ctx = bpy.context
    if not ctx.area or ctx.area.as_pointer() != _preview_area or _error:
        return
    try:
        import gpu
        from gpu_extras.presets import draw_texture_2d
        p = ctx.scene.penrose_pixel
        x,y,w,h = gpu.state.viewport_get()
        if w < 4 or h < 4:
            return
        width = min(p.width,p.preview_limit,w)
        pos = (0,0)
        dw,dh = ctx.region.width,ctx.region.height
        frozen=p.camera_preview and _reference is not None and p.show_reference
        if frozen:
            px=_reference[0].astype(np.float32)
            nh,nw=px.shape[:2]
        elif p.camera_preview:
            r = ctx.scene.render
            cam = ctx.scene.camera
            if not cam:
                raise ValueError('请先指定活动相机')
            ratio = r.resolution_y/r.resolution_x
            nw = max(1,min(p.width,p.preview_limit,int(2160/ratio)))
            nh = max(1,round(nw*ratio))
            fac = 3 if p.crisp else 1
            sw,sh = nw*fac,nh*fac
            global _off
            if _off is None or (_off.width,_off.height)!=(sw,sh):
                if _off is not None:
                    _off.free()
                    _off = None
                _off = gpu.types.GPUOffScreen(sw,sh)
            dg = ctx.evaluated_depsgraph_get()
            camera = cam.evaluated_get(dg)
            view = camera.matrix_world.normalized().inverted()
            proj = camera.calc_matrix_camera(dg,x=sw,y=sh,scale_x=r.pixel_aspect_x,scale_y=r.pixel_aspect_y)
            _off.draw_view3d(ctx.scene,ctx.view_layer,ctx.space_data,ctx.region,
                             view,proj,do_color_management=True,draw_background=True)
            with _off.bind():
                buf = gpu.state.active_framebuffer_get().read_color(0,0,sw,sh,4,0,'UBYTE')
                px = sample_grid(np.frombuffer(buf,np.uint8).reshape(sh,sw,4),fac,p)
            gpu.state.viewport_set(x,y,w,h)
        if p.camera_preview:
            factor = min(dw*p.inset/100/nw,dh*.7/nh,max(1,dw-54)/nw)
            if factor>=1:
                factor=int(factor)
            dw,dh = max(1,int(nw*factor)),max(1,int(nh*factor))
            pos = (54,36)
        else:
            fb = gpu.state.active_framebuffer_get()
            buf = fb.read_color(x,y,w,h,4,0,'UBYTE')
            src = np.frombuffer(buf,dtype=np.uint8).reshape(h,w,4)
            nw = width
            nh = min(h,max(1,round(nw*h/w)))
            def pick(u,v):
                ix = ((np.arange(nw)+u)*w/nw).astype(int)
                iy = ((np.arange(nh)+v)*h/nh).astype(int)
                return src[iy[:,None],ix].astype(np.float32)
            if p.crisp:
                px = pick(.5,.5)
                if p.coverage:
                    avg = (pick(.25,.25)+pick(.75,.25)+pick(.25,.75)+pick(.75,.75))*.25
                    px += (avg-px)*(p.coverage/100)
            else:
                px = (pick(.25,.25)+pick(.75,.25)+pick(.25,.75)+pick(.75,.75))*.25
        px /= 255
        if frozen:
            yy,xx=np.ogrid[:nh,:nw]
            bg=(.21+.12*((yy//8+xx//8)%2))[...,None]
            px[...,:3]=px[...,:3]*px[...,3:]+bg*(1-px[...,3:])
        px[:,:,3] = 1
        if not frozen:
            live_style(px,p)
        inspect_values(px,p)
        global _tex
        raw = gpu.types.Buffer('FLOAT',px.size,px.ravel())
        _tex = gpu.types.GPUTexture((nw,nh),format='RGBA8',data=raw)
        _tex.filter_mode(False)
        blend = gpu.state.blend_get()
        try:
            gpu.state.blend_set('NONE')
            draw_texture_2d(_tex,pos,dw,dh)
        finally:
            gpu.state.blend_set(blend)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        _error = str(exc)


class PP_Reference(bpy.types.Operator):
    bl_idname='penrose.reference'
    bl_label='刷新单帧参照'
    bl_description='用当前相机和最终渲染设置生成静态对照，包含材质与距离处理，不写入输出目录。修改场景后需再次刷新'

    def execute(self,context):
        global _reference,_error
        s=context.scene
        p=s.penrose_pixel
        try:
            data=render_pixels(s,p,reference=True,compare=p.pcs_compare)
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        _reference=(data,s.frame_current)
        _error=''
        p.show_reference=True
        _changed(None,context)
        return {'FINISHED'}


class PP_Preview(bpy.types.Operator):
    bl_idname = 'penrose.preview'
    bl_label = '实时像素预览'
    bl_description = '在当前视口开启或关闭像素预览。全视口预览会包含网格和选中轮廓，关闭预览即可恢复原视图。'

    def execute(self,context):
        global _handle, _preview_area, _error
        active = context.area.as_pointer() == _preview_area
        _stop()
        _error = ''
        if not active:
            _preview_area = context.area.as_pointer()
            _handle = bpy.types.SpaceView3D.draw_handler_add(
                _draw_preview, (), 'WINDOW', 'POST_PIXEL')
        _changed(None,context)
        return {'FINISHED'}



STYLE_KEYS = ('crisp','coverage','bands','levels','mix','clean','cleanup',
              'outline','threshold','ink','temporal','detail','clusters','edge_mode','directional')
STYLE_DEFAULTS = {'directional':0,'clusters':False,'edge_mode':'ALL'}
LOOKS = {
    'RAW': (True,0,False,12,65,False,75,False,32,65,0,75),
    'BLOCK': (True,30,True,7,80,True,70,True,46,48,0,75),
    'LINE': (True,20,True,14,45,False,45,True,24,74,0,80),
    'MOVE': (True,65,True,12,65,True,75,True,32,65,70,75),
    'FAR': (True,72,True,8,68,True,85,True,44,55,48,70,True,'LONG'),
}


def snapshot(p):
    return {k:getattr(p,k) for k in STYLE_KEYS}


class PP_Look(bpy.types.Operator):
    bl_idname = 'penrose.look'
    bl_label = '应用风格'
    bl_description = '切换风格参数，保留输出尺寸、目录和材质选择'
    bl_options = {'UNDO'}
    action: EnumProperty(items=[('APPLY','应用',''),('SAVE','存入',''),('BACK','还原','')])

    @classmethod
    def description(cls,context,properties):
        return {'SAVE':'将当前风格写入所选槽位，覆盖该槽旧值。保存工程后可跨会话使用',
                'BACK':'交换当前风格与上次应用前的参数，可来回对照',
                'APPLY':cls.bl_description}[properties.action]

    def execute(self,context):
        p = context.scene.penrose_pixel
        if self.action=='SAVE':
            if p.look in LOOKS:
                self.report({'WARNING'},'请先选择自定义槽位')
                return {'CANCELLED'}
            p['slot_'+p.look]=snapshot(p)
            return {'FINISHED'}
        if self.action=='BACK':
            values=p.get('previous')
        elif p.look in LOOKS:
            values=dict(zip(STYLE_KEYS,LOOKS[p.look]))
        else:
            values=p.get('slot_'+p.look)
        if not values:
            self.report({'WARNING'},'尚无可读取的风格')
            return {'CANCELLED'}
        values={**STYLE_DEFAULTS,**dict(values)}
        p['previous']=snapshot(p)
        for k in STYLE_KEYS:
            if k in values:
                setattr(p,k,values[k])
        return {'FINISHED'}


class PP_Iso(bpy.types.Operator):
    bl_idname='penrose.iso'
    bl_label='等距相机'
    bl_description='用所选物体的包围盒构图。未选择时使用可见网格，保留原相机'
    bl_options={'UNDO'}
    restore: BoolProperty(default=False)

    @classmethod
    def description(cls,context,properties):
        return '切回原来的活动相机，保留新建的等距相机' if properties.restore else cls.bl_description

    def execute(self,context):
        from mathutils import Vector
        s=context.scene
        p=s.penrose_pixel
        if self.restore:
            if not p.original or p.original.name not in s.objects:
                self.report({'WARNING'},'原相机不存在')
                return {'CANCELLED'}
            s.camera=p.original
            return {'FINISHED'}
        dg=context.evaluated_depsgraph_get()
        targets=[o for o in context.selected_objects if o.type in {'MESH','CURVE','FONT','SURFACE'}]
        if not targets:
            targets=[o for o in context.visible_objects if o.type=='MESH' and not o.hide_render]
        pts=[o.matrix_world@Vector(c) for ob in targets for o in [ob.evaluated_get(dg)] for c in o.bound_box]
        if not pts:
            self.report({'WARNING'},'请先选中要构图的模型')
            return {'CANCELLED'}
        signs={'SE':(1,-1,1),'SW':(-1,-1,1),'NE':(1,1,1),'NW':(-1,1,1)}
        direction=Vector(signs[p.bearing]).normalized()
        q=(-direction).to_track_quat('-Z','Y')
        loc=[q.inverted()@pt for pt in pts]
        lo=Vector(tuple(map(min,zip(*loc))))
        hi=Vector(tuple(map(max,zip(*loc))))
        span=hi-lo
        dist=max(span.length,1.0)*2
        cam=p.iso_camera
        if not cam or cam.name not in s.objects or not cam.get('penrose_generated'):
            cam=bpy.data.objects.new('Penrose Iso',bpy.data.cameras.new('Penrose Iso'))
            s.collection.objects.link(cam)
            cam['penrose_generated']=True
            p.iso_camera=cam
        if s.camera and s.camera!=cam:
            p.original=s.camera
        cam.rotation_euler=q.to_euler()
        cam.location=q@((hi+lo)*.5)+direction*dist
        cam.data.type='ORTHO'
        cam.data.clip_start=.001
        cam.data.clip_end=dist*4
        cam.data.ortho_scale=1
        bounds=cam.data.view_frame(scene=s)
        cam.data.ortho_scale=max(.01,span.x/(2*max(v.x for v in bounds)),span.y/(2*max(v.y for v in bounds)))*(1+p.margin/100)
        s.camera=cam
        return {'FINISHED'}


def reproject_rigid(px,scene,history):
    # Map today's visible surface to the previous camera via object-local coordinates.
    h,w=px.shape[:2]
    dg=bpy.context.evaluated_depsgraph_get()
    cam=scene.camera.evaluated_get(dg)
    r=scene.render
    proj=cam.calc_matrix_camera(dg,x=w,y=h,scale_x=r.pixel_aspect_x,scale_y=r.pixel_aspect_y)
    clip=proj@cam.matrix_world.normalized().inverted_safe()
    old=history.get('rigid_map')
    keys=np.zeros((h,w),np.int64)
    faces=np.full((h,w),-1,np.int32)
    matrices={}
    remap={}
    iy,ix=np.indices((h,w),dtype=np.int32)
    valid=np.zeros((h,w),bool)
    for y,x,point,obj,face,world in camera_hits(scene,px[...,3]>.01,None,True):
        key=obj.as_pointer()
        if key not in matrices:
            matrices[key]=clip@world
            if old and key in old[2] and abs(world.determinant())>1e-10:
                remap[key]=old[2][key]@world.inverted_safe()
        keys[y,x]=key
        faces[y,x]=face
        if key not in remap:
            continue
        q=remap[key]@point.to_4d()
        if q.w<=0 or abs(q.z)>q.w:
            continue
        u=(q.x/q.w+1)*w*.5
        v=(q.y/q.w+1)*h*.5
        if not (0<=u<w and 0<=v<h):
            continue
        j,i=int(v),int(u)
        if old[0][j,i]==key and old[1][j,i]==face:
            iy[y,x],ix[y,x]=j,i
            valid[y,x]=True
    history['rigid_map']=(keys,faces,matrices)
    if old:
        for name in ('mechanical','raw','pixels','finished','sample','edge_prev','edge_older','edge_valid'):
            if history.get(name) is not None:
                history[name]=history[name][iy,ix]
        if history.get('edge_older') is not None:
            bad=~history['edge_valid']
            history['edge_older'][bad]=history['edge_prev'][bad]
    history['edge_valid']=valid
    return valid


def camera_hits(scene, mask, material, tracking=False):
    from mathutils import Vector
    dg=bpy.context.evaluated_depsgraph_get()
    cam=scene.camera.evaluated_get(dg)
    if cam.data.type not in {'ORTHO','PERSP'}:
        raise ValueError('按距离或材质处理仅支持正交和透视相机')
    mat=cam.matrix_world.normalized()
    corners=cam.data.view_frame(scene=scene)
    left,right=min(v.x for v in corners),max(v.x for v in corners)
    bottom,top=min(v.y for v in corners),max(v.y for v in corners)
    h,w=mask.shape
    cache={}
    axis=-mat.col[2].xyz
    for y,x in zip(*np.nonzero(mask)):
        local=Vector((left+(x+.5)*(right-left)/w,bottom+(y+.5)*(top-bottom)/h,corners[0].z))
        if cam.data.type=='ORTHO':
            local.z=0
            origin=mat@local
            direction=-mat.col[2].xyz
        else:
            origin=mat.translation
            direction=(mat.to_3x3()@local).normalized()
        hit,point,_,idx,obj,world=scene.ray_cast(dg,origin,direction)
        if not hit or idx<0 or obj.type!='MESH':
            continue
        if tracking:
            if not obj.hide_render and obj.type=='MESH':
                yield y,x,point,obj,idx,world
            continue
        if obj not in cache:
            ev=obj.evaluated_get(dg)
            slots={i for i,slot in enumerate(ev.material_slots) if material and slot.material and slot.material.original==material.original}
            cache[obj]=(ev,slots,len(cache)+1)
        ev,slots,oid=cache[obj]
        if idx<len(ev.data.polygons):
            slot=ev.data.polygons[idx].material_index
            yield y,x,(point-mat.translation).dot(axis),oid,slot,slot in slots


def spatial_blocks(px,p,scene,lights):
    mask=px[...,3]>.01
    if lights is not None:
        mask &= ~lights
    h,w=mask.shape
    sizes=np.ones((h,w),np.uint8)
    ids=np.zeros((h,w),np.int64)
    for y,x,z,oid,slot,local in camera_hits(scene,mask,p.local_mat):
        sizes[y,x]=p.local_size if local else (p.far_size if p.depth_blocks and z>=p.depth_start else 1)
        ids[y,x]=(oid<<32)+slot
    for n in np.unique(sizes):
        if n<=1:
            continue
        y,x=np.nonzero(sizes==n)
        # Sample the actual pixel nearest the group mean, without mixing materials.
        keys=np.stack((y//n,x//n,ids[y,x]),axis=1)
        _,inv=np.unique(keys,axis=0,return_inverse=True)
        inv=inv.ravel()
        rgb=px[y,x,:3]
        count=np.bincount(inv)
        mean=np.stack([np.bincount(inv,weights=c)/count for c in rgb.T],axis=1)
        dist=np.sum((rgb-mean[inv])**2,axis=1)
        order=np.lexsort((dist,inv))
        selected=order[np.cumsum(count)-count]
        px[y,x,:3]=rgb[selected[inv]]


def protect_material(px, base, material, scene):
    def cross(mask):
        q=np.pad(mask,1)
        return mask | q[:-2,1:-1] | q[2:,1:-1] | q[1:-1,:-2] | q[1:-1,2:]
    edges=np.any(px[...,:3]!=base,axis=2)
    protected=np.zeros_like(edges)
    for y,x,_,_,_,local in camera_hits(scene,cross(edges),material):
        if local:
            protected[y,x]=True
    restore=edges & cross(protected)
    px[restore,:3]=base[restore]



class PP_Settings(bpy.types.PropertyGroup):
    rigid_track: BoolProperty(name='刚体运动跟踪',description='按网格物体变换和相机轨迹回查前帧，遮挡后重新露出的面不混入旧色。适合独立齿轮与连杆，逐像素查询较慢，不适用于变形或重复实例',default=False)
    mechanical: BoolProperty(name='机械运动保护',description='用于齿轮、轮辐和连杆序列。按九点覆盖率采样，运动边缘减少历史帧混合，替代抗爬动的空间平滑，保留三帧判断。需要硬边采样',default=False)
    show_reference: BoolProperty(name='显示静态参照',description='切换当前实时画面与上次单帧渲染，参照不会随时间线或设置自动更新',default=False,options={'SKIP_SAVE'},update=_changed)
    edge_hold: IntProperty(name='序列抗爬动',description='硬边采样时按九点覆盖率稳定斜边，减弱细杆与亮点上的处理。过高可能软化轮廓，设为 0 关闭',min=0,max=100,default=0,subtype='PERCENTAGE')
    motion_hold: IntProperty(name='序列光影稳定',description='只平滑序列中颜色变化较小的像素，跳帧或切换相机后重置。与序列防闪烁独立，设为 0 关闭',default=0,min=0,max=85,subtype='PERCENTAGE')
    glow_fade: IntProperty(name='辉光渐入范围',description='序列中以光源阈值为中心逐渐点亮辉光，减少灯带突然明灭。设为 0 恢复硬阈值',default=0,min=0,max=40,subtype='PERCENTAGE')
    shadow_guard: BoolProperty(update=_changed,name='阴影细节保护',description='从风格处理前的采样恢复暗部颜色，并减弱暗处辉光。保护越强，序列防闪烁的影响越小')
    shadow_limit: IntProperty(update=_changed,name='暗部上限',description='按显示亮度识别暗部，接近上限的 12 个百分点内平滑过渡',default=40,min=12,max=80,subtype='PERCENTAGE')
    shadow_keep: IntProperty(update=_changed,name='细节保留',description='控制暗部原色比例，100% 时深阴影保留采样色并抑制辉光',default=85,min=0,max=100,subtype='PERCENTAGE')
    shadow_steps: IntProperty(update=_changed,name='阴影色阶',description='按暗部上限划分亮度间隔，设为 0 关闭额外分层，建议先保留原有渐变',min=0,max=32,default=0)
    glow: BoolProperty(update=_changed,name='阶梯辉光',description='以采样中的亮点为中心逐格衰减，保留光源颜色及原有透明度')
    glow_mat: PointerProperty(type=bpy.types.Material,name='辉光材质',description='只让指定网格材质上的亮点发光，留空时所有达到阈值的像素均可发光')
    glow_cut: IntProperty(update=_changed,name='光源阈值',description='以采样颜色的最高通道筛选光源，增加可排除较暗反射',default=85,min=1,max=100,subtype='PERCENTAGE')
    glow_power: IntProperty(update=_changed,name='辉光强度',description='调节第一圈光晕的混合比例，设为 0 时跳过辉光处理',default=30,min=0,max=100,subtype='PERCENTAGE')
    glow_radius: IntProperty(update=_changed,name='辉光半径',description='按基础像素计算光晕圈数，沿水平与垂直方向扩散',default=3,min=1,max=8)
    depth_blocks: BoolProperty(name='按距离简化',description='导出时按相机轴向距离合并远处网格的像素，会增加耗时')
    depth_start: FloatProperty(name='远景起点',description='从相机沿视线方向量起，超过此距离应用远景格宽',subtype='DISTANCE',unit='LENGTH',default=10,min=0)
    far_size: IntProperty(name='远景格宽',description='每格占用的基础像素边长，只在同一网格和材质内合并',default=2,min=2,max=8)
    local_mat: PointerProperty(type=bpy.types.Material,name='局部材质',description='指定材质优先使用局部格宽，清空后恢复全局规则')
    local_size: IntProperty(name='局部格宽',description='设为 1 保留该材质原有精度，增大可单独简化该材质',default=1,min=1,max=8)
    keep_lights: BoolProperty(update=_changed,name='保留亮点原色',description='导出时恢复采样后的亮点颜色，免受分层、描边及像素合并影响')
    lamp_cut: IntProperty(update=_changed,name='亮点阈值',description='按采样颜色最亮通道识别，也会保留部分反光与亮色贴图',default=90,min=1,max=100,subtype='PERCENTAGE')
    clusters: BoolProperty(name='保护像素簇',default=False,update=_changed,description='仅简化背景颜色一致的弱杂点，保留连续细线、强反差点和亮色灯带')
    edge_mode: EnumProperty(name='描边范围',default='ALL',update=_changed,description='选择哪些边缘参与描边。透明轮廓需要透明背景，实时预览不含透明度',items=[
        ('ALL','全部反差','保留纹理接缝与透明边缘'),
        ('LONG','连续边缘','相邻位置也有同向反差时才描线，减少孤立碎线，保留透明边缘'),
        ('RIM','仅透明轮廓','仅沿透明度变化压暗内侧，需开启胶片透明并导出查看')])
    check_mode: EnumProperty(name='明暗检查',description='仅改变实时预览，按显示颜色估算明暗，不影响导出',items=[
        ('COLOR','彩色','显示当前像素风格'),
        ('GRAY','灰度','去掉色相，检查主体和背景的明暗分离'),
        ('THREE','三档','以 33% 和 67% 为界，检查大块明暗关系'),
        ('LIGHT','高光','亮度达到阈值的像素显示为白色，检查灯带和视觉焦点')],default='COLOR',update=_changed)
    light_cut: IntProperty(name='高光阈值',description='降低阈值可纳入较暗的灯光，仅影响高光检查',min=1,max=100,default=80,subtype='PERCENTAGE',update=_changed)
    look: EnumProperty(name='风格',description='选择内置风格或三个工程内槽位，点击应用后生效',items=[
        ('RAW','贴图原色','关闭分层、描边与杂色简化，保留硬边采样'),
        ('BLOCK','建筑块面','七级明暗，适合对白模进行轮廓检查'),
        ('LINE','机械接缝','突出纹理和接缝，不清理杂色'),
        ('MOVE','慢速运镜','针对缓慢运动的防闪烁和细节保护'),
        ('A','自定义 A','随场景保存'),('B','自定义 B','随场景保存'),('C','自定义 C','随场景保存'),
        ('FAR','建筑远景','按整幅画面简化远景纹理，保留成组线条和亮点，不按相机距离分区')])
    bearing: EnumProperty(name='观察方向',description='从所选方向俯视，点击等距构图后更新',items=[('SE','+X −Y',''),('SW','−X −Y',''),('NE','+X +Y',''),('NW','−X +Y','')])
    margin: IntProperty(name='画幅余量',description='在刚好容纳包围盒的基础上扩大正交范围，调高可留出更多背景',subtype='PERCENTAGE',default=15,min=0,max=100)
    original: PointerProperty(type=bpy.types.Object,options={'HIDDEN'},description='上一次使用的场景相机')
    iso_camera: PointerProperty(type=bpy.types.Object,options={'HIDDEN'},description='插件创建并重复使用的正交相机')
    exempt: PointerProperty(type=bpy.types.Material,name='免描边',description='单帧参照和导出时跳过该材质及紧邻一格的描边，适合舷窗和灯带。会增加耗时')
    camera_preview: BoolProperty(name='独立相机小窗',default=False,update=_changed,description='在视口左下角显示活动相机的构图，主视角可自由旋转。小窗沿用当前视口着色，灯光效果以导出为准。')
    inset: IntProperty(name='小窗宽度',default=40,min=15,max=75,subtype='PERCENTAGE',update=_changed,description='按视口宽度的百分比调整小窗大小。只改变显示尺寸，导出分辨率保持不变。')
    preview_limit: IntProperty(name='预览宽度上限',default=480,min=64,max=1920,update=_changed,description='限制实时预览的采样宽度。预览卡顿时调低此值，导出仍使用基础宽度。')
    width: IntProperty(update=_changed,name='基础宽度',default=320,min=32,max=1920,description='设置放大前每行的像素数，高度按画幅比例计算。数值越小，像素颗粒越大。')
    scale: IntProperty(update=_changed,name='放大倍数',default=4,min=1,max=8,description='将每个像素放大成等色方块。选 4 倍时，320 × 180 会导出为 1280 × 720，细节数量保持不变。')
    crisp: BoolProperty(update=_changed,name='硬边采样',default=True,description='导出时按三倍宽高渲染，再取每格中心像素。轮廓更清晰，但会增加渲染时间和显存占用。')
    coverage: IntProperty(name='边缘平滑',subtype='PERCENTAGE',default=0,min=0,max=100,update=_changed,description='混入中心像素周围的颜色，减少细线跳动。设为 0 时只取中心像素，调高后边缘更柔和。')
    detail: IntProperty(name='序列细节保护',subtype='PERCENTAGE',default=75,min=0,max=100,description='仅用于序列导出。调高可保护平滑或去杂色时易丢失的细线和高光。配合防闪烁可追踪邻近像素，设为 0 关闭保护。')
    temporal: IntProperty(name='序列防闪烁',subtype='PERCENTAGE',default=0,min=0,max=90,description='仅用于序列导出。调高可减轻相邻帧的亮度闪烁，快速运动出现拖影时请调低。设为 0 可关闭跨帧混合。')
    bands: BoolProperty(update=_changed,name='明暗分层',default=False,description='把明暗渐变分成色阶，保留贴图色相。开启后可调整级数和强度，背景也会受影响。')
    levels: IntProperty(update=_changed,name='明暗级数',default=12,min=3,max=64,description='决定明暗分成多少级。级数少时色块更分明，级数多时渐变更自然。')
    mix: IntProperty(update=_changed,name='分层强度',subtype='PERCENTAGE',default=65,min=0,max=100,description='控制分层效果与原始明暗的混合比例。0% 保留原始明暗，100% 完全使用分层结果。')
    pcs: IntProperty(name='像素一致性 · 实验',description='在相机渲染和静态参照中整理像素。0 保持原结果，启用后逐格检测表面，可能较慢',min=0,max=100,default=0,subtype='PERCENTAGE',update=_changed)
    pcs_color: IntProperty(name='色块归并',description='用邻域内已有颜色收拢低对比噪点，过高可能削弱细微纹理',min=0,max=100,default=90,subtype='PERCENTAGE')
    pcs_line: IntProperty(name='接缝规整',description='仅处理近直线的细暗槽，参考附近同向结构校正阶梯，最多偏移一格',min=0,max=100,default=100,subtype='PERCENTAGE')
    pcs_strips: IntProperty(name='独立窄条明暗',description='沿一至两格宽的独立网格或材质条统一亮度，不移动边界。可能减弱真实反光，0 关闭，建议先试 60%',min=0,max=100,default=0,subtype='PERCENTAGE')
    pcs_width: BoolProperty(name='修整线宽',description='允许把以单格为主的接缝中的偶发双格收回一格',default=True)
    pcs_sample: BoolProperty(name='结构采样',description='硬边采样时优先保留有跨格方向支持的中心样本，避免邻色渗入',default=True)
    pcs_compare: BoolProperty(name='静态参照左右对比',description='刷新单帧参照后左侧为关闭一致性，右侧为当前强度，正式导出不拼接',default=False)
    directional: IntProperty(update=_changed,name='方向光影整理',subtype='PERCENTAGE',default=0,min=0,max=100,description='沿横、竖和斜线减弱同色表面的亮度杂点，建议从 50% 开始。配合抗爬动抑制亮度反复跳变。过高可能削弱浅纹理，设为 0 关闭。')
    clean: BoolProperty(update=_changed,name='简化杂色',default=False,description='弱化大块同色区域中的孤立杂点。若铆钉、星光等小细节消失，请降低简化强度。')
    cleanup: IntProperty(update=_changed,name='简化强度',subtype='PERCENTAGE',default=75,min=0,max=100,description='控制孤立像素向邻近颜色靠拢的程度。调高可减少杂点，也可能抹去微小高光。')
    outline: BoolProperty(update=_changed,name='对比描边',default=False,description='在明暗交界的暗侧和透明轮廓内侧压暗一格像素。贴图中的高对比纹理也可能产生描边。')
    threshold: IntProperty(update=_changed,name='边缘阈值',default=32,min=0,max=255,description='设置产生描边所需的最小反差。调低可显示更多接缝，调高可减少纹理上的碎线。')
    ink: IntProperty(update=_changed,name='描边强度',subtype='PERCENTAGE',default=65,min=0,max=100,description='控制描边的深浅。数值越高，线条越暗，线宽保持不变。')
    folder: StringProperty(name='目录',subtype='DIR_PATH',default='//',description='选择已有的 PNG 输出文件夹。双斜杠 // 表示当前工程所在目录，未保存工程请先选择绝对路径。')


class PP_Render(bpy.types.Operator):
    bl_idname = 'penrose.render_pixel'
    bl_label = '渲染当前帧为 PNG'
    bl_description = '用活动相机渲染当前帧并保存为 PNG，自动编号避免覆盖。跳过合成和视频序列，序列专用参数不生效。'
    def execute(self,context):
        p = context.scene.penrose_pixel
        if p.folder.startswith('//') and not bpy.data.filepath:
            self.report({'ERROR'},'未保存工程请先选择绝对输出目录')
            return {'CANCELLED'}
        try:
            out = render_pixels(context.scene,p)
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        self.report({'INFO'},str(out))
        return {'FINISHED'}


class PP_Sequence(bpy.types.Operator):
    bl_idname = 'penrose.sequence'
    bl_label = '导出 PNG 序列'
    bl_description = '按场景的起止帧和步长导出 PNG 到新子目录。按 Esc 可在帧间停止，保留已导出的图片并恢复原帧。'
    _timer = None

    def execute(self,context):
        import tempfile
        s = context.scene
        p = s.penrose_pixel
        try:
            base = Path(bpy.path.abspath(p.folder))
            if not p.folder or (p.folder.startswith('//') and not bpy.data.filepath) or not base.is_dir():
                raise ValueError('请先选择有效输出目录')
            if not s.camera or bpy.app.is_job_running('RENDER'):
                raise ValueError('请检查活动相机和渲染状态')
            self.frames = range(s.frame_start,s.frame_end+1,s.frame_step)
            if not self.frames:
                raise ValueError('帧范围为空')
            self.dest = Path(tempfile.mkdtemp(prefix='PixelSequence_',dir=base))
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        self.scene = s
        self.start = (s.frame_current,s.frame_subframe)
        self.index = 0
        self.history = {}
        wm = context.window_manager
        wm.progress_begin(0,len(self.frames))
        self._timer = wm.event_timer_add(.08,window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def cancel(self,context):
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
            context.window_manager.progress_end()
            self.scene.frame_set(self.start[0],subframe=self.start[1])
            if context.area:
                context.area.header_text_set(None)

    def modal(self,context,event):
        if event.type=='ESC' or self.scene != context.scene:
            self.cancel(context)
            self.report({'INFO'},f'已停止，保留 {self.index} 帧 · {self.dest}')
            return {'CANCELLED'}
        if event.type=='TIMER':
            try:
                s = self.scene
                s.frame_set(self.frames[self.index])
                render_pixels(s,s.penrose_pixel,self.dest,self.history)
                self.index += 1
                context.window_manager.progress_update(self.index)
                if context.area:
                    context.area.header_text_set(f'像素序列 {self.index}/{len(self.frames)}   Esc 停止')
            except Exception as exc:
                self.cancel(context)
                self.report({'ERROR'},str(exc))
                return {'CANCELLED'}
            if self.index == len(self.frames):
                self.cancel(context)
                self.report({'INFO'},str(self.dest))
                return {'FINISHED'}
        return {'RUNNING_MODAL'}



class PP_Panel(bpy.types.Panel):
    bl_idname = 'VIEW3D_PT_penrose_pixel'
    bl_label = '彭罗斯像素  /  Penrose Pixel'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '像素'
    def draw(self,context):
        ui = self.layout
        p = context.scene.penrose_pixel
        r = context.scene.render
        active = context.area.as_pointer() == _preview_area
        ui.operator('penrose.preview',text='关闭实时预览' if active else '开启实时预览',depress=active)
        ui.prop(p,'camera_preview')
        if active:
            ui.prop(p,'check_mode',expand=True)
            if p.check_mode == 'LIGHT':
                ui.prop(p,'light_cut')
            ui.prop(p,'preview_limit')
            if p.camera_preview:
                ui.prop(p,'inset')
                ui.operator('penrose.reference',icon='RENDER_STILL')
                if _reference is not None:
                    ui.prop(p,'show_reference',toggle=True)
                if _reference is not None and p.show_reference:
                    ui.label(text=f'静态参照 · 第 {_reference[1]} 帧 · 手动刷新')
                else:
                    ui.label(text='实时 · 视口着色 · 无材质筛选与距离处理')
            else:
                ui.label(text='视口近似预览 · 含叠加层')
            if _error:
                ui.label(text=_error[:60],icon='ERROR')
        box=ui.box()
        box.prop(p,'look')
        row=box.row(align=True)
        row.operator('penrose.look',text='应用').action='APPLY'
        if p.look not in LOOKS:
            row.operator('penrose.look',text='存入槽位').action='SAVE'
        if 'previous' in p:
            row.operator('penrose.look',text='切换前后').action='BACK'
        box=ui.box()
        box.prop(p,'bearing')
        box.prop(p,'margin')
        row=box.row(align=True)
        row.operator('penrose.iso',text='等距构图').restore=False
        if p.original:
            row.operator('penrose.iso',text='切回原相机').restore=True
        for key in ('width','scale'):
            ui.prop(p,key)
        ui.label(text='沿用模型贴图、材质与场景光照')
        ui.prop(p,'crisp')
        if p.crisp:
            ui.prop(p,'coverage',slider=True)
        ui.prop(p,'bands')
        if p.bands:
            ui.prop(p,'levels')
            ui.prop(p,'mix',slider=True)
        box=ui.box()
        box.prop(p,'pcs',slider=True)
        if p.pcs:
            for key in ('pcs_color','pcs_line','pcs_width','pcs_strips','pcs_sample','pcs_compare'):
                box.prop(p,key)
            box.label(text='仅渲染与静态参照 · 需手动刷新')
        ui.prop(p,'directional',slider=True)
        ui.prop(p,'clean')
        if p.clean:
            ui.prop(p,'cleanup',slider=True)
            ui.prop(p,'clusters')
        ui.prop(p,'outline')
        if p.outline:
            ui.prop(p,'edge_mode')
            if p.edge_mode=='RIM':
                ui.label(text='透明轮廓见单帧参照或导出')
                if not r.film_transparent:
                    ui.label(text='请开启胶片透明',icon='INFO')
            ui.prop(p,'threshold')
            ui.prop(p,'ink',slider=True)
            ui.prop(p,'exempt')
            if p.exempt:
                ui.label(text='免描边见单帧参照或导出')
        box=ui.box()
        box.label(text='局部像素与亮点')
        box.prop(p,'depth_blocks')
        if p.depth_blocks:
            box.prop(p,'depth_start')
            box.prop(p,'far_size')
        box.prop(p,'local_mat')
        if p.local_mat:
            box.prop(p,'local_size')
        box.prop(p,'keep_lights')
        if p.keep_lights:
            box.prop(p,'lamp_cut')
        box=ui.box()
        box.label(text='像素光影')
        box.prop(p,'shadow_guard')
        if p.shadow_guard:
            for key in ('shadow_limit','shadow_keep','shadow_steps'):
                box.prop(p,key)
        box.prop(p,'glow')
        if p.glow:
            for key in ('glow_mat','glow_cut','glow_power','glow_radius'):
                box.prop(p,key)
        h = round(p.width*r.resolution_y/r.resolution_x)
        ui.label(text=f'{p.width} × {h}  →  {p.width*p.scale} × {h*p.scale}')
        ui.prop(p,'folder')
        ui.label(text='相机单帧 · 跳过合成和视频序列')
        ui.operator(PP_Render.bl_idname,icon='RENDER_STILL')
        s=context.scene
        ui.label(text=f'{s.frame_start} – {s.frame_end} 帧 · 步长 {s.frame_step}')
        ui.prop(p,'temporal',slider=True)
        ui.prop(p,'detail',slider=True)
        ui.prop(p,'motion_hold',slider=True)
        if p.crisp:
            ui.prop(p,'mechanical')
            if p.mechanical:
                ui.prop(p,'rigid_track')
            ui.prop(p,'edge_hold',slider=True)
        if p.glow:
            ui.prop(p,'glow_fade',slider=True)
        ui.operator(PP_Sequence.bl_idname,icon='RENDER_ANIMATION')


classes = (PP_Settings,PP_Look,PP_Iso,PP_Preview,PP_Reference,PP_Render,PP_Sequence,PP_Panel)


def register():
    bpy.app.handlers.load_pre.append(_before_load)
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.penrose_pixel = PointerProperty(type=PP_Settings)


def unregister():
    _stop()
    bpy.app.handlers.load_pre.remove(_before_load)
    del bpy.types.Scene.penrose_pixel
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
