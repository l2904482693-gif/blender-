# SPDX-License-Identifier: GPL-3.0-or-later
"""Photometric correction for narrow mesh strips. Never relocate a sample."""
import numpy as np
from .coherence import LUMA


def runs(ids):
    # Every 1-2 cell vertical span bordered by two OTHER visible surfaces.
    same=ids[1:]==ids[:-1]
    start=np.zeros_like(ids,bool)
    start[1:]=~same
    start &= ids!=0
    start[:2]=False
    start[-4:]=False
    r,c=np.nonzero(start)
    width=1+same[r,c].astype(int)
    width+=(width==2)&same[r+1,c]
    valid=(ids[r+width,c]!=ids[r,c])&(ids[r-1,c]!=0)&(ids[r+width,c]!=0)
    r,c,width=r[valid],c[valid],width[valid]
    keys=ids[r,c]
    # Follow adjacent runs instead of sorting solely by object and column.
    # Disjoint parts of one mesh may occupy the same column.
    lookup={(y,x):i for i,(y,x) in enumerate(zip(r,c))}
    def neighbor(i,step):
        choices=[]
        for dy in range(-2,3):
            j=lookup.get((r[i]+dy,c[i]+step))
            if j is not None and keys[j]==keys[i] and abs(2*dy+width[j]-width[i])<=3:
                choices.append(j)
        return choices[0] if len(choices)==1 else None
    seen=set()
    for i in range(len(c)):
        if i in seen: continue
        seen.add(i)
        halves=[]
        for step in (-1,1):
            part=[]
            j=i
            while True:
                k=neighbor(j,step)
                if k is None or k in seen or neighbor(k,-step)!=j: break
                part.append(k)
                seen.add(k)
                j=k
            halves.append(part)
        path=halves[0][::-1]+[i]+halves[1]
        if len(path)>=13:
            yield r[path],c[path],width[path]


def measure(src,ids,eligible,ink):
    y=src@LUMA
    for r,c,w in runs(ids):
        # Sliding regression rejects bends, endpoints and perspective junctions.
        mid=r+(w-1)*.5
        windows=np.lib.stride_tricks.sliding_window_view(mid,11)
        axis=np.arange(-5,6)
        slope=windows@axis/110
        fit=windows.mean(axis=1)[:,None]+slope[:,None]*axis
        good=(abs(slope)<=1)&(np.max(abs(windows-fit),axis=1)<.68)
        # Distinct flanks must agree, without importing their color.
        lo=y[r-2,c]
        hi=y[r+w+1,c]
        line=(y[r,c]+y[r+w-1,c])*.5
        contrast=(lo+hi)*.5-line
        support=(abs(lo-hi)<.105)&(abs(contrast)>.085)
        sign=np.sign(np.median(contrast))
        support &= contrast*sign>0
        good &= support[5:-5] & (w[5:-5]<=2)
        good &= np.convolve(support.astype(int),np.ones(11),'valid')>=8
        if not np.any(good): continue
        median=np.median(np.lib.stride_tricks.sliding_window_view(line,11),axis=1)
        if sign>0 and ink:
            median-=np.minimum(.085,median*.25)*min(1,ink/60)
        for offset in (0,1):
            row=r[5:-5]+offset
            col=c[5:-5]
            keep=good&(w[5:-5]>offset)&eligible[row,col]
            keep &= abs(y[row,col]-line[5:-5])<.12
            if np.any(keep):
                yield row[keep],col[keep],median[keep]


def plan(px,ids,p):
    rgb=px[...,:3]
    y=rgb@LUMA
    eligible=(px[...,3]>.995)&(np.ptp(rgb,axis=2)<.34)&(y>.10)&(y<.90)
    if p.shadow_guard: eligible &= y>p.shadow_limit/100
    if p.keep_lights: eligible &= rgb.max(axis=2)<p.lamp_cut/100
    if p.glow: eligible &= rgb.max(axis=2)<p.glow_cut/100
    target=np.zeros_like(y)
    for transpose in (False,True):
        data=(rgb.transpose(1,0,2),ids.T,eligible.T) if transpose else (rgb,ids,eligible)
        dst=target.T if transpose else target
        for r,c,v in measure(*data,p.ink if p.outline else 0):
            dst[r,c]=v
    return target


def apply(px,target,strength):
    r,c=np.nonzero(target)
    rgb=px[r,c,:3]
    y=rgb@LUMA
    # Constrain the correction and scale all channels together to preserve hue.
    diff=np.clip(target[r,c]-y,-.20,.20)*strength
    scale=1+diff/np.maximum(y,.06)
    scale=np.minimum(scale,1/np.maximum(rgb.max(axis=1),.01))
    px[r,c,:3]=rgb*scale[:,None]
