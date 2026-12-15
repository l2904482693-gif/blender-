import bpy,sys,tempfile,traceback,numpy as np
from pathlib import Path
root=Path(__file__).parent
sys.path.insert(0,str(root))
import penrose_pixel as pp
pp.register()
C=bpy.context
log=root/'work/gui_p0.log'
log.write_text('START\n')
def note(x):
    with log.open('a',encoding='utf8') as f: print(x,file=f)
step=0
seen=[]
orig=pp._draw_impl
def capture():
    orig()
    if C.area and C.area.as_pointer()==pp._preview_area and pp._tex is not None:
        seen.append(step)
pp._draw_impl=capture
def run():
    global step
    try:
        area=next(a for a in C.screen.areas if a.type=='VIEW_3D')
        reg=next(r for r in area.regions if r.type=='WINDOW')
        s=C.scene
        p=s.penrose_pixel
        with C.temp_override(area=area,region=reg):
            note((step,pp._error,len(seen)))
            assert not pp._error
            if step==0:
                p.directional=65
                p.pcs=80
                p.pcs_strips=80
                p.pcs_compare=True
                p.width=256
                p.scale=2
                p.camera_preview=True
                p.shadow_guard=p.glow=p.keep_lights=True
                p.glow_mat=bpy.data.materials['Habitat lights']
                p.depth_blocks=True
                p.depth_start=34
                bpy.ops.penrose.preview()
            elif step==1:
                assert seen
                with tempfile.TemporaryDirectory() as tmp:
                    p.folder=tmp
                    assert bpy.ops.penrose.reference()=={'FINISHED'}
                    assert not list(Path(tmp).iterdir())
                    both=pp._reference[0]
                    assert both.shape[1]==2*p.width
                    ref=both[:,p.width:]
                    assert not np.array_equal(ref,both[:,:p.width])
                    im=bpy.data.images.load(str(pp.render_pixels(s,p)),check_existing=False)
                    im.colorspace_settings.name='Non-Color'
                    w,h=im.size
                    px=np.rint(np.array(im.pixels[:]).reshape(h,w,4)*255).astype(np.uint8)
                    assert np.array_equal(px,np.repeat(np.repeat(ref,2,axis=0),2,axis=1))
                    note('PCS AB RGBA PASS')
                    bpy.data.images.remove(im)
            elif step==2:
                assert 2 in seen
                p.show_reference=False
                p.glow_mat=None
                p.check_mode='THREE'
            elif step==3:
                assert 3 in seen
                p.camera_preview=False
            elif step==4:
                assert 4 in seen
                bpy.ops.penrose.preview()
                assert pp._reference is None
                note('GUI PASS')
                bpy.ops.wm.quit_blender()
                return None
            step+=1
            area.tag_redraw()
            return 1.2
    except Exception:
        note(traceback.format_exc())
        bpy.ops.wm.quit_blender()
bpy.app.timers.register(run,first_interval=1)
