import bpy,sys
from pathlib import Path
if 'bl_ext.user_default.penrose_pixel' not in sys.modules:
    sys.path.insert(0,str(Path(__file__).parent))
    import penrose_pixel
    penrose_pixel.register()
p=bpy.context.scene.penrose_pixel
tips=[x.description for x in p.bl_rna.properties if x.identifier in type(p).__annotations__ and not x.is_hidden]
tips += [op.get_rna_type().description for op in (bpy.ops.penrose.preview,bpy.ops.penrose.reference,bpy.ops.penrose.render_pixel,bpy.ops.penrose.sequence,bpy.ops.penrose.look,bpy.ops.penrose.iso)]
print('Tooltip count',len(tips),'enabled',bpy.context.preferences.view.show_tooltips)
assert len(set(tips))==len(tips)==62 and all(any('\u4e00'<=c<='\u9fff' for c in t) for t in tips)
print('PASS 62')
