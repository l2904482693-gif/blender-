# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a frame-local world-space acceleration structure for repeated queries."""
def build(scene, fallback):
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    import numpy as np

    dg=bpy.context.evaluated_depsgraph_get()
    cam=scene.camera.evaluated_get(dg)
    if cam.data.type not in {'PERSP','ORTHO'}:
        return fallback
    meshes=[]
    budget=0
    for item in dg.object_instances:
        ob=item.object
        if item.is_instance or ob.type in {'FONT','CURVE','META','SURFACE','VOLUME','CURVES','POINTCLOUD'}:
            return fallback
        if ob.type!='MESH': continue
        if ob.hide_render or not item.show_self:
            return fallback
        mesh=ob.data
        budget+=len(mesh.vertices)+len(mesh.loops)
        if budget>1800000: return fallback
        meshes.append((mesh,item.matrix_world.copy()))
    if not meshes: return fallback
    vertices=[]
    triangles=[]
    mapping=[]
    for i,(mesh,matrix) in enumerate(meshes,1):
        start=len(vertices)
        vertices.extend(matrix@v.co for v in mesh.vertices)
        mesh.calc_loop_triangles()
        for tri in mesh.loop_triangles:
            triangles.append(tuple(start+n for n in tri.vertices))
            mapping.append((i,tri.material_index))
    if not triangles: return fallback
    tree=BVHTree.FromPolygons(vertices,triangles,all_triangles=True)
    mat=cam.matrix_world.normalized()
    corners=cam.data.view_frame(scene=scene)
    left,right=min(v.x for v in corners),max(v.x for v in corners)
    bottom,top=min(v.y for v in corners),max(v.y for v in corners)
    axis=-mat.col[2].xyz
    ortho=cam.data.type=='ORTHO'
    z=0 if ortho else corners[0].z
    rotation=mat.to_3x3()
    origin=mat.translation
    def cast(scene,mask,material):
        h,w=mask.shape
        for y,x in zip(*np.nonzero(mask)):
            local=Vector((left+(x+.5)*(right-left)/w,bottom+(y+.5)*(top-bottom)/h,z))
            if ortho:
                point,_,idx,_=tree.ray_cast(mat@local,axis)
            else:
                point,_,idx,_=tree.ray_cast(origin,(rotation@local).normalized())
            if idx is not None:
                oid,slot=mapping[idx]
                yield y,x,(point-origin).dot(axis),oid,slot,False
    return cast
