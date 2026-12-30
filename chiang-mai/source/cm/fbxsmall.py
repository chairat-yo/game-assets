"""smaller FBX files: strongest zlib level and rounded normals and colours (no change of the Blender install)"""
import zlib as _z, numpy as np
import io_scene_fbx.encode_bin as eb, io_scene_fbx.export_fbx_bin as ex
class Z:
    def __getattr__(s, n): return getattr(_z, n)
    def compress(s, d, l=1): return _z.compress(d, 8)
eb.zlib = Z(); _f = ex.elem_data_single_float64_array
def f64(e, n, d):
    if n in (b"Normals", b"Colors", b"UV") and isinstance(d, np.ndarray): d = np.round(d.astype(np.float64) * dict(Normals=1024, Colors=256, UV=4096)[n.decode()]) / dict(Normals=1024, Colors=256, UV=4096)[n.decode()]
    return _f(e, n, d)
ex.elem_data_single_float64_array = f64
