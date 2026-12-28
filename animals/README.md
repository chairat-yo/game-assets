# Elephant and buffalo: game assets

A Thai (Asian) elephant bull and a Thai swamp buffalo bull, each in two styles: realistic, and cel-shaded cartoon.
Rigged, animated, three levels of detail, ready for Unity, Godot, Blender and the web.

![The four animals](renders/lineup.jpg)

| | | | |
|---|---|---|---|
| ![Elephant walking](renders/walk_elephant.webp) | ![Buffalo walking](renders/walk_buffalo.webp) | ![Cartoon elephant walking](renders/walk_elephant_toon.webp) | ![Cartoon buffalo walking](renders/walk_buffalo_toon.webp) |

More pictures are in [renders](renders).

## Look at them

Double-click `start_viewer.cmd` (needs Python 3). It serves this folder to your own computer only and opens
`http://127.0.0.1:8142/viewer/index.html`. Drag to orbit, scroll to zoom. **Walk it yourself** lets you steer the animal
with W A S D, Shift, Space, F and E. If the port is taken, run `python viewer/serve.py 8143`.

## What is here

```
elephant/  buffalo/  elephant_toon/  buffalo_toon/
    <name>_LOD0.glb  _LOD1.glb  _LOD2.glb   self-contained: mesh, skeleton, all clips, textures
    <name>.fbx                              all three levels and all clips in one file, for Unity
    <name>.blend                            the same, for Blender 5
    textures/                               the full-size maps
    info.json                               sizes, triangles, clips, speeds, sockets
engines/unity/       URP shaders and an importer that sets everything up
engines/godot/       cel shader and outline shader for Godot 4
viewer/              three.js viewer; toon.js is the cel shader, ready to copy
renders/             pictures: the realistic ones are path traced in Blender, the cartoons come straight from the viewer
source/              the Python and Rust code that made all of it
manifest.json        every info.json in one file
```

Units are metres, forward is +Z and up is +Y in the GLB files. The feet stand on the ground at the origin.

| | Triangles LOD0 / 1 / 2 | Bones | Height x length | Textures | LOD0 file |
|---|---|---|---|---|---|
| **Elephant**, realistic (`elephant`) | 79,488 / 18,776 / 4,594 | 63 | 2.85 x 3.90 m | 2 x 4K + hair | 26 MB |
| **Buffalo**, realistic (`buffalo`) | 122,878 / 18,840 / 4,500 | 51 | 1.63 x 2.42 m | 2 x 4K + hair | 38 MB |
| **Elephant (cartoon)**, cel-shaded (`elephant_toon`) | 140,510 / 28,310 / 8,492 | 63 | 1.78 x 2.29 m | 1 x 2K | 8 MB |
| **Buffalo (cartoon)**, cel-shaded (`buffalo_toon`) | 125,118 / 25,382 / 7,613 | 51 | 1.54 x 1.91 m | 1 x 2K | 7 MB |

The cartoon counts include the outline, which is about half of them.

Textures: base colour, normal (OpenGL, +Y) and ORM (red occlusion, green roughness, blue metal).
The realistic animals have a head sheet, a body sheet and a hair sheet. The cartoons have one sheet and no hair cards.

## Clips

30 frames per second, no root motion: move the animal yourself at the speed below and the feet stay planted.

| | elephant | buffalo | elephant_toon | buffalo_toon |
|---|---|---|---|---|
| Idle | 8 s | 8 s | 8 s | 8 s |
| Walk | 1.7 s at 1.04 m/s | 1.3 s at 0.98 m/s | 1.1 s at 0.67 m/s | 0.93 s at 0.82 m/s |
| Run | 0.93 s at 3.02 m/s | 0.57 s at 4.07 m/s | 0.67 s at 1.88 m/s | 0.5 s at 2.74 m/s |
| Eat | 6 s | - | 6 s | - |
| Graze | - | 6 s | - | 6 s |
| Trumpet | 3 s | - | 3 s | - |
| Bellow | - | 3 s | - | 3 s |
| Attack | 1.7 s | 1.3 s | 1.7 s | 1.3 s |
| Hit | 0.93 s | 0.73 s | 0.93 s | 0.73 s |
| Death | 3.6 s | 3.6 s | 3.6 s | 3.6 s |

`Idle`, `Walk`, `Run`, `Eat`/`Graze` loop. `Trumpet`/`Bellow`, `Attack` and `Hit` start and end in the standing pose. `Death` stays on its last frame.

**Sockets** (empty bones to attach things to): `Socket_Seat` for a rider or howdah, `Socket_Mouth`, and `Socket_TrunkTip` on the elephants.
**Face**: `Jaw`, `Eye_L/R`, `LidUp_L/R`, `LidLow_L/R`, `Ear1-3_L/R` are ordinary bones; blinks are already in the clips.

## Unity (6, URP 17)

1. Copy `engines/unity` into `Assets`, let it compile.
2. Copy an animal's folder (the `.fbx` with its `textures` folder) into `Assets`.

The importer gives the materials their shaders, marks the normal and data maps, names the clips and sets the loops.
The three levels come in as one LOD Group. Built-in and HDRP projects need their own materials.

## Godot 4

Drop the GLB files in. For the cartoons put `animal_toon.gdshader` on the *Body* surface with the `_BC` and `_ORM` maps,
and `animal_toon_outline.gdshader` on the *Outline* surface.

## The cel look

The outline is geometry inside the model (material `..._Outline`): a slightly larger shell, turned inside out. It works in any engine
without post-processing. To drop it, hide or delete that material slot. It is thinner round the eyes and mouth and inside folds.

## Good to know, and what is still weak

- **Unity:** the shaders were compiled for every pass and variant, but the importer has not been run inside the Unity Editor. Try one animal first.
- **Fur and hair are cards.** Seen from a hand's width away you can tell. The buffalo's coat is mostly painted, with cards only for the forelock, ears, chin, lashes and tail.
- **No muscle or fat simulation.** Skin slides and folds through the skeleton and its weights only; at the end of `Death` the belly does not spread on the ground.
- **The feet follow flat ground.** On slopes you need your engine's own foot placement.
- **The cartoons take no cast shadows on their bodies**, by choice: a moving ear would throw hard jagged shapes on the face. Set `_Cast` (Unity) or `cast_shadows` (Godot) to 1 to turn them on. They still cast shadows on the ground.
- **One bull of each.** There is no cow, calf or colour variant.

## Rebuild

`source/` makes everything from code: anatomy as signed distance shapes, a hand-laid quad cage, relief, painting, skeleton, clips, exports.
It needs Blender 5.3, Rust (for `kern`) and Python with Pillow. See `source/README.md`.

## Licence

Made from scratch for this project, with no downloaded models, scans or textures. Photographs were used only to look at.
The terms of use are those of the whole repository: see [LICENSE](../LICENSE).
three.js in `viewer/lib` is under the MIT licence (`viewer/lib/THREE-LICENSE`).
