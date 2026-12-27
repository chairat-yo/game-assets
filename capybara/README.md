# Capybaras

Three rigged, animated cartoon capybaras for games: an adult, a pup and a chonk.

![The three capybaras](previews/capybaras.png)

| Character | File name | Height | LOD0 / LOD1 / LOD2 triangles |
|---|---|---|---|
| Adult | `capy_adult` | 0.87 m | 17,822 / 4,724 / 1,124 |
| Pup | `capy_pup` | 0.58 m | 15,962 / 4,364 / 1,122 |
| Chonk | `capy_chonk` | 1.00 m | 19,832 / 4,824 / 1,124 |

![The adult walking](previews/walk.gif) ![The happy pup](previews/happy.gif)

## What is in the folder

| Folder | Contents |
|---|---|
| `models/glb` | Game-ready GLB. `capy_adult.glb` is LOD0 with all clips; `_LOD1` and `_LOD2` are the lighter meshes |
| `models/fbx` | The same models as FBX, for Unity and Unreal |
| `textures` | 2048 px maps for each character: base color, normal, ORM |
| `source/blend` | Blender 5.3 files with the full control rig |
| `source/scripts` | The Python scripts that build everything |

Units are metres. In the GLB files, +Y is up and the character faces +Z.

## Animations

All clips run at 30 fps and are in the LOD0 file. The clips move in place (no root motion).

| Loops | Play once |
|---|---|
| Idle, LookAround, Walk, Trot, Run, SitIdle, Sleep, Eat, Happy, Swim, Soak | Jump, SitDown, StandUp, Yawn, Startled |

To sit: play SitDown, loop SitIdle, then play StandUp.

Move the character at these speeds and the feet will not slide:

| | Walk | Trot | Run |
|---|---|---|---|
| Adult | 0.29 m/s | 0.77 m/s | 1.06 m/s |
| Pup | 0.17 m/s | 0.45 m/s | 0.62 m/s |
| Chonk | 0.34 m/s | 0.88 m/s | 1.22 m/s |

## Skeleton

- All characters and LODs share the same 37 bones, with at most 4 influences per vertex.
- Three of the bones are sockets for props: `socket_head`, `socket_back` and `socket_mouth`.
- Every LOD has the same 12 face shapes: `blink_L`, `blink_R`, `happy_L`, `happy_R`, `wide_eyes`, `smile`, `frown`, `mouth_o`, `lips_part`, `puff`, `brow_up`, `brow_down`.
- The mesh node has the same name in every LOD file (`capy_adult_mesh`, for example), so the LOD0 clips also drive the LOD1 and LOD2 meshes.

## Materials

GLB files carry their own textures: 2048 px for LOD0, 1024 px for LOD1 and 512 px for LOD2.

FBX cannot describe the ORM map, so connect it by hand once per character:

| ORM channel | Meaning | Unity (URP / HDRP) | Unreal |
|---|---|---|---|
| R | Ambient occlusion | Occlusion | Ambient Occlusion |
| G | Roughness | Smoothness = 1 − G | Roughness |
| B | Metallic (always 0) | Metallic | Metallic |

- Keep backface culling on (one-sided material). The fur is made of single-sided strands, and their undersides show as a dark fringe if the material is two-sided.
- Import the ORM and normal maps as linear data (sRGB off).
- Normal maps use the OpenGL convention (Y up). Unity reads them as they are. In Unreal, turn on **Flip Green Channel**.
- The FBX importer may add an empty `capy_adult_rig` node above `root`. It holds no animation.

All three characters use the same UV layout, so you can swap their textures.

## Control rig (Blender)

- Pose with the `CTRL_` bones. `CTRL_root` moves the whole character and `CTRL_cog` moves the body.
- `CTRL_root` has an IK/FK switch for each leg. There is no automatic IK/FK snapping.
- `CTRL_head` has a slider for each face shape.
- Bones starting with `ORG_` or `IK_` are the mechanism. Leave them alone.

## Rebuild

With Blender 5.3, run these for each character, in this order:

```
blender -b --factory-startup -P source/scripts/build.py  -- capy_adult
blender -b --factory-startup -P source/scripts/anim.py   -- capy_adult
blender -b --factory-startup -P source/scripts/export.py -- capy_adult
```

- `build.py` makes the mesh, textures and rig. It stops with an error if a face is folded over or a nostril is stretched. Set `TEX=1024` for smaller textures.
- `anim.py` makes the clips and checks every frame. It stops with an error if a leg comes apart, a foot sinks into the floor, a knee snaps or the jump has no push-off.
- `export.py` writes the GLB and FBX files.

## How it was made

The models, textures, rigs and clips were made with Claude Code using Blender scripts. Three AI reviewers (character art, rigging and animation, game tech art) checked them over several rounds. The files were tested by re-importing them into Blender, not inside Unity, Unreal or Godot.

## Licence

These assets are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). You may use, change and share them, also in commercial games, if you give credit, link to the licence and say if you made changes. The full text is in [LICENSE](../LICENSE).

Example credit:

> "Capybaras" by chairat-yo (https://github.com/chairat-yo/game-assets), licensed under CC BY 4.0
