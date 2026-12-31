# เชียงใหม่ · Chiang Mai game kit

One city, three moods. 326 models of Chiang Mai, each made three times: **normal**, **horror** and **stylish**. Built for Unreal Engine 5, with files for any other engine too.

![Tha Phae Gate in the three moods](renders/moods.jpg)

| Normal | Horror | Stylish |
|---|---|---|
| A clear day in the cool season (December to January), as you would see it: morning light on Tha Phae Gate, rice at harvest time, Doi Suthep behind the campus lake | The same streets years after everybody left: green has taken over, the power is off, and one warm light still burns | "Khom Wiang, the Lantern City": the same map with completely different buildings, grown from petals, lanterns and ribbons |

All models with Thai names, sizes and triangle counts: [MODELS.md](MODELS.md). Bigger pictures: [renders](renders).

## Places

| | |
|---|---|
| Mae Kampong · แม่กำปอง | Wat Umong · วัดอุโมงค์ |
| Mon Jam · ม่อนแจ่ม | Kad Suan Kaew · กาดสวนแก้ว |
| Chiang Mai University · มหาวิทยาลัยเชียงใหม่ | Suan Dok Hospital · โรงพยาบาลสวนดอก |
| Kad Luang (Warorot) · กาดหลวง | San Pa Khoi market · กาดสันป่าข่อย |
| Yang-tree road to Lamphun · เส้นต้นยาง | Tha Phae Gate, city wall, bastions, moat |
| Wat Chedi Luang, Phra Singh, Phan Tao, Chiang Man, Lok Moli, Suan Dok, Chet Yot, Sri Suphan, Ku Tao, Ton Kwen | Doi Suthep with its naga stairs and golden terrace, Doi Inthanon, Wiang Kum Kam |
| Old town streets, Three Kings Square, Nimman | Ping river, its bridges, the rice country |

All sixteen places in the three moods:

![Sixteen places of Chiang Mai, each normal, horror and stylish](renders/places.jpg)

The full-size pictures are in [renders/places](renders/places).

Plus teak houses, vehicles, street furniture, market goods, festival pieces, trees, plants, rocks, roads, pavements, water and ground tiles.

## Look around

The viewer shows every model in the browser, alone or in all three moods side by side. It needs a local web server because browsers block file loading from disk:

```
cd chiang-mai
python -m http.server 8000
```

Then open <http://localhost:8000/viewer/>. Drag to turn, scroll to zoom, ← → for the next model, 1 2 3 4 for the mood.

## Folders

| Folder | Contents |
|---|---|
| `fbx/<style>` | `SM_CM_<name>_<N\|H\|S>.fbx` for Unreal: three levels of detail in one LOD group, `UCX_` collision boxes, centimetres, Z up. `..._Clear.fbx` holds the see-through parts (glass, water) of the same model |
| `glb/<style>` | the middle level of detail as glTF for the web and other engines, metres, Y up. The textures are shared files in `textures/web` |
| `textures/<style>` | full-size sets, up to 2048 px: `T_CM_<N\|H\|S>_<Material>_<BC\|N\|ORM>` (colour, DirectX normal, occlusion + roughness + metal) |
| `textures/web` | small copies with OpenGL normals, used by the GLB files |
| `godot` | a small add-on that lets Godot 4 open the GLB files |
| `unreal` | `import_chiangmai.py` brings everything into Unreal: textures, six master materials, instances, meshes with LODs, collision and Nanite |
| `renders` | the finished places and one small picture per model |
| `viewer`, `catalog.json` | the browser viewer and its data |
| `source` | the Python and Blender 5.3 scripts that make all of it. Nothing was downloaded: every shape and every texture is code |

## Unreal Engine 5

1. Turn on the plugins *Python Editor Script Plugin* and *Editor Scripting Utilities*.
2. Choose **Tools > Execute Python Script** and pick `unreal/import_chiangmai.py`. The notes at the top of the file show how to import only one style or a few models.
3. Meshes and materials connect by name. Styles share pivots and, except where a stylish building needs more room, footprints, so you can swap `_N`, `_H` and `_S` in a finished level.

The script was written against the Unreal Python documentation but **has not been run inside Unreal yet**, because Unreal is not installed on the computer that made the kit. If something stops, the FBX files also import by hand: tick *Import Mesh LODs* and leave *Auto Generate Collision* off.

The vertex colours belong to the look: alpha is baked occlusion, RGB tints the texture. Tints go up to 2, so the FBX files carry them as `sqrt(tint / 2)`; in your own material use `tint = 2 * rgb * rgb`, then multiply it with the base colour. The import script does this for Unreal. The GLB files hold the plain tint.

Modular pieces (walls, moat, roads, pavements) sit on a 4 m grid, ground tiles on 16 m.

## Godot 4

The GLB files store positions as whole numbers (`KHR_mesh_quantization`) to stay small. Godot cannot open such files by itself, so the kit has an add-on for it. Tested with Godot 4.7.

1. Copy `godot/addons` into your project folder.
2. Turn on *Chiang Mai kit* under **Project > Project Settings > Plugins**.
3. Copy the models you want from `glb/<style>` and their textures from `textures/web/<style>`. Keep these two folder paths in your project (`res://glb/normal/...`, `res://textures/web/normal/...`), because the models look for their textures there.

Models that were in the project before the add-on was on need one right click > **Reimport**. Every model arrives in metres with scale 1, and the vertex colours (tint and baked shade) are switched on in its materials. The GLB files have no collision shapes: add them in Godot, or take the `UCX_` boxes from the FBX files.

If a large scene stops with a Vulkan driver error, choose Direct3D 12 under **Project Settings > Rendering > Rendering Device > Driver**. That was needed on a Snapdragon computer.

## Respect

Most landmarks here are places of worship. The kit has no Buddha images: altars and niches are empty or hold flowers. The horror versions show age and absence only; nothing sacred is smashed, and the Three Kings stay dignified in every mood. Please keep it that way in your game.

## Accuracy

Shapes are modelled by eye from public photographs and descriptions, with published measurements where they exist. Sizes are good to about 10 %. The kit is not a survey, and the signs on shops are invented.

Kad Suan Kaew is shown as it was before it closed in 2022; the horror version shows it empty. The scene at Mon Jam is a free composition of the terraces, tents and huts there, not a map of one farm.

## Licence

[CC BY 4.0](../LICENSE). Credit example: "Chiang Mai game kit" by chairat-yo (https://github.com/chairat-yo/game-assets), licensed under CC BY 4.0.
