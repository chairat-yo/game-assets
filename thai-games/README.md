# การละเล่นไทย · Thai Traditional Games, cel-shaded 3D asset pack

96 Thai traditional games (การละเล่นไทย), each one built as a small animated 3D set with the right toys, players and moves.

![Village yard](renders/hero/village.webp)

| | |
|---|---|
| **96 game sets** | posed, animated, seamless loops |
| **270 props and scenery pieces** | toys, boards, boats, kites, houses, temple, trees, water, bases |
| **9 kids** | จุก แกละ โก๊ะ เปีย มะลิ แก้ว ทอง สุดา ไอชา: 28 bones, 8 face shapes, 47 looping moves each |
| **Files** | glTF binary (`.glb`), Y-up, 1 unit = 1 metre, cartoon outline included in every file |

All games at a glance: [`renders/overview`](renders/overview). Full list with Thai names, English names and how to play: [GAMES.md](GAMES.md).

## See it move

| งานแข่งเรือยาว | ยามเย็นริมคลอง |
|---|---|
| ![Long-boat festival](renders/loops/river.webp) | ![Evening by the canal](renders/loops/evening.webp) |
| **ลานบ้านยามบ่าย** | **ทุ่งว่าวหน้าหนาว** |
| ![Village yard](renders/loops/village.webp) | ![Kite season](renders/loops/kites.webp) |

More loops, as endless `.webp` and as `.mp4`: [`renders/loops`](renders/loops).

The viewer plays every set, kid and prop in the browser. It needs a local web server because browsers block file loading from disk:

```
cd thai-games
python -m http.server 8000
```

Then open <http://localhost:8000/viewer/>. Drag to turn, scroll to zoom, space to pause, ← → for the next game.

## What is in the folders

| Folder | Contents |
|---|---|
| `glb/props`, `glb/environment`, `glb/bases` | one file per piece |
| `glb/kids` | full kids, about 35,000 to 48,000 triangles plus outline |
| `glb/kids_lite` | same rig and moves, 7,000 to 10,000 triangles, for games and phones |
| `glb/sets` | 12 well-known games as one self-contained animated file each |
| `sets` | layout and motion of all 96 games (`.json` + `.bin`), pointing at the shared files above |
| `shaders` | the same toon look for Godot 4 and Unity URP; `viewer/toon.js` is the three.js version |
| `textures` | the 30 hand-tuned tiling textures (512 px): wood, bamboo, thatch, ผ้าขาวม้า, ผ้าตีนจก, batik and more |
| `renders` | hero pictures, loops, overview sheets and thumbnails |
| `catalog.json` | names, sizes, triangle counts, players and props of everything |
| `source` | the Blender 5.3 scripts that model, animate, render and export all of it |

## Using the files

- **Any glTF app**: drop a `.glb` in. Colour is vertex paint times a small texture, so nothing else is needed.
- **Outline**: a separate mesh named `…_outline` with an inside-out shell. Keep back-face culling on. Hide it if you do not want lines.
- **Toon shading**: a plain importer shows normal shading. For the cel look use `viewer/toon.js` (three.js), `shaders/thai_toon.gdshader` (Godot 4) or `shaders/ThaiToonURP.shader` (Unity URP). Each GLB material stores its shadow colour in `extras.toon.shadow`.
- **Godot 4**: copy the two Godot files from `shaders` next to each other in your project. Select the `.glb` files, and in the Import dock switch **Generate LODs** off (it eats paper-thin leaves and petals) and **Ensure Tangents** off (there are no normal maps), set **Import Script** to `thai_toon_import.gd` and reimport. Tested in Godot 4.7, Forward+ and Compatibility. Without the script, Godot leaves the vertex paint off the first surface of each mesh, so hair can turn white.
- **Unity 6 (URP)**: import the `.glb` files with the glTFast package and copy `ThaiToonURP.shader` and `ThaiToon.cs` from `shaders` into your project. Select the objects, then choose **Tools > Thai Games > Use toon shader**. Both files compile against Unity 6000.5 and URP 17.5, but the result has not been looked at inside Unity yet.
- **Kids**: clips are named (`idle`, `walk`, `run`, `ram_wong`, `kick_takraw` …). Face shapes: `blink happy wide squint mouth_open mouth_o grit sad`.
- **Set files**: `sets/<id>.json` lists items; `m` is a fixed transform and `a` an offset into the `.bin` (position 3, quaternion 4, scale 3 as float32 per frame). Kids add `hip`, `rot` (int16 quaternions per bone) and `face` (uint8); an optional `arm` is a constant stretch: scale `arm.L/R` by it and `hand.L/R` by its inverse. `viewer/app.js` shows how to read them in about 30 lines.

## Rebuilding

`source/` drives Blender 5.3 without its window. `python make_textures.py`, then start `server.py` in Blender and send jobs with `run.py`: `build_assets.py`, `build_kids.py`, `export_props.py`, `export_kids.py`, `export_sets.py`, `make_catalog.py`.

Checks: `check_winding.py` finds inside-out faces in the exported files, `check_motion.py` looks for pops, sliding feet and broken loops in every set, `check_reach.py` for hands that miss what they hold, `check_overlap.py` for kids walking through scenery, and `check_clip.py` for shapes cut off by their sampling box.

Pictures: `render_scene.py` and `render_loop.py` render the four big scenes, `sheet_games.py` and `thumbs.py` the stills, and `make_sheets.py` and `make_loops.py` turn them into the files in `renders`.

## Where the games come from

The list was put together from these public pages (games that are only another name for the same play were merged):

- Thairath, การละเล่นไทย: <https://www.thairath.co.th/lifestyle/culture/2238092>
- Thai Junior Encyclopedia, การละเล่นพื้นเมือง: <https://saranukromthai.or.th/oldchild/1134>, <https://www.saranukromthai.or.th/middlechild/730>
- Princess Maha Chakri Sirindhorn Anthropology Centre: <https://db.sac.or.th/thailand-cultural-encyclopedia/subject.php?subject_id=18>, <https://traditional-objects.sac.or.th/th/equipment-detail.php?ob_id=427>
- Wikipedia: <https://en.wikipedia.org/wiki/Thai_traditional_games>, <https://th.wikipedia.org/wiki/การละเล่นพื้นเมือง>
- Openbase, การละเล่นพื้นบ้านภาคกลาง (rules of seven of the games): <http://openbase.in.th/node/10537>
- TCDC library record: <https://library.tcdc.or.th/record/view/b00004997>
- Bang Krabue subdistrict, การละเล่นพื้นบ้าน: <http://www.bangkrabuecity.go.th/>

Not every rule could be checked against a source. Pao ying chup, police and thieves, yok yek, maeng mum and sak sao are staged from common knowledge of how children play them. Rules also change from place to place, so check with a local teacher before using a set for lessons.

Animal contests such as buffalo racing and bullfighting are not in this folder.

## Licence

Models, textures and motion are original and made from code; no scans, downloaded models or traced art. They share the licence of the repository, [CC BY 4.0](../LICENSE). `viewer/vendor` holds three.js under its own MIT licence (included).
