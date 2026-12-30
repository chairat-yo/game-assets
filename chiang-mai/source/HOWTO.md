# Adding assets to the Chiang Mai set

Read `DESIGN.md` first (styles, respect rule, places). Everything is built by numpy code: no downloaded models or pictures.

## Files
- `cm/geo.py` mesh toolkit (`Part`, `box, prism, sweep, loft, lathe, tube, beam, grid, arr, join, catmull, vnoise ...`)
- `cm/kit.py` building parts (`bricks, tiles, roof, gable, window, door, stairs, planks, column, base, naga, leaf, horn ...`), `cm/sdf.py` soft shapes from distance functions (animals, roots, stucco)
- `cm/style.py` style object `st`: `st.k` in N H S, `st.pick(N, H, S)`, `st.bev` (bevel factor), `st.orn` (ornament size), `st.sag`, `st.lose`, `st.tints(n)`, `st.rng`, `st.lod` 0 1 2, `st.n(segments)`
- `cm/a_<module>.py` assets: `@asset('Songthaew', 'Vehicles', 'รถแดง') def f(st): return Part`. Loaded automatically. One module per worker: edit only your own.
- `cm/tex.py` materials; new ones go in your own `cm/t_<module>.py`: `from .tex import *` plus the names you need, `@mk('name', tile_metres, resolution_factor, mask=False)`, returns height (m), colour (sRGB 0..1, R x R x 3), roughness, metal, and for `mask=True` alpha as 5th value (a sheet with uv 0..1, for leaves and signs, tile 1.0). `C.st` is the style, `pick(N=, H=, S=)` chooses.
- Existing materials: brick brickwall plaster limewash stone rooftile tilefar teak teakdark lacquer gilt kanok silver mosaic concrete paint metal steel asphalt paver ground grass bark rock thatch bamboo weave cloth paper plastic rubber glass water soil. Lamps: glow glowcold glowred glowwhite. `paint`, `cloth`, `paper`, `plastic`, `limewash`, `plaster` are pale on purpose: colour them with `.tint((r, g, b))` or `.tint('#aabbcc')`.

`work/` holds previews, logs and small helpers. It is made on the fly and is not part of the repository.

## Conventions
Metres, Z up, front faces -Y, ground at z = 0, centred in x and y. `p.uv` is in metres (the texture tile size is applied later); u runs along the grain.
Random numbers only from `np.random.default_rng(seed)` or `st.rng`, so that builds repeat. Vertex tint `.tint()` multiplies the colour: vary it per plank, leaf, tile, so that nothing looks copied.
Bevel every edge a player can come near (`b` argument). No floating or crossing parts, no faces in the same plane, no holes seen from outside. Undersides and insides that can be seen need faces.

## Three styles, not three colours
N: true size and proportion, light wear. H: abandoned for years: sag, lost pieces, tilt, growth, dirt, dead lamps with one still lit; no gore. S: designer version: chunkier, 20 to 35 % thicker small parts, rounder bevels, simpler rhythm, bigger curves, clear colour blocks (coral, plum, cream, bright gold, teal accent).
Use `st.pick` on shape numbers, not only on tints.

## Triangle budgets (LOD0)
landmark 150k to 320k, building 40k to 120k, vehicle 40k to 90k, big tree 40k to 90k, street furniture 3k to 20k, small prop 0.5k to 6k, S about half of N. For lower levels the exporter calls the builder again with `st.lod` 1 and 2 (skip studs, use `st.n()`), then thins it to 22 % and 5 %.

## Commands (Git Bash, from `source/`)
- `./py.sh -m cm.assets NHS Name[,Name]` builds and prints triangles, size, lowest point, bad numbers, zero-area faces. Seconds. Run it after every change.
- `./py.sh -m cm.tex N name size=512 out=work/tex/N` makes one material in preview size (also H, S). Previews read `work/tex/<style>`.
- `./py.sh -m cm.sheet tex work/tex/N N work/m_N.jpg name name` lit material swatches.
- `T=3 ./views.sh myprefix.jpg 3 640 "N Name az=30 el=12" "H Name az=30" "S Name az=30"` parallel preview renders on one sheet `work/myprefix.jpg`; look at it with Read. More options: `zoom=1.4`, `at=x,y,z dist=3 lens=50` for close-ups, `ground=grass|paver|asphalt|none`, `sun=az,el`, `gap=`; several assets side by side: `"N A,B,C az=20"`.
The PC is shared: `blender.sh` lets at most 3 previews run at a time and waits for free memory. Never start Blender another way, never more than 3 views per call, and never stop processes you did not start. Prefix your output files with your module name.

## Rebuilt from photos: rules that came out of the reviews
- `cm/b_<module>.py` holds the models rebuilt from photos. They replace the first drafts of the same name in `cm/a_*.py` for N and H; S lives in `cm/s_*.py` and `cm/neo.py`.
- `python work/run.py work/sheets_x.txt [sheet]` draws comparison sheets, photo beside model. One view per line: `N Asset az=.. el=.. at=x,y,z dist=.. lens=.. ground=grass | photo | x0,y0,x1,y1`; `== name` starts a sheet. The drawing itself is done by the permanent render program `./srv.sh` (stop it with `touch work/srv/stop`).
- `assets.build()` finishes every N and H model: `upright()` turns the texture so that rain streaks run down and brick courses lie level, `level()` gives flat tops a material without streaks (`slab`, `limeflat`; ratios in `data/flat.json`, made by `./py.sh work/flat.py`).
- Weathering never changes material along polygon edges: paint it into the texture or the vertex colour.
- Cut-out sheets have hard edges. Soft things (foam, mist, leaves far away) need very fine grain, not larger sheets.
- Leaves: broken crown outline with sky showing through, dark inside, light through the leaf no more than .17.

## Checks before export
- `./py.sh backface.py NH` share of faces seen from behind (goal below .3 %), `./py.sh inward.py` parts turned inside out, `./py.sh streak.py N all` streaks that run sideways, `./py.sh dims.py` real sizes.
- `./py.sh work/needtex.py i n` missing preview textures; `./py.sh usefin.py part i n`, then `join n`, collects the materials for the final textures; `./py.sh finaltex.py N i/n` bakes them.

## How to work
Study what the real thing looks like, list the 5 features that make it recognisable, build, render, zoom in, fix the worst thing, look again. At least three look-and-fix rounds per asset family, close-ups included. A professional game artist will judge it.

## Places, moving pictures and export
- `./scene.sh NHS thaphae work/sc/thaphae_@.png w=960 h=540` renders a whole place (layouts in `cm/places.py`). One Blender at a time uses the graphics chip; `PRI=0` puts a job first. Previews use the small textures in `work/tex` until the file `../textures/.final` exists.
- `SCRIPT=loop.py ./scene.sh N thaphae work/lp/thaphae_@ n=192 f0=0 f1=192` renders the frames of a seamless camera move; frames that exist are skipped.
- `SCRIPT=tiles2.py ./scene.sh out.png S Pavement_Straight 4 3` lays four tiles together to look for seams.
- `./thumbs.sh S` small pictures for the viewer. `./blender.sh export.py S all fbx=1 glb=1` FBX and GLB files. `python webtex.py` web copies of the textures. `./py.sh mkmat.py` material table for Unreal. `./py.sh catalog.py` viewer list and MODELS.md.
- Full-size textures: `./py.sh -m cm.tex N brick size=2048 out=../textures/normal`.
