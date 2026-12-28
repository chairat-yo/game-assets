# Dogs and cats: game assets

404 dog breeds and 106 cat breeds, each in two styles: realistic, and cel-shaded cartoon. That is 1,020 models.
Every one is rigged and has 40 behaviours, from walking and running to playing, begging, stretching, grooming and falling asleep.
Most are shared; some belong to dogs only (a play bow, giving a paw) or to cats only (kneading, stalking, grooming).

![Popular breeds in both styles](renders/lineup.jpg)

| | | | |
|---|---|---|---|
| ![Labrador running](renders/run_labrador.webp) | ![Cat walking](renders/walk_shorthair.webp) | ![Cartoon Shiba playing](renders/play_shiba_toon.webp) | ![Cartoon cat grooming](renders/groom_siamese_toon.webp) |

All breeds with their names:

| | Realistic | Cartoon |
|---|---|---|
| Cats | [all 106](renders/cats_realistic.jpg) | [all 106](renders/cats_cartoon.jpg) |
| Dogs, Affenpinscher to Chinese Crested Dog | [sheet 1](renders/dogs_realistic_1.jpg) | [sheet 1](renders/dogs_cartoon_1.jpg) |
| Dogs, Chinook to Jack Russell Terrier | [sheet 2](renders/dogs_realistic_2.jpg) | [sheet 2](renders/dogs_cartoon_2.jpg) |
| Dogs, Jamthund to Rhodesian Ridgeback | [sheet 3](renders/dogs_realistic_3.jpg) | [sheet 3](renders/dogs_cartoon_3.jpg) |
| Dogs, Romanian Carpathian Shepherd Dog to Yorkshire Terrier | [sheet 4](renders/dogs_realistic_4.jpg) | [sheet 4](renders/dogs_cartoon_4.jpg) |

The list with heights and links to the files: [BREEDS.md](BREEDS.md).

## Look at them

Double-click `start_viewer.cmd` (needs Python 3). It serves this folder to your own computer only and opens
`http://127.0.0.1:8144/viewer/index.html`. Search a breed, switch the style, play every behaviour, or press **Walk it yourself**.

## What is here

```
models/dogs/realistic/<breed>.glb     models/dogs/cartoon/<breed>.glb
models/cats/realistic/<breed>.glb     models/cats/cartoon/<breed>.glb
                    one self-contained file per model: mesh, two levels of detail, skeleton, all clips, textures
manifest.json       sizes, triangles, clip lengths, speeds
engines/unity/      cel shaders (URP) and a script that puts them on a cartoon
engines/godot/      cel shaders and an import script for Godot 4
viewer/             three.js viewer; toon.js is the cel shader, ready to copy
renders/            pictures
source/             the Python and Rust code that made all of it, and to_fbx.py for FBX files
```

Units are metres, forward is +Z and up is +Y. The feet stand on the ground at the origin. The height of a model is the height of the
breed at the withers, measured without the coat.

| | Triangles LOD0 | Triangles LOD1 | Bones | Textures | File |
|---|---|---|---|---|---|
| Realistic | 26 to 63 thousand | 8 to 26 thousand | 44 | 2K colour, 1K normal, 512 roughness, 512 hair | 1.8 to 4.2 MB |
| Cartoon | 51 to 63 thousand | 14 to 22 thousand | 44 | 1K colour | 2.4 to 2.9 MB |

The cartoon counts include the outline, which is about half of them. Long and curly coats have the most triangles, because their hair is made of cards.

## Behaviours

No root motion: move the animal yourself at the speed below and the feet stay planted. Speeds are in shoulder heights per second, so
multiply by the height of the breed. The exact speed in m/s is in each file (`extras.speed` of the animation) and follows the length of the legs.

| Clip | Who | Loops | Seconds (dog / cat) | Speed (dog / cat) |
|---|---|---|---|---|
| `Idle` | both | yes | 6.0 |  |
| `Walk` | both | yes | 0.8 | 1.3 / 1.2 |
| `Trot` | both | yes | 0.5 / 0.4 | 3.5 / 3.3 |
| `Run` | both | yes | 0.4 | 8.5 / 8.0 |
| `SitDown` | both |  | 1.1 |  |
| `Sit` | both | yes | 4.0 |  |
| `LieDown` | both |  | 1.7 |  |
| `Lie` | both | yes | 5.0 |  |
| `Bark` | dogs |  | 1.5 |  |
| `Eat` | both | yes | 2.4 |  |
| `PlayBow` | dogs |  | 2.6 |  |
| `Happy` | dogs | yes | 1.6 |  |
| `WalkBack` | both | yes | 1.1 | -0.9 |
| `TurnLeft` | both | yes | 1.1 / 0.9 |  |
| `TurnRight` | both | yes | 1.1 / 0.9 |  |
| `Jump` | both |  | 1.2 |  |
| `Swim` | both | yes | 0.9 / 0.8 |  |
| `StandUp` | both |  | 1.0 |  |
| `GetUp` | both |  | 1.4 |  |
| `FallAsleep` | both |  | 2.4 |  |
| `Sleep` | both | yes | 5.0 |  |
| `WakeUp` | both |  | 1.9 |  |
| `Drink` | both | yes | 2.4 |  |
| `Sniff` | both | yes | 3.6 |  |
| `Scratch` | both |  | 3.0 |  |
| `Shake` | both |  | 1.7 |  |
| `Yawn` | both |  | 2.2 |  |
| `RollOver` | both |  | 3.6 |  |
| `BellyUp` | both | yes | 3.0 |  |
| `Dig` | both | yes | 0.5 |  |
| `Cower` | both | yes | 2.4 |  |
| `Hurt` | both |  | 0.7 |  |
| `Die` | both |  | 1.7 |  |
| `Growl` | dogs | yes | 2.4 |  |
| `Howl` | dogs |  | 3.4 |  |
| `GivePaw` | dogs |  | 2.4 |  |
| `Beg` | dogs | yes | 2.4 |  |
| `Point` | dogs | yes | 4.0 |  |
| `PickUp` | dogs |  | 1.7 |  |
| `Greet` | dogs |  | 2.4 |  |
| `Meow` | cats |  | 1.3 |  |
| `Stretch` | cats |  | 3.0 |  |
| `TailUp` | cats | yes | 2.4 |  |
| `Hiss` | cats |  | 2.0 |  |
| `Groom` | cats | yes | 4.0 |  |
| `Knead` | cats | yes | 1.5 |  |
| `Stalk` | cats | yes | 1.4 | 0.7 |
| `Pounce` | cats |  | 1.8 |  |
| `Swipe` | cats |  | 1.2 |  |
| `ScratchPost` | cats | yes | 0.9 |  |

All dogs share one skeleton and mesh layout, and so do all cats; the bones have the same names in both, so your code needs only one set of names.
`Jaw`, `Tongue1/2`, `Eye_L/R`, `LidUp_L/R`, `LidLow_L/R` and `Ear1/2_L/R` are ordinary bones; blinks are already in the clips.

## Unity

Import the GLB with [glTFast](https://docs.unity3d.com/Packages/com.unity.cloud.gltfast@latest). For the cartoons copy `engines/unity` into `Assets` and put `PetCel` on the model: it swaps in the
two URP shaders. Set the resting and walking clips to loop. For FBX files with both levels of detail run `source/to_fbx.py` (see `source/README.md`).

## Godot 4

Copy `engines/godot` into the project, drop the GLB files in and choose `pet_import.gd` as their import script. It makes the right clips loop
and gives the cartoons their shaders.

## Levels of detail

The second level is stored with the glTF extension `MSFT_lod` as a second mesh node (`<breed>_LOD1`) on the same skeleton. Many importers ignore
the extension and show only LOD0. `to_fbx.py` writes both as a normal `_LOD0` / `_LOD1` pair.

## The cel look

The outline is geometry inside the model (material `..._Outline`): a slightly larger shell, turned inside out. It works in any engine
without post-processing. To drop it, hide that material slot. The supplied shaders also draw it a hair's breadth farther away than it is,
so that folds of the skin at a bent knee do not show as dark specks; do the same if you write your own. Shadows on warm coats stay warm, shadows on grey and white coats turn blue.

## Good to know, and what is still weak

- **One coat per breed.** Most breeds come in many colours; each model shows one typical one. `source/README.md` explains how to add others.
- **All breeds grow out of one adjustable animal.** Proportions, ears, tails, coats and markings differ, but two breeds that differ only in fine points of the head look alike here too.
- **Fur is cards.** From a hand's width away you can tell, most of all on long-haired breeds. There is no fur or cloth simulation.
- **Very low breeds bow only a little.** On a Dachshund or a Skye Terrier the chest is almost on the ground already, so the play bow is small.
- **No muscle or fat simulation.** The skin follows the skeleton and its weights only.
- **The feet follow flat ground.** On slopes you need your engine's own foot placement.
- **Unity and Godot:** the shaders and scripts have not been run in those engines. Try one model first. The models themselves were tested in three.js.
- **Sources of the breed lists:** the FCI nomenclature (including provisional breeds), the AKC list and Wikipedia's list of cat breeds, read in December 2026. Kennel clubs disagree about what counts as a breed.

## Licence

Made from scratch for this project, with no downloaded models, scans or textures. Photographs were used only to look at.
The terms of use are those of the whole repository: see [LICENSE](../LICENSE).
three.js in `viewer/lib` is under the MIT licence.
