# Chiang Mai: design brief

One city, three moods. Normal and horror are built by the same code from the same real measurements. The stylish city
is designed from scratch (see `STYLISH.md`) on the same map, so a level can switch mood without moving its objects.

## The three styles

| | **Normal** | **Horror** | **Stylish** |
|---|---|---|---|
| Idea | Cool-season late afternoon, as you would see it | The same street years after everybody left | "Khom Wiang, the Lantern City": what the city's craftspeople would have built |
| Shape | True proportions, small bevels, light wear | Sagging ridges, missing tiles, broken edges, roots, bare trees | Petals, lanterns and ribbons; every building is its own new design |
| Colour | Terracotta, teak, lime white, old gold | Wet umber, bone grey, moss, tarnished gold, one accent: blood lacquer | Lacquer, saffron, indigo, ivory, fern; gold as a thin line |
| Surface | Photographic roughness, dust, rain streaks | Mould, cracks, peeling, verdigris, wet floors | Glazed, silk and lit paper, no dirt, no noise |
| Light | Low warm sun, blue sky fill | Moon through fog, a few sick lamps | Dusk gradient, amber light from under the hems |

## Respect

Chiang Mai is a living city and most of its landmarks are places of worship. The set therefore has no Buddha images: niches
and altars are empty, with flowers or a parasol, for the level designer to handle. The horror versions show age, weather and
absence only. Nothing sacred is smashed, bloodied or mocked, and the Three Kings stay intact in every style.

## Unreal specification

- Centimetres and Z up in FBX (metres and Y up in glTF). Pivot on the ground at the centre, or at the grid corner for modular pieces.
- Names: `SM_CM_<Asset>_<N|H|S>`, collision `UCX_...`, textures `T_CM_<N|H|S>_<Material>_<BC|N|ORM>`, materials `MI_CM_<N|H|S>_<Material>`.
- LOD0 is dense enough for Nanite, with real tiles, bricks and mouldings. Lower levels are for platforms without Nanite.
- Texel density 1024 px per metre on hero surfaces, 512 px on the rest. ORM = occlusion, roughness, metal. Normals are DirectX (-Y) for Unreal; the glTF files flip them.
- Vertex colour RGB = tint x dirt, A = wear mask for the engine.
- Modular grid 4 m (walls, streets, moat) and 1 m (props).

## Measurements used

| Place | Figures |
|---|---|
| City wall | rebuilt height about 5 m at Tha Phae Gate, 1.5 to 2 m thick, moat 18 m wide |
| Chedi Luang | base 54 to 60 m square, about 60 m tall today, 82 m before the 1545 earthquake |
| Other buildings | read off photographs by comparing with people, doors and bricks: good to about 10 % |

## Places

The first group was named by the owner and must be in the set, each in all three styles.

| Must have | What makes it recognisable |
|---|---|
| แม่กำปอง Mae Kampong | wooden houses stepping up a stream valley, mossy roofs, tea and coffee, small waterfall, footbridges |
| วัดอุโมงค์ Wat Umong | brick tunnels under a mound, the old chedi on top, forest |
| ม่อนแจ่ม Mon Jam | ridge-top terraces, vegetable rows, bamboo huts and tents, sea of mist |
| กาดสวนแก้ว Kad Suan Kaew | the huge brick shopping centre with its arches and stepped towers |
| มหาวิทยาลัยเชียงใหม่ Chiang Mai University | Ang Kaew reservoir with Doi Suthep behind, Sala Tham, front gate, clock tower |
| โรงพยาบาลสวนดอก Suan Dok Hospital | the tall ward blocks and covered walkways of Maharaj Nakorn Chiang Mai |
| กาดหลวง Kad Luang (Warorot) | market hall with its open well, flower street, awnings and parasols |
| กาดสันป่าข่อย San Pa Khoi market | old wooden shop rows, morning market, near the railway station |
| ถนนต้นยาง Yang-tree road, Chiang Mai to Lamphun | rows of giant yang na trees with orange cloth round their trunks |

Then: city wall, gates, bastions and moat, Phra Singh, Chedi Luang, Phan Tao, Chiang Man, Lok Moli, Suan Dok, Chet Yot, Sri Suphan, Ku Tao,
Doi Suthep, Ton Kwen, Doi Inthanon, Wiang Kum Kam, Three Kings square, the river bridges, the railway station, Nimman,
shophouses, teak houses, vehicles, street furniture, market goods, festival pieces, trees and plants.
