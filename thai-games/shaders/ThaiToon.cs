// Puts the Thai Games cel shader on imported GLB files (Unity 6, URP).
// Editor:  select objects in the scene, then Tools > Thai Games > Use toon shader. The new materials are saved in Assets/ThaiToon.
// Runtime: ThaiToon.Apply(gameObject, shader);
using System.Collections.Generic;
using UnityEngine;

public static class ThaiToon
{
    static readonly Vector4 Shade = new Vector4(.63f, .56f, .77f, 1);
    static readonly Dictionary<string, Vector4> Tints = new Dictionary<string, Vector4>   // same numbers as extras.toon.shadow in the files; every other material uses Shade
    {
        ["skin"] = new Vector4(.90f, .69f, .72f, 1), ["face"] = Vector4.one, ["glow"] = Vector4.one, ["water"] = new Vector4(.62f, .76f, .86f, 1), ["foam"] = new Vector4(.78f, .88f, .96f, 1),
        ["cloud"] = new Vector4(.80f, .86f, .96f, 1), ["far"] = new Vector4(.955f, .975f, 1, 1), ["glass"] = new Vector4(.80f, .85f, .95f, 1), ["metal"] = new Vector4(.62f, .62f, .82f, 1),
        ["leaf"] = new Vector4(.40f, .60f, .66f, 1), ["leafplain"] = new Vector4(.40f, .60f, .66f, 1), ["leafcore"] = new Vector4(.40f, .60f, .66f, 1), ["grass"] = new Vector4(.40f, .60f, .66f, 1),
        ["dirt"] = new Vector4(.66f, .56f, .74f, 1), ["hair"] = new Vector4(.62f, .60f, .85f, 1),
    };
    static readonly Dictionary<string, float> Gloss = new Dictionary<string, float> { ["gloss"] = 1, ["lacquer"] = 1, ["glaze"] = 1, ["glass"] = 1, ["metal"] = 1.2f, ["bamboo"] = .6f, ["shell"] = .6f, ["rattan"] = .6f };
    static readonly string[] Maps = { "baseColorTexture", "_BaseMap", "_MainTex" }, Colours = { "baseColorFactor", "_BaseColor", "_Color" };

    /// <summary>The toon version of one imported material, or null when the material should stay as it is (outlines, other assets).</summary>
    public static Material Convert(Material m, Shader shader)
    {
        if (m == null || m.shader == shader || !m.name.StartsWith("TG_") || m.name.StartsWith("TG_outline")) return null;
        var id = m.name.Substring(3).Split(' ', '.')[0]; var t = new Material(shader) { name = m.name };
        foreach (var p in Maps) if (m.HasProperty(p) && m.GetTexture(p) != null) { t.SetTexture("_BaseMap", m.GetTexture(p)); break; }
        foreach (var p in Colours) if (m.HasProperty(p)) { t.SetColor("_BaseColor", m.GetColor(p)); break; }
        t.SetVector("_ShadowTint", Tints.TryGetValue(id, out var s) ? s : Shade); t.SetFloat("_Gloss", Gloss.TryGetValue(id, out var g) ? g : 0);
        return t;
    }

    public static Dictionary<Material, Material> Apply(GameObject root, Shader shader, Dictionary<Material, Material> made = null)
    {
        made = made ?? new Dictionary<Material, Material>();
        foreach (var r in root.GetComponentsInChildren<Renderer>(true))
        {
            var list = r.sharedMaterials;
            for (int i = 0; i < list.Length; i++)
            {
                if (list[i] == null) continue;
                if (!made.TryGetValue(list[i], out var t)) made[list[i]] = t = Convert(list[i], shader);
                if (t != null) list[i] = t;
                else if (list[i].name.StartsWith("TG_outline") && list.Length == 1) r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            }
            r.sharedMaterials = list;
        }
        return made;
    }

#if UNITY_EDITOR
    [UnityEditor.MenuItem("Tools/Thai Games/Use toon shader")]
    static void Menu()
    {
        var shader = Shader.Find("ThaiGames/Toon"); var made = new Dictionary<Material, Material>();
        foreach (var o in UnityEditor.Selection.gameObjects) { UnityEditor.Undo.RegisterFullObjectHierarchyUndo(o, "Use toon shader"); Apply(o, shader, made); }
        if (!UnityEditor.AssetDatabase.IsValidFolder("Assets/ThaiToon")) UnityEditor.AssetDatabase.CreateFolder("Assets", "ThaiToon");
        foreach (var t in made.Values) if (t != null) UnityEditor.AssetDatabase.CreateAsset(t, UnityEditor.AssetDatabase.GenerateUniqueAssetPath($"Assets/ThaiToon/{t.name}.mat"));
    }
    [UnityEditor.MenuItem("Tools/Thai Games/Use toon shader", true)]
    static bool CanMenu() => UnityEditor.Selection.gameObjects.Length > 0;
#endif
}
