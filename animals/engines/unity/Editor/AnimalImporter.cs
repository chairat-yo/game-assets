// Sets the animals up on import: normal maps and data maps, looping clips with short names, and materials with the right shader.
// Put this folder ("unity") and the animal folders (each with its .fbx and its "textures" folder) anywhere under Assets. URP 17.
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEditor.AssetImporters;
using UnityEngine;

public class AnimalImporter : AssetPostprocessor
{
    static readonly Regex Model = new Regex(@"^(elephant|buffalo)(_toon)?\.fbx$"), Picture = new Regex(@"^T_(elephant|buffalo)(_toon)?_\w+\.(jpg|png)$");
    static readonly string[] Loops = { "Idle", "Walk", "Run", "Eat", "Graze" };
    bool IsModel => Model.IsMatch(Path.GetFileName(assetPath));

    public override uint GetVersion() => 1;
    public override int GetPostprocessOrder() => 100;      // after URP has made its own guess at the materials

    void OnPreprocessTexture()
    {
        var f = Path.GetFileName(assetPath); if (!Picture.IsMatch(f)) return;
        var t = (TextureImporter)assetImporter; t.maxTextureSize = 4096; t.anisoLevel = 4;
        if (f.Contains("_N.")) t.textureType = TextureImporterType.NormalMap;
        else if (f.Contains("_ORM.")) t.sRGBTexture = false;
        else if (f.Contains("_Hair.")) { t.alphaIsTransparency = true; t.mipMapsPreserveCoverage = true; t.alphaTestReferenceValue = .4f; }
    }

    void OnPreprocessModel()
    {
        if (!IsModel) return; var m = (ModelImporter)assetImporter;
        m.animationType = ModelImporterAnimationType.Generic; m.importNormals = ModelImporterNormals.Import; m.importTangents = ModelImporterTangents.Import;
        m.materialImportMode = ModelImporterMaterialImportMode.ImportViaMaterialDescription; m.importCameras = m.importLights = false;
    }

    void OnPreprocessAnimation()
    {
        if (!IsModel) return; var m = (ModelImporter)assetImporter; var c = m.defaultClipAnimations;
        foreach (var x in c) { x.name = x.takeName.Split('|').Last(); x.loopTime = Loops.Contains(x.name); }
        m.clipAnimations = c;
    }

    void OnPreprocessMaterialDescription(MaterialDescription d, Material m, AnimationClip[] clips)
    {
        if (!IsModel) return; var animal = Path.GetFileNameWithoutExtension(assetPath); var part = d.materialName.Split('_').Last(); var toon = animal.EndsWith("_toon");
        var name = part == "Outline" ? "Animals/Toon Outline" : toon ? "Animals/Toon Body" : "Animals/Real"; var shader = Shader.Find(name);
        if (shader == null) { context.LogImportWarning($"{animal}: shader \"{name}\" not found; import the engines/unity folder first, then reimport this model."); return; }
        m.shader = shader; foreach (var k in m.shaderKeywords) m.DisableKeyword(k);
        if (part == "Outline") { m.SetColor("_BaseColor", animal.StartsWith("buffalo") ? new Color32(36, 26, 42, 255) : new Color32(26, 30, 54, 255)); return; }
        m.SetColor("_BaseColor", Color.white); var at = Path.GetDirectoryName(assetPath).Replace('\\', '/') + $"/textures/T_{animal}_{part}";
        if (part == "Hair") { Put(m, "_BaseMap", at + ".png"); m.SetFloat("_Hair", 1); m.EnableKeyword("_HAIR"); m.SetFloat("_Cull", 0); m.renderQueue = 2450; return; }
        Put(m, "_BaseMap", at + "_BC.jpg"); Put(m, "_ORM", at + "_ORM.jpg"); if (!toon) Put(m, "_BumpMap", at + "_N.jpg");
    }

    void Put(Material m, string slot, string path)
    {
        context.DependsOnSourceAsset(path); var t = AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        if (t) m.SetTexture(slot, t); else context.LogImportWarning($"Texture not found: {path}");
    }
}
