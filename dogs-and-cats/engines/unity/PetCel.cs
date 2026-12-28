// Put this on a cartoon dog or cat that was imported from its GLB (for example with Unity glTFast).
// It swaps the materials for the two cel shaders and keeps the texture and the line colour of each model.
using UnityEngine;

public class PetCel : MonoBehaviour
{
    public Shader body, outline;                                   // left empty: found by name (then add both to "Always Included Shaders" for builds)
    static readonly string[] Maps = { "baseColorTexture", "_BaseMap", "_MainTex" };
    static readonly string[] Lines = { "emissiveFactor", "_EmissionColor" };

    void Awake()
    {
        if (!body) body = Shader.Find("Pets/Cel Body");
        if (!outline) outline = Shader.Find("Pets/Cel Outline");
        foreach (var r in GetComponentsInChildren<Renderer>(true))
        {
            var ms = r.sharedMaterials;
            for (int i = 0; i < ms.Length; i++)
            {
                var old = ms[i]; if (!old) continue;
                bool line = old.name.Contains("_Outline");
                var m = new Material(line ? outline : body) { name = old.name };
                if (line) { foreach (var p in Lines) if (old.HasProperty(p)) { m.SetColor("_BaseColor", old.GetColor(p)); break; } m.SetFloat("_Push", r.bounds.size.y * .008f); }
                else foreach (var p in Maps) if (old.HasProperty(p) && old.GetTexture(p))
                {
                    m.SetTexture("_BaseMap", old.GetTexture(p)); m.SetTextureScale("_BaseMap", old.GetTextureScale(p)); m.SetTextureOffset("_BaseMap", old.GetTextureOffset(p)); break;
                }
                ms[i] = m;
            }
            r.sharedMaterials = ms;
        }
    }
}
