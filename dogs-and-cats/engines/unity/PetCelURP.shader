// Cel shading for the cartoon dogs and cats. Unity 6, URP 17 (Forward and Forward+).
// ..._Coat, ..._Eyes: Shader "Pets/Cel Body" with the base colour texture of the GLB
// ..._Outline:   Shader "Pets/Cel Outline" (the outline is geometry inside the model)
Shader "Pets/Cel Body"
{
    Properties
    {
        [MainTexture] _BaseMap("Base colour", 2D) = "white" {}
        [NoScaleOffset] _ORM("Occlusion (R) Roughness (G)", 2D) = "white" {}
        [MainColor] _BaseColor("Tint", Color) = (1,1,1,1)
        _ShadeColor("Shadow colour", Color) = (0.735, 0.735, 0.894, 1)
        _WarmColor("Shadow colour of warm coats", Color) = (0.854, 0.749, 0.735, 1)
        _Edge("Where light turns to shadow", Range(-1, 1)) = 0.06
        _Soft("Largest softness of that border", Range(0.001, 0.3)) = 0.035
        _Rim("Rim light", Range(0, 1)) = 0.16
        _Cast("Cast shadows on the body (0 = clean two tones)", Range(0, 1)) = 0
        _Gloss("Highlight on glossy parts (needs a roughness map)", Range(0, 1)) = 0.75
    }
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "Queue" = "Geometry" }
        Cull Off     // in a tight fold the inside of the skin closes the gap

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST; half4 _BaseColor, _ShadeColor, _WarmColor; half _Edge, _Soft, _Rim, _Gloss, _Cast;
        CBUFFER_END
        ENDHLSL

        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #pragma multi_compile_fog
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap); TEXTURE2D(_ORM); SAMPLER(sampler_ORM);
            struct Attributes { float4 positionOS : POSITION; float3 normalOS : NORMAL; float2 uv : TEXCOORD0; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings { float4 positionCS : SV_POSITION; float2 uv : TEXCOORD0; float3 positionWS : TEXCOORD1; float3 normalWS : TEXCOORD2; half fog : TEXCOORD3; UNITY_VERTEX_OUTPUT_STEREO };
            Varyings vert(Attributes v)
            {
                Varyings o; UNITY_SETUP_INSTANCE_ID(v); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                VertexPositionInputs p = GetVertexPositionInputs(v.positionOS.xyz);
                o.positionCS = p.positionCS; o.positionWS = p.positionWS; o.normalWS = TransformObjectToWorldNormal(v.normalOS);
                o.uv = TRANSFORM_TEX(v.uv, _BaseMap); o.fog = ComputeFogFactor(p.positionCS.z); return o;
            }
            half4 frag(Varyings i, bool face : SV_IsFrontFace) : SV_Target
            {
                half3 c = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv).rgb * _BaseColor.rgb;
                half gloss = 1.0h - SAMPLE_TEXTURE2D(_ORM, sampler_ORM, i.uv).g;
                float3 n = normalize(i.normalWS) * (face ? 1.0 : -1.0), v = GetWorldSpaceNormalizeViewDir(i.positionWS);
                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN)
                    float4 sc = ComputeScreenPos(TransformWorldToHClip(i.positionWS));
                #else
                    float4 sc = TransformWorldToShadowCoord(i.positionWS);
                #endif
                Light l = GetMainLight(sc);
                half on = lerp(1.0h, smoothstep(0.30h, 0.55h, l.shadowAttenuation), _Cast);
                float nl = dot(n, l.direction), w = clamp(fwidth(nl) * 1.2, 0.0015, _Soft);     // the border stays about two pixels wide
                half lit = smoothstep(_Edge - w, _Edge + w, nl) * on;
                half rim = smoothstep(0.66h, 0.74h, 1.0h - saturate((half)dot(n, v)));
                half spec = smoothstep(0.986h, 0.991h, (half)dot(n, normalize(l.direction + v))) * smoothstep(0.45h, 0.62h, gloss) * on;
                half3 sun = l.color / max(max(l.color.r, max(l.color.g, l.color.b)), 1e-3h);      // hue of the sun, not its strength
                half3 shade = lerp(_ShadeColor.rgb, _WarmColor.rgb, saturate((c.r - c.b) / max(c.r, 0.02h) * 1.5h - 0.15h));      // red and yellow fur does not turn grey
                half3 o = c * lerp(shade, sun, lit); o += c * _Rim * rim * lerp(1.6h, 1.0h, lit); o = lerp(o, half3(1, 1, 1), spec * _Gloss);
                return half4(MixFog(o, i.fog), 1);
            }
            ENDHLSL
        }
        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }
            ZWrite On ZTest LEqual ColorMask 0
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"
            float3 _LightDirection, _LightPosition;
            struct Attributes { float4 positionOS : POSITION; float3 normalOS : NORMAL; UNITY_VERTEX_INPUT_INSTANCE_ID };
            float4 vert(Attributes v) : SV_POSITION
            {
                UNITY_SETUP_INSTANCE_ID(v); float3 p = TransformObjectToWorld(v.positionOS.xyz), n = TransformObjectToWorldNormal(v.normalOS);
                #if _CASTING_PUNCTUAL_LIGHT_SHADOW
                    float3 d = normalize(_LightPosition - p);
                #else
                    float3 d = _LightDirection;
                #endif
                return ApplyShadowClamping(TransformWorldToHClip(ApplyShadowBias(p, n, d)));
            }
            half4 frag() : SV_Target { return 0; }
            ENDHLSL
        }
        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }
            ZWrite On ColorMask R
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            struct Attributes { float4 positionOS : POSITION; UNITY_VERTEX_INPUT_INSTANCE_ID };
            float4 vert(Attributes v) : SV_POSITION { UNITY_SETUP_INSTANCE_ID(v); return TransformObjectToHClip(v.positionOS.xyz); }
            half4 frag(float4 p : SV_POSITION) : SV_Target { return p.z; }
            ENDHLSL
        }
        Pass
        {
            Name "DepthNormals"
            Tags { "LightMode" = "DepthNormals" }
            ZWrite On
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            struct Attributes { float4 positionOS : POSITION; float3 normalOS : NORMAL; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings { float4 positionCS : SV_POSITION; float3 normalWS : TEXCOORD0; };
            Varyings vert(Attributes v) { Varyings o; UNITY_SETUP_INSTANCE_ID(v); o.positionCS = TransformObjectToHClip(v.positionOS.xyz); o.normalWS = TransformObjectToWorldNormal(v.normalOS); return o; }
            half4 frag(Varyings i) : SV_Target { return half4(NormalizeNormalPerPixel(i.normalWS), 0); }
            ENDHLSL
        }
    }
    Fallback Off
}
