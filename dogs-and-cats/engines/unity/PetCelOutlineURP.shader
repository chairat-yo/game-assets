// The drawn line round the cartoon dogs and cats: a plain colour on the outline geometry. Unity 6, URP 17.
Shader "Pets/Cel Outline"
{
    Properties { [MainColor] _BaseColor("Line colour", Color) = (0.141, 0.118, 0.161, 1)
        _Push("Drawn farther away by (metres)", Float) = 0.004 }      // folds of the skin then hide the line, real edges do not; PetCel.cs sets it
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "Queue" = "Geometry+1" }
        Pass
        {
            Name "Outline"
            Tags { "LightMode" = "UniversalForward" }
            Cull Back ZWrite On
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            CBUFFER_START(UnityPerMaterial)
                half4 _BaseColor;
                float _Push;
            CBUFFER_END
            struct Attributes { float4 positionOS : POSITION; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings { float4 positionCS : SV_POSITION; half fog : TEXCOORD0; UNITY_VERTEX_OUTPUT_STEREO };
            Varyings vert(Attributes v) { Varyings o; UNITY_SETUP_INSTANCE_ID(v); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o); float3 w = TransformObjectToWorld(v.positionOS.xyz), s = TransformWorldToView(w); s.z -= _Push; o.positionCS = TransformWorldToHClip(w); float4 q = mul(UNITY_MATRIX_P, float4(s, 1)); o.positionCS.z = q.z / q.w * o.positionCS.w; o.fog = ComputeFogFactor(o.positionCS.z); return o; }
            half4 frag(Varyings i) : SV_Target { return half4(MixFog(_BaseColor.rgb, i.fog), 1); }
            ENDHLSL
        }
    }
    Fallback Off
}
