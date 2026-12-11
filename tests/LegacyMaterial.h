#pragma once
#include <string_view>
// Frozen procedural-material qualification fixture from NG2 engine baseline.
inline const char* LegacyMaterial = R"(
    struct MeshDrawUniforms {
        model    : mat4x4f,
        color    : vec4f,
        materialParams : vec4f,
        checkerParams : vec4f,
        debugParams : vec4f,
        pbrFactors : vec4f,
        emissiveAlpha : vec4f,
        pbrFlags : vec4u,
        uvSets : vec4u,
        emissiveUv : vec4u,
    };
    struct FrameGpuData {
        viewProj : mat4x4f,
        stylizedParams : vec4f,
        frameParams : vec4f,
        cameraPosition : vec4f,
        lightData : array<array<vec4f, 6>, 32>,
    };

    struct ShadowFrameUniforms {
        shadowMatrices : array<mat4x4f, 24>,
        shadowLightData : array<array<vec4f, 2>, 32>,
    };

    @group(0) @binding(0) var<uniform> u : MeshDrawUniforms;
    @group(0) @binding(1) var texSampler : sampler;
    @group(0) @binding(2) var texColor : texture_2d<f32>;
    @group(0) @binding(3) var mrSampler : sampler;
    @group(0) @binding(4) var texMetalRough : texture_2d<f32>;
    @group(0) @binding(5) var normalSampler : sampler;
    @group(0) @binding(6) var texNormal : texture_2d<f32>;
    @group(0) @binding(7) var occlusionSampler : sampler;
    @group(0) @binding(8) var texOcclusion : texture_2d<f32>;
    @group(0) @binding(9) var emissiveSampler : sampler;
    @group(0) @binding(10) var texEmissive : texture_2d<f32>;
    @group(0) @binding(11) var<uniform> frame : FrameGpuData;
    @group(1) @binding(0) var<uniform> shadowFrame : ShadowFrameUniforms;
    @group(1) @binding(1) var shadowTex : texture_2d_array<f32>;
    @group(2) @binding(0) var<storage, read> skinMatrices : array<mat4x4f>;

    struct VertexIn {
        @location(0) pos : vec3f,
        @location(1) normal : vec3f,
        @location(2) uv : vec2f,
        @location(3) uv1 : vec2f,
        @location(4) tangent : vec4f,
    };

    struct SkinnedVertexIn {
        @location(0) pos : vec3f,
        @location(1) normal : vec3f,
        @location(2) uv : vec2f,
        @location(3) uv1 : vec2f,
        @location(4) tangent : vec4f,
        @location(5) joints : vec4u,
        @location(6) weights : vec4f,
    };

    struct VertexOut {
        @invariant @builtin(position) clipPos : vec4f,
        @location(0) worldPos : vec3f,
        @location(1) n : vec3f,
        @location(2) uv : vec2f,
        @location(3) uv1 : vec2f,
        @location(4) tangent : vec4f,
        @location(5) @interpolate(flat) clusterDebug : u32,
    };

    fn shadow_texel_coord(uv: vec2f, offset: vec2i) -> vec2i {
        let dimsU = textureDimensions(shadowTex);
        let dims = vec2i(i32(dimsU.x), i32(dimsU.y));
        let maxCoord = vec2i(max(dims.x - 1, 0), max(dims.y - 1, 0));
        let texel = vec2i(clamp(vec2f(floor(uv * vec2f(dimsU))), vec2f(0.0), vec2f(maxCoord)));
        return clamp(texel + offset, vec2i(0, 0), maxCoord);
    }

    fn sample_projected_shadow_debug(lightIndex: i32, worldPos: vec3f) -> vec4f {
        let shadowMetaA = shadowFrame.shadowLightData[lightIndex][0];
        let shadowMetaB = shadowFrame.shadowLightData[lightIndex][1];
        if (shadowMetaA.x < 0.5 || shadowMetaA.z <= 0.001) {
            return vec4f(1.0, 0.0, 1.0, 0.0);
        }

        let shadowCoord = shadowFrame.shadowMatrices[i32(shadowMetaB.x)] * vec4f(worldPos, 1.0);
        let proj = shadowCoord.xyz / max(shadowCoord.w, 0.0001);
        let uv = vec2f((proj.x * 0.5) + 0.5, (-proj.y * 0.5) + 0.5);
        if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
            return vec4f(1.0, proj.z, 1.0, 0.0);
        }

        let layer = i32(shadowMetaB.x + 0.5);
        let compareDepth = proj.z - shadowMetaA.w;
        var storedMin = 1.0;
        var occlusionSum = 0.0;
        let kernelRadius = 1;
        for (var y: i32 = -kernelRadius; y <= kernelRadius; y = y + 1) {
            for (var x: i32 = -kernelRadius; x <= kernelRadius; x = x + 1) {
                let stored = textureLoad(shadowTex, shadow_texel_coord(uv, vec2i(x, y)), layer, 0).r;
                storedMin = min(storedMin, stored);
                occlusionSum += select(0.0, 1.0, compareDepth > stored);
            }
        }
        let occlusion = occlusionSum / 9.0;
        let shadowAmount = occlusion * shadowMetaA.z;
        let shadowFactor = clamp(1.0 - shadowAmount, 0.0, 1.0);
        return vec4f(shadowFactor, compareDepth, storedMin, 1.0);
    }

    fn sample_projected_shadow(lightIndex: i32, worldPos: vec3f) -> f32 {
        return sample_projected_shadow_debug(lightIndex, worldPos).x;
    }

    fn point_shadow_face(dir: vec3f) -> vec4f {
        let absDir = abs(dir);
        if (absDir.x >= absDir.y && absDir.x >= absDir.z) {
            if (dir.x > 0.0) {
                return vec4f(((-dir.z / absDir.x) * 0.5) + 0.5, ((-dir.y / absDir.x) * 0.5) + 0.5, 0.0, absDir.x);
            }
            return vec4f(((dir.z / absDir.x) * 0.5) + 0.5, ((-dir.y / absDir.x) * 0.5) + 0.5, 1.0, absDir.x);
        }
        if (absDir.y >= absDir.x && absDir.y >= absDir.z) {
            if (dir.y > 0.0) {
                return vec4f(((dir.x / absDir.y) * 0.5) + 0.5, ((dir.z / absDir.y) * 0.5) + 0.5, 2.0, absDir.y);
            }
            return vec4f(((dir.x / absDir.y) * 0.5) + 0.5, ((-dir.z / absDir.y) * 0.5) + 0.5, 3.0, absDir.y);
        }
        if (dir.z > 0.0) {
            return vec4f(((dir.x / absDir.z) * 0.5) + 0.5, ((-dir.y / absDir.z) * 0.5) + 0.5, 4.0, absDir.z);
        }
        return vec4f(((-dir.x / absDir.z) * 0.5) + 0.5, ((-dir.y / absDir.z) * 0.5) + 0.5, 5.0, absDir.z);
    }

    fn sample_point_shadow(lightIndex: i32, worldPos: vec3f, lightPos: vec3f) -> f32 {
        let shadowMetaA = shadowFrame.shadowLightData[lightIndex][0];
        let shadowMetaB = shadowFrame.shadowLightData[lightIndex][1];
        if (shadowMetaA.x < 0.5 || shadowMetaA.z <= 0.001) {
            return 1.0;
        }
        let toFrag = worldPos - lightPos;
        let distanceToLight = length(toFrag);
        if (distanceToLight <= 0.0001 || distanceToLight >= shadowMetaB.z) {
            return 1.0;
        }
        let face = point_shadow_face(toFrag / distanceToLight);
        if (face.x <= 0.0 || face.x >= 1.0 || face.y <= 0.0 || face.y >= 1.0) {
            return 1.0;
        }
        let layer = i32(shadowMetaB.x + face.z + 0.5);
        let stored = textureLoad(shadowTex, shadow_texel_coord(face.xy, vec2i(0, 0)), layer, 0).r;
        let compareDepth = distanceToLight / shadowMetaB.z;
        let occluded = select(0.0, 1.0, compareDepth - shadowMetaA.w > stored);
        let shadowAmount = occluded * shadowMetaA.z;
        return clamp(1.0 - shadowAmount, 0.0, 1.0);
    }

    fn orientation_sign(m: mat4x4f) -> f32 {
        let maximum = max(max(abs(m[0].xyz), abs(m[1].xyz)), abs(m[2].xyz));
        let scale = max(max(maximum.x, maximum.y), maximum.z);
        if (scale == 0.0) { return 1.0; }
        return select(-1.0, 1.0, dot(m[0].xyz / scale,
            cross(m[1].xyz / scale, m[2].xyz / scale)) >= 0.0);
    }

    fn transformed_normal(m: mat4x4f, n: vec3f) -> vec3f {
        let maximum = max(max(abs(m[0].xyz), abs(m[1].xyz)), abs(m[2].xyz));
        let scale = max(max(maximum.x, maximum.y), maximum.z);
        if (scale == 0.0) { return n; }
        let a = m[0].xyz / scale;
        let b = m[1].xyz / scale;
        let c = m[2].xyz / scale;
        let cofactor = cross(b,c) * n.x + cross(c,a) * n.y + cross(a,b) * n.z;
        if (dot(cofactor,cofactor) == 0.0) { return n; }
        return normalize(cofactor) * orientation_sign(m);
    }

    @vertex
    fn vertex_shader_main(in: VertexIn, @builtin(instance_index) instance: u32) -> VertexOut {
        var out: VertexOut;
        out.clusterDebug = instance;
        let worldPos = u.model * vec4f(in.pos, 1.0);
        out.clipPos = frame.viewProj * worldPos;
        out.worldPos = worldPos.xyz;
        out.n = transformed_normal(u.model, in.normal);
        out.uv = in.uv;
        out.uv1 = in.uv1;
        out.tangent = vec4f((u.model * vec4f(in.tangent.xyz, 0.0)).xyz, in.tangent.w * orientation_sign(u.model));
        return out;
    }

    struct GeometryVertexIn {
        @location(0) pos : vec3f,
        @location(1) normal : vec3f,
        @location(2) uv : vec2f,
    };

    @vertex
    fn geometry_vertex_shader_main(in: GeometryVertexIn) -> VertexOut {
        var out: VertexOut;
        out.clusterDebug = 0u;
        let worldPos = u.model * vec4f(in.pos, 1.0);
        out.clipPos = frame.viewProj * worldPos;
        out.worldPos = worldPos.xyz;
        out.n = transformed_normal(u.model, in.normal);
        out.uv = in.uv;
        out.uv1 = vec2f(0.0);
        out.tangent = vec4f(0.0);
        return out;
    }

    fn safe_skin_matrix(joint: u32) -> mat4x4f {
        let count = arrayLength(&skinMatrices);
        let safeIndex = min(joint, max(count, 1u) - 1u);
        return skinMatrices[safeIndex];
    }

    @vertex
    fn skinned_vertex_shader_main(in: SkinnedVertexIn) -> VertexOut {
        var out: VertexOut;
        out.clusterDebug = 0u;
        let totalWeight = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
        var skinnedPos = vec4f(in.pos, 1.0);
        var skinnedNormal = vec4f(in.normal, 0.0);
        var skinnedTangent = vec4f(in.tangent.xyz, 0.0);
        if (totalWeight > 0.000001) {
            let m0 = safe_skin_matrix(in.joints.x);
            let m1 = safe_skin_matrix(in.joints.y);
            let m2 = safe_skin_matrix(in.joints.z);
            let m3 = safe_skin_matrix(in.joints.w);
            skinnedPos =
                (m0 * vec4f(in.pos, 1.0)) * in.weights.x +
                (m1 * vec4f(in.pos, 1.0)) * in.weights.y +
                (m2 * vec4f(in.pos, 1.0)) * in.weights.z +
                (m3 * vec4f(in.pos, 1.0)) * in.weights.w;
            skinnedNormal =
                (m0 * vec4f(in.normal, 0.0)) * in.weights.x +
                (m1 * vec4f(in.normal, 0.0)) * in.weights.y +
                (m2 * vec4f(in.normal, 0.0)) * in.weights.z +
                (m3 * vec4f(in.normal, 0.0)) * in.weights.w;
            skinnedTangent =
                (m0 * vec4f(in.tangent.xyz, 0.0)) * in.weights.x +
                (m1 * vec4f(in.tangent.xyz, 0.0)) * in.weights.y +
                (m2 * vec4f(in.tangent.xyz, 0.0)) * in.weights.z +
                (m3 * vec4f(in.tangent.xyz, 0.0)) * in.weights.w;
        }
        let worldPos = u.model * vec4f(skinnedPos.xyz, 1.0);
        out.clipPos = frame.viewProj * worldPos;
        out.worldPos = worldPos.xyz;
        out.n = normalize((u.model * vec4f(normalize(skinnedNormal.xyz), 0.0)).xyz);
        out.uv = in.uv;
        out.uv1 = in.uv1;
        out.tangent = vec4f((u.model * vec4f(skinnedTangent.xyz, 0.0)).xyz, in.tangent.w);
        return out;
    }

    @fragment
    fn fragment_shader_main(in: VertexOut,
                            @builtin(front_facing) frontFacing: bool) -> @location(0) vec4f {
        var baseColor = u.color;
        var metallic = u.pbrFactors.x;
        var roughness = u.pbrFactors.y;
        var occlusion = 1.0;
        var emissive = u.emissiveAlpha.rgb;
        // Core glTF double-sided policy: keep single-sided front normals unchanged, but orient a
        // visible double-sided back face toward that face. Tangent.w remains authored/generated;
        // deriving B from the face-oriented N and unchanged T flips B with N and preserves TBN
        // handedness for double-sided normal maps.
        let faceSign = select(-1.0, 1.0, frontFacing || u.pbrFlags.z == 0u);
        var surfaceNormal = normalize(in.n) * faceSign;
        // Keep derivative-based sampling in uniform control flow. The tangent-validity
        // check below varies per fragment, so sampling inside it is invalid WGSL.
        let sampledTangentNormal = textureSample(
            texNormal, normalSampler, select(in.uv, in.uv1, u.uvSets.z == 1u)).xyz;
        if (u.pbrFlags.x > 0u) {
            let baseUv = select(in.uv, in.uv1, u.uvSets.x == 1u);
            if ((u.pbrFlags.w & 1u) != 0u) {
                baseColor = textureSample(texColor, texSampler, baseUv) * u.color;
            }
            if ((u.pbrFlags.w & 2u) != 0u) {
                let mrUv = select(in.uv, in.uv1, u.uvSets.y == 1u);
                let mr = textureSample(texMetalRough, mrSampler, mrUv);
                roughness = clamp(roughness * mr.g, 0.04, 1.0);
                metallic = clamp(metallic * mr.b, 0.0, 1.0);
            }
            if ((u.pbrFlags.w & 4u) != 0u && length(in.tangent.xyz) > 0.0001) {
                var tangentNormal = sampledTangentNormal * 2.0 - 1.0;
                tangentNormal = normalize(vec3f(tangentNormal.xy * u.pbrFactors.z, tangentNormal.z));
                let tangent = normalize(in.tangent.xyz);
                let bitangent = normalize(cross(surfaceNormal, tangent)) * in.tangent.w;
                surfaceNormal = normalize(mat3x3f(tangent, bitangent, surfaceNormal) * tangentNormal);
            }
            if ((u.pbrFlags.w & 8u) != 0u) {
                let aoUv = select(in.uv, in.uv1, u.uvSets.w == 1u);
                let ao = textureSample(texOcclusion, occlusionSampler, aoUv).r;
                occlusion = clamp(1.0 + u.pbrFactors.w * (ao - 1.0), 0.0, 1.0);
            }
            if ((u.pbrFlags.w & 16u) != 0u) {
                let eUv = select(in.uv, in.uv1, u.emissiveUv.x == 1u);
                emissive *= textureSample(texEmissive, emissiveSampler, eUv).rgb;
            }
            if (u.pbrFlags.y == 1u && baseColor.a < u.emissiveAlpha.w) { discard; }
            if (u.pbrFlags.y == 0u) { baseColor.a = 1.0; }
        } else if (u.checkerParams.x > 0.5) {
            let tileSize = max(u.checkerParams.y, 0.0001);
            let checkerSum = floor(in.worldPos.x / tileSize) + floor(in.worldPos.y / tileSize);
            let checkerPhase = checkerSum - (floor(checkerSum * 0.5) * 2.0);
            let darkTile = vec3f(0.72, 0.74, 0.76);
            let lightTile = vec3f(0.94, 0.95, 0.96);
            baseColor = vec4f(select(darkTile, lightTile, checkerPhase > 0.5), u.color.a);
        } else if (u.materialParams.x > 0.5) {
            baseColor = textureSample(texColor, texSampler, in.uv) * u.color;
        }
        if (u.materialParams.y > 0.5 || u.pbrFlags.x > 0u) {
            let n = surfaceNormal;
            var accumulated = vec3f(0.0, 0.0, 0.0);
            var stylizedAccents = vec3f(0.0, 0.0, 0.0);
            var weightedLightSum = 0.0;
            var weightedShadowedLightSum = 0.0;
            let lightCount = i32(frame.frameParams.x);
            let debugMode = i32(u.debugParams.x + 0.5);
            let debugLightIndex = i32(u.debugParams.y + 0.5);
            let debugSelectedMesh = u.debugParams.z > 0.5;
            let viewDir = normalize(frame.cameraPosition.xyz - in.worldPos);
            for (var i: i32 = 0; i < lightCount; i = i + 1) {
                let a = frame.lightData[i][0];
                let b = frame.lightData[i][1];
                let c = frame.lightData[i][2];
                let d = frame.lightData[i][3];
                let e = frame.lightData[i][4];
                let f = frame.lightData[i][5];
                let typeValue = c.w;
                var lightVector = vec3f(0.0, 0.0, 0.0);
                var attenuation = 1.0;
                if (typeValue < 0.5 || typeValue > 2.5) {
                    lightVector = normalize(-a.xyz);
                } else if (typeValue < 1.5) {
                    let toLight = a.xyz - in.worldPos;
                    let dist = max(length(toLight), 0.0001);
                    lightVector = toLight / dist;
                    let falloff = max(1.0 - (dist / max(a.w, 0.0001)), 0.0);
                    attenuation = falloff * falloff;
                } else {
                    let right = normalize(c.xyz);
                    let up = normalize(d.xyz);
                    let halfW = d.w * 0.5;
                    let halfH = e.w * 0.5;
                    let centerToFrag = in.worldPos - a.xyz;
                    let localX = clamp(dot(centerToFrag, right), -halfW, halfW);
                    let localY = clamp(dot(centerToFrag, up), -halfH, halfH);
                    let emitPoint = a.xyz + right * localX + up * localY;
                    let toLight = emitPoint - in.worldPos;
                    let dist = max(length(toLight), 0.0001);
                    lightVector = toLight / dist;
        let rectNormal = -normalize(cross(right, up));
                    let facing = max(dot(rectNormal, -lightVector), 0.15);
                    let falloff = max(1.0 - (dist / max(a.w, 0.0001)), 0.0);
                    attenuation = (falloff * falloff) * facing;
                }

                let ndotl = max(dot(n, lightVector), 0.0);
                if (typeValue > 2.5) {
                    let rimBase = 1.0 - max(dot(n, viewDir), 0.0);
                    let rimBand = smoothstep(d.x, d.x + max(d.y, 0.001), rimBase);
                    let directionalMask = smoothstep(0.0, 0.35, max(dot(n, -lightVector), 0.0));
                    stylizedAccents += b.rgb * (rimBand * directionalMask * b.w);
                    continue;
                }
                var shadowFactor = 1.0;
                var projectedShadowDebug = vec4f(1.0, 0.0, 1.0, 0.0);
                let shadowType = i32(shadowFrame.shadowLightData[i][0].y + 0.5);
                if (shadowType == 1) {
                    projectedShadowDebug = sample_projected_shadow_debug(i, in.worldPos);
                    shadowFactor = projectedShadowDebug.x;
                } else if (shadowType == 2) {
                    shadowFactor = sample_point_shadow(i, in.worldPos, a.xyz);
                }
                let lightWeight = b.w * ndotl * attenuation;
                weightedLightSum += lightWeight;
                weightedShadowedLightSum += lightWeight * shadowFactor;
                accumulated += b.rgb * (lightWeight * shadowFactor);
                if (f.x > 0.5) {
                    let halfVector = normalize(lightVector + viewDir + vec3f(0.0001));
                    let specBase = max(dot(n, halfVector), 0.0);
                    let specBand = smoothstep(f.z, f.z + max(f.w, 0.001), specBase);
                    stylizedAccents += e.rgb * (specBand * f.y * attenuation * shadowFactor);
                }

                if (debugSelectedMesh && debugMode > 0 && i == debugLightIndex) {
                    let brightnessDebug = lightWeight * shadowFactor;
                    var bandedDebug = 0.0;
                    if (brightnessDebug > frame.stylizedParams.z) {
                        bandedDebug = 1.0;
                    } else if (brightnessDebug > frame.stylizedParams.y) {
                        bandedDebug = 0.72;
                    } else if (brightnessDebug > frame.stylizedParams.x) {
                        bandedDebug = 0.38;
                    }
                    if (debugMode == 1) {
                        return vec4f(vec3f(shadowFactor), 1.0);
                    } else if (debugMode == 2) {
                        return vec4f(ndotl, shadowFactor, bandedDebug, 1.0);
                    } else if (debugMode == 3) {
                        let compareDepth = projectedShadowDebug.y;
                        let storedDepth = projectedShadowDebug.z;
                        let delta = clamp((compareDepth - storedDepth) * 8.0 + 0.5, 0.0, 1.0);
                        return vec4f(clamp(compareDepth, 0.0, 1.0),
                                     clamp(storedDepth, 0.0, 1.0),
                                     delta,
                                     1.0);
                    } else if (debugMode == 4) {
                        let ambient = frame.frameParams.y;
                        let stylizedTerm = clamp(ambient + (bandedDebug * shadowFactor), 0.0, 1.5) / 1.5;
                        return vec4f(vec3f(stylizedTerm), 1.0);
                    }
                }
            }

            let brightness = max(accumulated.r, max(accumulated.g, accumulated.b));
            var banded = 0.0;
            if (brightness > frame.stylizedParams.z) {
                banded = 1.0;
            } else if (brightness > frame.stylizedParams.y) {
                banded = 0.72;
            } else if (brightness > frame.stylizedParams.x) {
                banded = 0.38;
            }

            var tint = vec3f(1.0, 1.0, 1.0);
            if (brightness > 0.0001) {
                tint = accumulated / brightness;
            }
            let ambient = vec3f(frame.frameParams.y, frame.frameParams.y, frame.frameParams.y);
            var shadowVisibility = 1.0;
            if (weightedLightSum > 0.0001) {
                shadowVisibility = clamp(weightedShadowedLightSum / weightedLightSum, 0.0, 1.0);
            }
            let lit = clamp(ambient + (tint * (banded * frame.stylizedParams.w) * shadowVisibility), vec3f(0.0), vec3f(1.5));
            if (u.pbrFlags.x > 0u) {
                let diffuse = baseColor.rgb * lit * (1.0 - metallic);
                let dielectric = vec3f(0.04);
                let f0 = mix(dielectric, baseColor.rgb, metallic);
                let viewFacing = max(dot(n, normalize(frame.cameraPosition.xyz - in.worldPos)), 0.0);
                let specular = f0 * pow(viewFacing, mix(64.0, 2.0, roughness)) *
                               max(weightedShadowedLightSum, frame.frameParams.y);
                baseColor = vec4f(clamp((diffuse + specular) * occlusion + emissive,
                                       vec3f(0.0), vec3f(8.0)), baseColor.a);
            } else {
                baseColor = vec4f(clamp(baseColor.rgb * lit + stylizedAccents,
                                       vec3f(0.0), vec3f(2.0)), baseColor.a);
            }
        }
        if (in.clusterDebug != 0u) {
            let mode = in.clusterDebug >> 28u;
            let value = in.clusterDebug & 268435455u;
            if (mode == 3u) {
                let error = f32(value) / 255.0;
                return vec4f(error, 0.2, 1.0 - error, 1.0);
            }
            if(mode==4u){
                if(value==3u){return vec4f(1.0,0.15,0.1,1.0);}
                if(value==2u){return vec4f(0.1,0.4,1.0,1.0);}
                if(value==1u){return vec4f(0.1,0.9,0.25,1.0);}
                return vec4f(0.5,0.5,0.5,1.0);
            }
            let hash = value * 1664525u + 1013904223u;
            return vec4f(vec3f(f32(hash & 255u), f32((hash >> 8u) & 255u),
                              f32((hash >> 16u) & 255u)) / 255.0, 1.0);
        }
        return baseColor;
    }

    @fragment
    fn grid_outline_mask() -> @location(0) vec4f { return vec4f(1.0); }
)";
inline std::string_view ProductionMesh3DShaderSource(){return LegacyMaterial;}
