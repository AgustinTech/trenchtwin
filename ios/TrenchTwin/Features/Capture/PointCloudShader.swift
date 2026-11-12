/// Metal source for the capture's point cloud (see `CloudRenderer`). It is compiled when the
/// app first needs it, so building the app doesn't need Xcode's separate Metal toolchain; the
/// GPU tests compile it in the Simulator.
nonisolated enum PointCloudShader {
    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct CloudUniforms {
            float4x4 viewProjection;
            float4 camera;  // xyz: camera position in the world; w: now, in seconds
            float4 wave;    // xyz: where the current scan wave started; w: its age in seconds, < 0 when none
            float4 style;   // x: focal length in pixels; y: how far the camera image is dimmed, 0...1
        };

        // The scan wave runs out over the surface from where the camera pointed.
        constant float waveSpeed = 1.6;   // metres per second
        constant float waveReach = 3.0;   // metres; it fades out on the way
        constant float waveEdge = 0.04;   // metres; the sharp leading edge
        constant float waveTail = 0.30;   // metres; the glow it leaves behind

        // Seen once, a point may be noise: cyan. Seen often, from several positions, it is solid: white.
        constant float3 fresh = float3(0.18, 0.80, 1.00);
        constant float3 solid = float3(1.00, 1.00, 1.00);
        constant float solidAfter = 8.0;  // observations

        // MARK: Camera image

        struct FeedOut {
            float4 position [[position]];
            float2 uv;
        };

        // One triangle that covers the screen.
        vertex FeedOut feedVertex(uint vid [[vertex_id]]) {
            float2 p = float2((vid << 1) & 2, vid & 2);
            FeedOut out;
            out.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
            out.uv = float2(p.x, 1.0 - p.y);
            return out;
        }

        // While recording, the image steps back (darker, less saturated) so the points read on top.
        fragment float4 feedFragment(FeedOut in [[stage_in]],
                                     texture2d<float> source [[texture(0)]],
                                     constant CloudUniforms &u [[buffer(0)]]) {
            constexpr sampler linear(filter::linear, address::clamp_to_edge);
            float4 c = source.sample(linear, in.uv);
            float dim = u.style.y;
            float luma = dot(c.rgb, float3(0.2126, 0.7152, 0.0722));
            float3 rgb = mix(c.rgb, float3(luma), 0.45 * dim) * (1.0 - 0.35 * dim);
            return float4(rgb, c.a);
        }

        // MARK: Points

        struct PointOut {
            float4 position [[position]];
            float size [[point_size]];
            float4 colour;  // premultiplied
        };

        vertex PointOut cloudVertex(uint vid [[vertex_id]],
                                    const device float4 *points [[buffer(0)]],
                                    const device ushort *observations [[buffer(1)]],
                                    constant CloudUniforms &u [[buffer(2)]]) {
            float3 p = points[vid].xyz;
            float age = u.camera.w - points[vid].w;
            float distance = max(metal::distance(p, u.camera.xyz), 0.05);

            float certainty = saturate((float(observations[vid]) - 1.0) / (solidAfter - 1.0));
            float3 colour = mix(fresh, solid, certainty);
            float alpha = mix(0.55, 0.95, certainty);
            alpha *= 1.0 - 0.6 * smoothstep(2.0, 4.0, distance);  // far points recede
            alpha *= smoothstep(0.0, 0.35, age);                   // new points fade in
            // About 6 mm across in the world, so the surface reads as points, not a skin.
            float size = clamp(0.006 * u.style.x / distance, 2.5, 9.0);

            if (u.wave.w >= 0.0) {
                float front = u.wave.w * waveSpeed;
                float x = metal::distance(p, u.wave.xyz) - front;  // > 0: not reached yet
                float edge = x > 0.0 ? exp(-(x * x) / (waveEdge * waveEdge)) : exp(x / waveTail);
                float glow = edge * (1.0 - smoothstep(0.5 * waveReach, waveReach, front));
                colour = mix(colour, solid, glow);
                alpha = max(alpha, glow);
                size *= 1.0 + 0.8 * glow;
            }

            PointOut out;
            out.position = u.viewProjection * float4(p, 1.0);
            out.size = size;
            out.colour = float4(colour * alpha, alpha);
            return out;
        }

        // Round, with a soft rim.
        fragment float4 cloudFragment(PointOut in [[stage_in]], float2 at [[point_coord]]) {
            float r = length(at - 0.5) * 2.0;
            float coverage = 1.0 - smoothstep(0.55, 1.0, r);
            if (coverage <= 0.0) {
                discard_fragment();
            }
            return in.colour * coverage;
        }
        """
}
