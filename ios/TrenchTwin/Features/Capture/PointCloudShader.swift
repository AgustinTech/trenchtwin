/// Metal source for the capture's live view (see `CloudRenderer`): the camera image, the
/// coverage wireframe and the point cloud. It is compiled when the app first needs it, so
/// building the app doesn't need Xcode's separate Metal toolchain; the GPU tests compile it in
/// the Simulator.
nonisolated enum PointCloudShader {
    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct CloudUniforms {
            float4x4 viewProjection;
            float4 camera;     // xyz: camera position in the world; w: now, in seconds
            float4 wave;       // xyz: where the current wave started; w: its age in seconds, < 0 when none
            float4 waveShape;  // x: speed (m/s); y: reach (m); z: leading edge (m); w: glow left behind (m)
            float4 style;      // x: focal length (px); y: camera image dimming, 0...1; z: line half-width (px)
            float4 screen;     // xy: target size (px); z: pixels per pixel of a 3x phone screen
            float4 aim;        // xyz: where the centre of the view meets the surface; w: 1 when known
        };

        // Seen once, a point may be noise: cyan. Seen often, from several positions, it is solid: white.
        constant float3 fresh = float3(0.18, 0.80, 1.00);
        constant float3 solid = float3(0.94, 0.98, 1.00);
        constant float solidAfter = 8.0;  // observations

        // How brightly the wave lights `p`: a sharp leading edge, a softer glow behind it, and
        // nothing once the wave has run its reach.
        static float waveGlow(float3 p, constant CloudUniforms &u) {
            if (u.wave.w < 0.0) {
                return 0.0;
            }
            float front = u.wave.w * u.waveShape.x;
            float x = distance(p, u.wave.xyz) - front;  // > 0: not reached yet
            float edge = x > 0.0 ? exp(-(x * x) / (u.waveShape.z * u.waveShape.z)) : exp(x / u.waveShape.w);
            return edge * (1.0 - smoothstep(0.5 * u.waveShape.y, u.waveShape.y, front));
        }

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
            float alpha = mix(0.5, 0.85, certainty);
            // Just measured: white and bright, cooling to its colour within a second, so the
            // eye sees where the scan is adding points right now.
            float landing = 1.0 - smoothstep(0.0, 0.8, age);
            colour = mix(colour, solid, 0.75 * landing);
            alpha = mix(alpha, 0.9, landing);
            alpha *= 1.0 - 0.7 * smoothstep(1.5, 4.0, distance);  // far points recede
            // While recording, the points around where the camera points stand out and the rest
            // step back, as the lines do.
            float focus = u.aim.w > 0.0 ? 1.0 - smoothstep(0.8, 2.0, metal::distance(p, u.aim.xyz)) : 1.0;
            alpha *= mix(1.0, mix(0.5, 1.0, focus), u.style.y);
            alpha *= smoothstep(0.0, 0.15, age);                   // new points fade in
            // About 4.5 mm across in the world: fine grain that reads as a measured surface.
            float size = clamp(0.0045 * u.style.x / distance, 2.0, 7.0);

            float glow = waveGlow(p, u);
            colour = mix(colour, solid, glow);
            alpha = max(alpha, glow);
            size *= 1.0 + 0.8 * glow;

            PointOut out;
            // Four centimetres toward the camera, along the line of sight: the same place on
            // screen, but a point on a surface isn't hidden by that surface's own mesh, while a
            // point behind a nearer surface is.
            float3 q = p + normalize(u.camera.xyz - p) * 0.04;
            out.position = u.viewProjection * float4(q, 1.0);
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

        // MARK: Coverage wireframe

        // The surface ARKit reconstructs, drawn into depth only, so lines behind a surface are hidden.
        vertex float4 meshDepthVertex(uint vid [[vertex_id]],
                                      const device float4 *vertices [[buffer(0)]],
                                      constant CloudUniforms &u [[buffer(2)]]) {
            return u.viewProjection * float4(vertices[vid].xyz, 1.0);
        }

        struct LineOut {
            float4 position [[position]];
            float across;     // pixels from the centre of the line
            float halfWidth;  // pixels
            float halo;       // 0...1
            float4 colour;    // premultiplied
        };

        // Lines in focus, around where the camera points, glow cyan; the rest stay a quiet white.
        constant float3 scanning = float3(0.36, 0.84, 1.00);
        constant float3 quiet = float3(0.90, 0.95, 1.00);
        constant float settledOpacity = 0.3;  // CoverageGlow.settled

        // Each edge is a quad facing the screen, a fixed number of pixels wide whatever its
        // distance, with room either side for anti-aliasing and the glow.
        vertex LineOut lineVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                  const device float4 *vertices [[buffer(0)]],
                                  const device uint2 *edges [[buffer(1)]],
                                  constant CloudUniforms &u [[buffer(2)]],
                                  constant float4 &patch [[buffer(3)]]) {
            uint2 e = edges[iid];
            bool atB = vid >= 2;
            float side = (vid & 1) ? 1.0 : -1.0;
            float3 a = vertices[e.x].xyz;
            float3 b = vertices[e.y].xyz;
            // A centimetre toward the camera, so a line wins the depth test against its own surface.
            a += normalize(u.camera.xyz - a) * 0.01;
            b += normalize(u.camera.xyz - b) * 0.01;
            float4 ca = u.viewProjection * float4(a, 1.0);
            float4 cb = u.viewProjection * float4(b, 1.0);

            LineOut out;
            if (ca.w < 0.02 || cb.w < 0.02) {  // touches the camera plane: skip it
                out.position = float4(2.0, 2.0, 2.0, 1.0);
                out.across = 0.0;
                out.halfWidth = 0.0;
                out.halo = 0.0;
                out.colour = float4(0.0);
                return out;
            }
            float2 halfScreen = 0.5 * u.screen.xy;
            float2 sa = ca.xy / ca.w * halfScreen;
            float2 sb = cb.xy / cb.w * halfScreen;
            float2 dir = sb - sa;
            float len = length(dir);
            dir = len > 1e-4 ? dir / len : float2(1.0, 0.0);
            float2 normal = float2(-dir.y, dir.x);

            float3 p = atB ? b : a;
            float4 clip = atB ? cb : ca;
            float distance = metal::distance(p, u.camera.xyz);

            // patch.x: the patch's glow (CoverageGlow): 0 when new, 1 while ARKit refines it,
            // settling to 0.3 once the camera has moved on.
            float opacity = patch.x;
            float appeared = saturate(opacity / settledOpacity);  // new pieces fade in
            float refining = saturate((opacity - settledOpacity) / (1.0 - settledOpacity));
            // A soft spotlight on where the camera points, only while recording (the dimming
            // follows recording, easing in and out).
            float spot = u.aim.w > 0.0 ? 1.0 - smoothstep(0.35, 1.2, metal::distance(p, u.aim.xyz)) : 0.0;
            spot *= u.style.y;
            float focus = max(spot, 0.12 * refining);
            float wave = waveGlow(p, u);

            float3 colour = mix(mix(quiet, scanning, focus), solid, wave);
            float alpha = appeared * mix(0.16, 0.75, focus);
            alpha = max(alpha, 0.9 * wave * appeared);
            alpha *= smoothstep(0.12, 0.4, distance);            // right in front of the lens: clutter
            alpha *= 1.0 - 0.7 * smoothstep(2.0, 5.0, distance);  // far lines recede
            // Edges a few pixels long (far away, or seen edge-on) would only add noise.
            float k = u.screen.z;
            alpha *= smoothstep(5.0 * k, 16.0 * k, len);

            float halfWidth = u.style.z * (1.0 + 0.6 * wave);
            float halo = max(0.6 * spot, wave);
            float extent = halfWidth * (1.0 + 3.0 * halo) + 1.0;

            out.position = clip;
            out.position.xy += normal * side * extent / halfScreen * clip.w;
            out.across = side * extent;
            out.halfWidth = halfWidth;
            out.halo = halo;
            out.colour = float4(colour * alpha, alpha);
            return out;
        }

        // A crisp core, anti-aliased over one pixel, inside a soft glow.
        fragment float4 lineFragment(LineOut in [[stage_in]]) {
            float d = abs(in.across);
            float core = saturate(in.halfWidth + 0.5 - d);
            float glowWidth = max(in.halfWidth * 3.0, 1.0);
            float glow = 0.4 * in.halo * exp(-(d * d) / (glowWidth * glowWidth));
            float coverage = core + glow * (1.0 - core);
            if (coverage <= 0.002) {
                discard_fragment();
            }
            return in.colour * coverage;
        }
        """
}
