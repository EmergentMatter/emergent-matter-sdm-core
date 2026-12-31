// software_defined_matter/glsl/lib.glsl
//
// GLSL counterparts of the JAX SDF library. Each function is a direct
// translation of its Python sibling in
//   - software_defined_matter.sdf.sdf_shapes
//   - software_defined_matter.sdf.sdf_ops
//   - software_defined_matter.sdf.transforms
// Semantics must stay in lockstep with the Python so the parity test
// (JAX-on-CPU vs GLSL-on-headless-GL) passes within float32 tolerance.
//
// Conventions
// -----------
// * 3-D primitives operate on vec3, 2-D primitives on vec2.
// * Per-axis vectors that Python keeps as flat (D,) arrays (box half-extents,
//   capsule endpoints, TPMS n_periods, ...) become vec2 or vec3 here.
// * No precision qualifiers; the surrounding shader chooses (highp for
//   ray-march, mediump for normals).
// * Helpers _length / _dot2 / _clamp / _mix / _sign from the Python helpers
//   map to built-ins (length, dot, clamp, mix, sign).

#ifndef SDM_GLSL_LIB
#define SDM_GLSL_LIB

// Max polygon vertex count in the scene. GLSL array-typed function
// parameters need a compile-time size, so a single sdf_polygon_2d helper is
// sized to the largest polygon and each per-node V[] is padded up to it (the real
// vertex count is passed as `n`; padding entries are never read). The emitter
// overrides this by prepending a `#define SDM_POLY_MAX_N <max>` to lib_source;
// this fallback keeps the file self-compilable for tooling / editors.
#ifndef SDM_POLY_MAX_N
#define SDM_POLY_MAX_N 3
#endif


// ===========================================================================
// Scene helpers
// ===========================================================================

// Signed distance to the half-space in front of the plane {x : dot(x, cn) = co}.
// `max(field, sdm_cut_plane(...))` therefore keeps only the geometry BEHIND the
// plane, which is a cutaway view.
//
// The query point is a separate argument from the field's own point so a caller
// can cut in a different frame than it evaluates in. `sdf_scene_rcut` passes `p`
// for both, which is the world-space cutaway.
float sdm_cut_plane(vec3 q, vec3 cn, float co) {
    return dot(q, cn) - co;
}


// ===========================================================================
// CSG boolean operations
// ===========================================================================

float op_union(float d1, float d2)     { return min(d1, d2); }
float op_subtract(float d1, float d2)  { return max(d1, -d2); }
float op_intersect(float d1, float d2) { return max(d1, d2); }

float op_smooth_union(float d1, float d2, float k) {
    // k <= 0 is the hard boolean; dividing by it would give NaN where the
    // children tie. Mirrors ops._blend_k.
    if (k <= 0.0) return min(d1, d2);
    float h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

float op_smooth_subtract(float d1, float d2, float k) {
    if (k <= 0.0) return max(d1, -d2);
    float h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0);
    return mix(d1, -d2, h) + k * h * (1.0 - h);
}

float op_smooth_intersect(float d1, float d2, float k) {
    if (k <= 0.0) return max(d1, d2);
    float h = clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) + k * h * (1.0 - h);
}


// ===========================================================================
// Distance modifiers (operate on the scalar distance)
// ===========================================================================

float op_round(float d, float r)          { return d - r; }
float op_onion(float d, float thickness)  { return abs(d) - thickness; }


// ===========================================================================
// Coordinate transforms (operate on the input point)
// ===========================================================================

vec3 tf_translate3(vec3 p, vec3 t) { return p - t; }
vec2 tf_translate2(vec2 p, vec2 t) { return p - t; }

vec3 tf_scale3(vec3 p, float s) { return p / s; }
vec2 tf_scale2(vec2 p, float s) { return p / s; }

vec3 tf_rotate_x(vec3 p, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec3(p.x, c * p.y - s * p.z, s * p.y + c * p.z);
}

vec3 tf_rotate_y(vec3 p, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

vec3 tf_rotate_z(vec3 p, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

vec3 tf_rotate_matrix(vec3 p, mat3 R) {
    // Python: p @ R.T  (row-vector p times R-transpose)
    //       == (R @ p^T)^T = R * p  when reading p as a column vector.
    return R * p;
}

vec3 tf_canonical_sector_fold(vec3 p, float n_sectors) {
    // Fold the query azimuth into [0, 2*pi/n_sectors), so an N-fold symmetric
    // shape is one child evaluation instead of N.
    //
    // GLSL mod(x, y) is x - y*floor(x/y), which lands in [0, y) for y > 0 even
    // when x is negative. That matches jnp.mod, so this agrees with
    // transforms.tf_canonical_sector_fold.
    float sector = 6.28318530717958647692 / n_sectors;
    float theta = mod(atan(p.y, p.x), sector);
    float r = length(p.xy);
    return vec3(r * cos(theta), r * sin(theta), p.z);
}

vec3 tf_canonical_sector_fold_c(vec3 p, float n_sectors, float phase_frac) {
    // The centered wedge, [-sector/2, sector/2), offset by phase_frac of one
    // sector. See transforms.tf_canonical_sector_fold(centered=True).
    float sector = 6.28318530717958647692 / n_sectors;
    float theta = mod(atan(p.y, p.x) - phase_frac * sector + 0.5 * sector,
                      sector) - 0.5 * sector;
    float r = length(p.xy);
    return vec3(r * cos(theta), r * sin(theta), p.z);
}

vec3 tf_reflect_plane(vec3 p, vec3 n, vec3 o) {
    // Reflect p across the plane through o with normal n. n need not be unit.
    // A zero n has no plane to reflect about and degenerates to the identity,
    // matching transforms.reflect_plane.
    float len = length(n);
    vec3 u = n / (len > 0.0 ? len : 1.0);
    return p - 2.0 * dot(p - o, u) * u;
}

vec2 tf_reflect_plane2(vec2 p, vec2 n, vec2 o) {
    float len = length(n);
    vec2 u = n / (len > 0.0 ? len : 1.0);
    return p - 2.0 * dot(p - o, u) * u;
}

vec3 op_repeat_finite3(vec3 p, float c, vec3 l) {
    return p - c * clamp(round(p / c), -l, l);
}

vec2 op_repeat_finite2(vec2 p, float c, vec2 l) {
    return p - c * clamp(round(p / c), -l, l);
}


// ===========================================================================
// op_elongate (modifier with point reshuffle)
// ===========================================================================
// Used as: child(op_elongate3(p, h)) in the generated scene.

vec3 op_elongate3(vec3 p, vec3 h) { return p - clamp(p, -h, h); }
vec2 op_elongate2(vec2 p, vec2 h) { return p - clamp(p, -h, h); }

// Quilez's exact core term, mirroring ops.op_elongate: inside the stretched
// core the child sees its own origin, so add how far p is inside the core,
// only where the child's value d is negative.
float op_elongate_finish3(float d, vec3 p, vec3 h) {
    vec3 e = abs(p) - h;
    return d + ((d < 0.0) ? min(max(e.x, max(e.y, e.z)), 0.0) : 0.0);
}
float op_elongate_finish2(float d, vec2 p, vec2 h) {
    vec2 e = abs(p) - h;
    return d + ((d < 0.0) ? min(max(e.x, e.y), 0.0) : 0.0);
}


// ===========================================================================
// Deformations (also point reshuffles; child(...) is called by the scene)
// ===========================================================================

vec3 op_twist(vec3 p, float k) {
    float c = cos(k * p.y);
    float s = sin(k * p.y);
    return vec3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
}

vec3 op_bend(vec3 p, float k) {
    float c = cos(k * p.x);
    float s = sin(k * p.x);
    return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}


// The two interpolated twists below share a Hermite profile and a Z-rotation,
// and both are written out INLINE rather than factored into helpers. The GLSL
// library is a published surface -- every consumer that transpiles it must
// carry a twin per function -- so a two-line helper taxes every downstream
// repo permanently to save four lines here. The Python side factors them
// (`_hermite_ramp`, `_rotate_z`), where the helpers are private and free.

vec3 op_twist_radial(vec3 p, float r0, float r1, float a0, float a1) {
    // Rotation about Z interpolated over cylindrical radius (Hermite profile,
    // a BCM-style bend stand-in). Mirrors ops.op_twist_radial.
    //
    // SIGN: the angle is NEGATED, so positive a0/a1 read counter-clockwise
    // from +Z. op_twist_linear does NOT negate; the two disagree on purpose.
    float t = clamp((length(p.xy) - r0) / (r1 - r0), 0.0, 1.0);
    float w = t * t * (3.0 - 2.0 * t);
    float a = -(a0 + (a1 - a0) * w);
    float c = cos(a);
    float s = sin(a);
    return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

vec3 op_taper_linear(vec3 p, float z0, float z1, float s0, float s1) {
    // XY scale ramped linearly along Z: s0 up to z0, s1 from z1 on. The query's
    // XY is divided by it, so the material grows by it. Mirrors ops.op_taper_linear.
    float t = clamp((p.z - z0) / (z1 - z0), 0.0, 1.0);
    float s = s0 + (s1 - s0) * t;
    return vec3(p.x / s, p.y / s, p.z);
}

float op_taper_linear_scale(float s0, float s1) {
    // min(s0, s1, 1), which removes the taper's 1/s stretch. The scene
    // multiplies the child's value by it. Mirrors ops.taper_linear_scale.
    return min(min(s0, s1), 1.0);
}

vec3 op_shear_linear(vec3 p, vec2 uAxis, float u0, float u1,
                     float dz0, float dz1) {
    // Clamped linear ramp SHEAR along +Z: the child's material at height z
    // appears at z + rise(u), so the query is pulled down by the rise. Linear,
    // not Hermite: a plate climbing between two rings is a straight ramp.
    // Mirrors ops.op_shear_linear.
    // Guard zero exactly as the JAX evaluator does. GLSL normalize(vec2(0))
    // is undefined and otherwise turns a schema-valid node into NaNs.
    vec2 ax = uAxis / max(length(uAxis), 1e-30);
    float t = clamp((dot(p.xy, ax) - u0) / (u1 - u0), 0.0, 1.0);
    float rise = dz0 + (dz1 - dz0) * t;
    return vec3(p.x, p.y, p.z - rise);
}

float op_shear_linear_scale(float u0, float u1, float dz0, float dz1) {
    // The reciprocal of the shear's largest singular value; the scene
    // multiplies the child's value by it. Mirrors ops.shear_linear_scale.
    float k = (dz1 - dz0) / (u1 - u0);
    return 2.0 / (abs(k) + sqrt(k * k + 4.0));
}

vec3 op_twist_linear(vec3 p, vec2 uAxis, float u0, float u1,
                     float a0, float a1) {
    // Rotation about Z interpolated over a signed LINEAR coordinate: the
    // sibling of op_twist_radial for a shape whose two welded boundaries sit
    // at the same radius on opposite sides (a full-diameter crossing plate:
    // one rim edge on ring s, the opposite edge on ring s+1). Same Hermite
    // profile, same BCM stand-in argument. Mirrors ops.op_twist_linear.
    //
    // SIGN: QUERY SPACE, matching rotate_z: an end angle A turns that end by
    // MINUS A about +Z. op_twist_radial negates and this does not; the two
    // deforms disagree deliberately, because a twist_linear's ends are
    // normally driven by the very params that rotate_z the bodies it welds
    // between. See ops.op_twist_linear for the argument and the live bug
    // (2026-08-15) that forced the choice.
    vec2 ax = normalize(uAxis);
    float t = clamp((dot(p.xy, ax) - u0) / (u1 - u0), 0.0, 1.0);
    float w = t * t * (3.0 - 2.0 * t);
    float a = a0 + (a1 - a0) * w;
    float c = cos(a);
    float s = sin(a);
    return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}


// ===========================================================================
// Loft helpers  (semantics mirrored from sdf_ops.loft / loft_shape)
// ===========================================================================

float sdm_pchip_tan(float dl, float dm, float dr, float hl, float hr) {
    // Monotone (Fritsch-Carlson) Hermite tangent at the middle node, and the
    // reason a loft can be smooth without going non-manifold: a Catmull-Rom
    // loft rings past the section values and the bulge self-intersects, where
    // PCHIP cannot overshoot. Mirrors ops._pchip_tan_arr term for term,
    // including the order of the two end overrides: hl == 0 loses to hr == 0,
    // exactly as that function's chained wheres resolve.
    //
    // Every divide is guarded by substituting 1.0 for a zero denominator
    // rather than by branching around it. The guarded value is discarded in
    // the same cases the guard fires, so the substitute never reaches the
    // result, and GLSL leaves x/0.0 undefined rather than infinite.
    float sl = (dm - dl) / ((hl != 0.0) ? hl : 1.0);
    float sr = (dr - dm) / ((hr != 0.0) ? hr : 1.0);
    float w1 = 2.0 * hr + hl;
    float w2 = hr + 2.0 * hl;
    float denom = w1 / ((sl != 0.0) ? sl : 1.0) + w2 / ((sr != 0.0) ? sr : 1.0);
    float m = (sl * sr > 0.0) ? (w1 + w2) / ((denom != 0.0) ? denom : 1.0) : 0.0;
    if (hl == 0.0) m = sr;
    if (hr == 0.0) m = sl;
    return m;
}

vec2 sdm_pchip_tan2(vec2 dl, vec2 dm, vec2 dr, float hl, float hr) {
    // The vec2 form is a pair of scalar tangents and not a vector-valued
    // formula, because ops._pchip_tan_arr broadcasts over the trailing axis:
    // x and y are monotone independently.
    return vec2(sdm_pchip_tan(dl.x, dm.x, dr.x, hl, hr),
                sdm_pchip_tan(dl.y, dm.y, dr.y, hl, hr));
}

float sdm_loft_cap(float d2d, float z, float zc, float h) {
    // Combine the interpolated 2-D field with the axial span cap. Same
    // rounded-box combine ops.loft ends on, so a point outside both the
    // profile and the span measures the diagonal rather than the larger
    // of the two.
    vec2 w = vec2(d2d, abs(z - zc) - h);
    return min(max(w.x, w.y), 0.0) + length(max(w, vec2(0.0)));
}


// ===========================================================================
// Sweep helpers  (semantics mirrored from sdf_ops.sweep)
// ===========================================================================
// The nearest-segment search itself is emitted per node (its frame arrays are
// that node's data, baked from the path at emit time) or read from the table
// below; only the arithmetic every sweep shares lives here.

vec2 sdm_sweep_joint(vec2 uv, float over, bool end_cap) {
    // Ball joint at an interior vertex (mirrors ops._sweep_joint): past the
    // segment end, scale the profile-plane query out to the hypotenuse of
    // its radius and the axial overshoot, so the segment ends in a sphere-
    // swept copy of its profile. A true open end (`end_cap`) and an interior
    // foot (`over <= 0`) pass through. On the tangent line itself the
    // query has no direction and goes out along +u.
    if (over <= 0.0 || end_cap) return uv;
    float n = length(uv);
    float m = sqrt(n * n + over * over);
    return (n > 1e-9) ? uv * (m / n) : vec2(m, 0.0);
}

float sdm_sweep_finish(float d2d, float cap) {
    // Combine the profile distance in the chosen segment's cross-section
    // with the exterior overshoot past an open cap, or -1.0e9 otherwise.
    // Interior distances to finite cap faces are applied by the caller,
    // independently of the nearest segment. Mirrors ops.sweep's d_ax.
    vec2 w = vec2(d2d, cap);
    return length(max(w, vec2(0.0))) + min(max(w.x, w.y), 0.0);
}

vec3 sdm_sweep_cap_query(vec3 p, vec3 origin, vec3 t, vec3 n, vec3 b) {
    vec3 delta = p - origin;
    return vec3(dot(delta, n), dot(delta, b), dot(delta, t));
}

float sdm_sweep_cap_distance(float profile, vec3 cap, float overshoot, float nearest) {
    // Finite face intersected with the endpoint segment's nearest region.
    // Half the difference of segment distances is a 1-Lipschitz bound on
    // distance to that region. Mirrors the hidden-cap guard in ops.sweep.
    float segment = length(vec3(cap.xy, overshoot));
    float hidden = max(0.5 * (segment - nearest), 0.0);
    return max(length(vec2(max(profile, 0.0), cap.z)), hidden);
}


// ===========================================================================
// 3-D exact primitives  (Inigo Quilez)
// ===========================================================================

float sdf_sphere(vec3 p, float r) {
    return length(p) - r;
}

float sdf_box(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdf_round_box(vec3 p, vec3 b, float r) {
    vec3 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

float sdf_box_frame(vec3 p, vec3 b, float e) {
    vec3 p2 = abs(p) - b;
    vec3 q = abs(p2 + e) - e;
    float d1 = length(max(vec3(p2.x, q.y, q.z), 0.0)) + min(max(p2.x, max(q.y, q.z)), 0.0);
    float d2 = length(max(vec3(q.x, p2.y, q.z), 0.0)) + min(max(q.x, max(p2.y, q.z)), 0.0);
    float d3 = length(max(vec3(q.x, q.y, p2.z), 0.0)) + min(max(q.x, max(q.y, p2.z)), 0.0);
    return min(d1, min(d2, d3));
}

float sdf_torus(vec3 p, vec2 t) {
    // t = [major_radius, minor_radius]
    vec2 q = vec2(length(p.xy) - t.x, p.z);
    return length(q) - t.y;
}

float sdf_capped_torus(vec3 p, vec2 sc, float ra, float rb) {
    // sc = [sin, cos] of the half-aperture from +Y; only its direction counts.
    // The guard matches _unit in JAX: normalize(vec2(0)) is undefined.
    // Distance to the nearest centreline point rather than IQ's expanded
    // sqrt, which goes negative on the centreline. Mirrors
    // sdf_shapes.capped_torus.
    vec2 u = sc / max(length(sc), 1e-30);
    float px = abs(p.x);
    vec2 pxy = vec2(px, p.y);
    float d = (u.y * px > u.x * p.y)
        ? length(vec3(pxy - ra * u, p.z))
        : length(vec2(length(pxy) - ra, p.z));
    return d - rb;
}

float sdf_helix(vec3 p, float major_r, float pitch, float r, float n_turns,
                float phase, float handedness) {
    // Circular tube wound about +Z, band centred on z=0 and cut flat at
    // |z| = n_turns*|pitch|/2. Mirrors sdf_shapes.helix() term for term.
    // Nearest turn crossing this azimuth. z0 shifted by whole pitches leaves
    // the candidate set unchanged, so this is continuous across atan2's cut.
    // 2*pi = 6.28318530717958647
    float z0 = handedness * pitch * (atan(p.y, p.x) - phase) / 6.28318530717958647;
    float z_h = z0 + pitch * floor((p.z - z0) / pitch + 0.5);

    float d_radial = length(p.xy) - major_r;
    // cos(lead angle): rescales the axial offset into a true perpendicular
    // offset from the turn's tangent line.
    float lead = 6.28318530717958647 * major_r;
    float cos_lambda = lead / sqrt(lead * lead + pitch * pitch);
    float d_tube = length(vec2(d_radial, (p.z - z_h) * cos_lambda)) - r;

    // Bound on the rate of climb over the wall shell, so the value stays a
    // distance inside the winding radius. Derivation in sdf_shapes.helix().
    float h_axial = pitch / 6.28318530717958647;
    float inner_r = max(major_r - r, 1e-6);
    float k_wall = max(cos_lambda * sqrt(1.0 + (h_axial / inner_r) * (h_axial / inner_r)), 1.0);

    // The z-slab is an exact plane distance; only the tube term is scaled.
    return max(d_tube / k_wall, abs(p.z) - 0.5 * n_turns * abs(pitch));
}

float sdf_screw_thread(vec3 p, float r_root, float depth, float pitch,
                       float width, float n_turns, float phase,
                       float handedness, float flank_deg) {
    // Truncated-V helical thread. Mirrors sdf_shapes.screw_thread term for term.
    float r = length(p.xy);
    float theta = (r > 0.0) ? atan(p.y, p.x) : 0.0;
    float u = p.z - handedness * pitch * (theta - phase) / 6.28318530717958647;
    u = u - pitch * floor(u / pitch + 0.5);
    float lead = 6.28318530717958647 * r;
    u = u * lead / sqrt(lead * lead + pitch * pitch);

    float s = r - r_root;
    float half_w = 0.5 * width;
    float a = radians(0.5 * flank_deg);
    float sa = sin(a);
    float ca = cos(a);
    const float PI = 3.141592653589793;

    // Tightened bore cutoff and sign-split radial envelope mirroring
    // sdf_shapes.screw_thread term for term.
    float h_abs = abs(pitch) / 6.28318530717958647;
    float half_pos = max(half_w, 0.0);
    float r1 = ((1.0 + sa) * r_root + ca * half_pos) / (1.0 + sa + PI * ca);
    float r2 = r_root - ca * max(PI * h_abs - half_pos, 0.0) / (1.0 + sa);
    float r_lo = min(r_root, max(r1, r2));
    for (int it = 0; it < 2; ++it) {
        float slope = PI * h_abs / sqrt(r_lo * r_lo + h_abs * h_abs);
        float r_next = ((1.0 + sa) * r_root + ca * half_pos) / (1.0 + sa + ca * slope);
        r_lo = min(r_root, max(r_lo, r_next));
    }

    float ratio0 = h_abs / sqrt(r_lo * r_lo + h_abs * h_abs);
    float m0 = sa + ca * PI * ratio0 * ratio0 * ratio0;
    float k0 = max(1.0, sqrt(m0 * m0 + ca * ca));
    float inv_k0 = 1.0 / k0;

    float ratioR = h_abs / sqrt(r_root * r_root + h_abs * h_abs);
    float mr = sa + ca * PI * ratioR * ratioR * ratioR;
    float kr = max(1.0, sqrt(mr * mr + ca * ca));
    float inv_kr = 1.0 / kr;

    float flank_raw = sa * s + ca * (abs(u) - half_w);
    float f_pos_base = flank_raw * inv_k0;
    float f_neg_base = flank_raw * inv_kr;

    float r_mid = 0.5 * (r_lo + r_root);
    float r_k1 = max(r_root, 2.5 * h_abs);
    float r_k2 = max(r_root, 7.0 * h_abs);

    float ratio_mid = h_abs / sqrt(r_mid * r_mid + h_abs * h_abs);
    float m_mid = sa + ca * PI * ratio_mid * ratio_mid * ratio_mid;
    float k_mid = max(1.0, sqrt(m_mid * m_mid + ca * ca));

    float ratio_k1 = h_abs / sqrt(r_k1 * r_k1 + h_abs * h_abs);
    float m_k1 = sa + ca * PI * ratio_k1 * ratio_k1 * ratio_k1;
    float k_k1 = max(1.0, sqrt(m_k1 * m_k1 + ca * ca));

    float ratio_k2 = h_abs / sqrt(r_k2 * r_k2 + h_abs * h_abs);
    float m_k2 = sa + ca * PI * ratio_k2 * ratio_k2 * ratio_k2;
    float k_k2 = max(1.0, sqrt(m_k2 * m_k2 + ca * ca));

    float flank;
    if (flank_raw >= 0.0) {
        float g_pos = f_pos_base;
        float c_mid = max(m0 - m_mid, 0.0) * inv_k0;
        float h_mid = min(flank_raw * (1.0 / k_mid), f_pos_base + c_mid * max(r - r_mid, 0.0));
        if (r > r_mid && h_mid >= g_pos) g_pos = h_mid;

        float c_r = max(m0 - mr, 0.0) * inv_k0;
        float h_r = min(flank_raw * inv_kr, f_pos_base + c_r * max(r - r_root, 0.0));
        if (r > r_root && h_r >= g_pos) g_pos = h_r;

        float c_k1 = max(m0 - m_k1, 0.0) * inv_k0;
        float h_k1 = min(flank_raw * (1.0 / k_k1), f_pos_base + c_k1 * max(r - r_k1, 0.0));
        if (r > r_k1 && h_k1 >= g_pos) g_pos = h_k1;

        float c_k2 = max(m0 - m_k2, 0.0) * inv_k0;
        float h_k2 = min(flank_raw * (1.0 / k_k2), f_pos_base + c_k2 * max(r - r_k2, 0.0));
        if (r > r_k2 && h_k2 >= g_pos) g_pos = h_k2;

        flank = g_pos;
    } else {
        float g_neg = f_neg_base;
        float c_neg = (mr + sa) * inv_kr;

        float h_k1 = max(flank_raw * (1.0 / k_k1), f_neg_base - c_neg * max(r - r_k1, 0.0));
        if (r > r_k1 && h_k1 <= g_neg) g_neg = h_k1;

        float h_k2 = max(flank_raw * (1.0 / k_k2), f_neg_base - c_neg * max(r - r_k2, 0.0));
        if (r > r_k2 && h_k2 <= g_neg) g_neg = h_k2;

        flank = g_neg;
    }

    float d = max(-s, flank);
    d = max(d, s - depth);
    return max(d, abs(p.z) - 0.5 * n_turns * abs(pitch));
}

float sdf_link(vec3 p, float le, float r1, float r2) {
    vec3 q = vec3(p.x, max(abs(p.y) - le, 0.0), p.z);
    return length(vec2(length(q.xy) - r1, q.z)) - r2;
}

float sdf_cone(vec3 p, vec2 c, float h) {
    // c = [sin(angle), cos(angle)]
    vec2 q_vec = h * vec2(c.x / c.y, -1.0);
    vec2 w = vec2(length(p.xy), p.z);
    vec2 a = w - q_vec * clamp(dot(w, q_vec) / dot(q_vec, q_vec), 0.0, 1.0);
    vec2 b = w - q_vec * vec2(clamp(w.x / q_vec.x, 0.0, 1.0), 1.0);
    float k = sign(q_vec.y);
    float d = min(dot(a, a), dot(b, b));
    float s = max(k * (w.x * q_vec.y - w.y * q_vec.x),
                  k * (w.y - q_vec.y));
    return sqrt(d) * sign(s);
}

float sdf_plane(vec3 p, vec3 n, float h) {
    // Rescale before squaring: a representable normal can have a squared
    // length that underflows or overflows. Mirror sdf_shapes.plane.
    float scale = max(max(abs(n.x), abs(n.y)), abs(n.z));
    if (scale == 0.0) return h / 1e-30;
    vec3 scaled_n = n / scale;
    return (dot(p, scaled_n) + h / scale) / length(scaled_n);
}

float sdf_hex_prism(vec3 p, vec2 h) {
    // h = [hex_radius, half_height]
    vec3 k = vec3(-0.8660254, 0.5, 0.57735);
    vec3 p2 = abs(p);
    vec2 pxy = p2.xy;
    pxy = pxy - 2.0 * min(dot(k.xy, pxy), 0.0) * k.xy;
    vec2 d = vec2(
        length(pxy - vec2(clamp(pxy.x, -k.z * h.x, k.z * h.x), h.x)) * sign(pxy.y - h.x),
        p2.z - h.y
    );
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

float sdf_tri_prism(vec3 p, vec2 h) {
    // h = [triangle_radius, half_height]
    vec3 q = abs(p);
    return max(q.z - h.y,
               max(q.x * 0.866025 + p.y * 0.5, -p.y) - h.x * 0.5);
}

float sdf_capsule(vec3 p, vec3 a, vec3 b, float r) {
    vec3 pa = p - a;
    vec3 ba = b - a;
    float ba2 = dot(ba, ba);
    // Match the JAX point-distance branch at coincident endpoints.
    float h = clamp(dot(pa, ba) / ((ba2 > 0.0) ? ba2 : 1.0), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

float sdf_capped_cylinder(vec3 p, float h, float r) {
    vec2 d = vec2(abs(length(p.xy)) - r, abs(p.z) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

float sdf_rounded_cylinder(vec3 p, float ra, float rb, float h) {
    vec2 d = vec2(length(p.xy) - 2.0 * ra + rb, abs(p.z) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - rb;
}

float sdf_capped_cone(vec3 p, float h, float r1, float r2) {
    vec2 q = vec2(length(p.xy), p.z);
    vec2 k1 = vec2(r2, h);
    vec2 k2 = vec2(r2 - r1, 2.0 * h);
    vec2 ca = vec2(q.x - min(q.x, q.y < 0.0 ? r1 : r2),
                   abs(q.y) - h);
    vec2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    float s = ((cb.x < 0.0) && (ca.y < 0.0)) ? -1.0 : 1.0;
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

float sdf_solid_angle(vec3 p, vec2 c, float ra) {
    // c = [sin, cos] of the half-angle from +Z; only its direction counts.
    // Guarded as in sdf_capped_torus. Mirrors sdf_shapes.solid_angle.
    vec2 u = c / max(length(c), 1e-30);
    vec2 q = vec2(length(p.xy), p.z);
    float l = length(q) - ra;
    float m = length(q - u * clamp(dot(q, u), 0.0, ra));
    return max(l, m * sign(u.y * q.x - u.x * q.y));
}

float sdf_cut_sphere(vec3 p, float r, float h) {
    float w = sqrt(r * r - h * h);
    vec2 q = vec2(length(p.xy), p.z);
    float s = max((h - r) * q.x * q.x + w * w * (h + r - 2.0 * q.y),
                  h * q.x - w * q.y);
    if (s < 0.0)    return length(q) - r;
    if (q.x < w)    return h - q.y;
    return length(q - vec2(w, h));
}

float sdf_ellipsoid(vec3 p, vec3 r) {
    // Conservative bound, not IQ's k0*(k0-1)/k1: that form over-reports near
    // the surface once the ellipsoid is eccentric, which makes sphere tracing
    // overshoot, and it evaluates 0/0 at the centre. Same zero level set.
    return (length(p / r) - 1.0) * min(r.x, min(r.y, r.z));
}

float sdf_octahedron(vec3 p, float s) {
    // Port of IQ's sdOctahedron; must stay in lockstep with sdf_shapes.octahedron.
    vec3 p2 = abs(p);
    float m = p2.x + p2.y + p2.z - s;
    bool cond_a = 3.0 * p2.x < m;
    bool cond_b = 3.0 * p2.y < m;
    bool cond_c = 3.0 * p2.z < m;
    // Fold into a canonical face frame: q = p.xyz / p.yzx / p.zxy.
    vec3 q;
    if (cond_a) {
        q = p2;
    } else if (cond_b) {
        q = vec3(p2.y, p2.z, p2.x);
    } else {
        q = vec3(p2.z, p2.x, p2.y);
    }
    float k = clamp(0.5 * (q.z - q.y + s), 0.0, s);
    float face_dist = length(vec3(q.x, q.y - s + k, q.z - k));
    // Signed-core early-out: without this the interior stays positive.
    float core = m * 0.57735027;
    return (cond_a || cond_b || cond_c) ? face_dist : core;
}

float sdf_pyramid(vec3 p, float h) {
    // Port of sdf_shapes.pyramid: Quilez's sdPyramid for the four slanted
    // faces, then the nearer of that and the base square (#30), with his sign.
    float m2 = h * h + 0.25;
    float px = abs(p.x);
    float py = p.y;
    float pz = abs(p.z);
    bool swap_xz = pz > px;
    float sx = (swap_xz ? pz : px) - 0.5;
    float sz = (swap_xz ? px : pz) - 0.5;
    float qx = sz;
    float qy = h * py - 0.5 * sx;
    float qz = h * sx + 0.5 * py;
    float s = max(-qx, 0.0);
    float t = clamp((qy - 0.5 * sz) / (m2 + 0.25), 0.0, 1.0);
    float a = m2 * (qx + s) * (qx + s) + qy * qy;
    float b = m2 * (qx + 0.5 * t) * (qx + 0.5 * t) + (qy - m2 * t) * (qy - m2 * t);
    float d2 = (min(qy, -qx * m2 - qy * 0.5) > 0.0) ? 0.0 : min(a, b);
    float d_slant = sqrt(max((d2 + qz * qz) / m2, 0.0));
    float d_base = length(vec3(max(px - 0.5, 0.0), py, max(pz - 0.5, 0.0)));
    return min(d_slant, d_base) * sign(max(qz, -py));
}


// ===========================================================================
// TPMS lattice primitives (implicit / approximate SDFs, clipped to a box)
// ===========================================================================
// n_periods is a vec3: number of full periods along each axis.
// Half-extents of the clipping box are 0.5 * n_periods * period.

float _tpms_clip(vec3 p, float pattern, float period, vec3 n_periods) {
    vec3 half_extents = 0.5 * n_periods * period;
    return max(pattern, sdf_box(p, half_extents));
}

// Turn a dimensionless TPMS pattern value into a wall of a given thickness.
// f is a sum of sines and cosines, so it carries no unit: it climbs at
// (2*pi/period) * |grad f| per millimetre. Multiplying by inv_rate = period /
// ((2*pi) * c_grad_max) (the steepest climb the pattern can reach anywhere,
// exact per family) makes the value a conservative distance, and makes
// min_thickness a length in mm.
//
// min_thickness is a floor, not an exact figure: the sheet is thinnest where
// the pattern is steepest and thicker elsewhere.
float _tpms_sheet(vec3 p, float f, float c_grad_max, float period,
                  float min_thickness, vec3 n_periods) {
    // inv_rate is independent of p: one scalar, then a multiply per query.
    float inv_rate = period / (6.283185307179586 * c_grad_max);
    return _tpms_clip(p, abs(f) * inv_rate - 0.5 * min_thickness, period, n_periods);
}


float sdf_gyroid(vec3 p, float period, float min_thickness, vec3 n_periods) {
    vec3 q = p * (6.283185307179586 / period);  // 2*pi/period
    float f = sin(q.x) * cos(q.y) + sin(q.y) * cos(q.z) + sin(q.z) * cos(q.x);
    return _tpms_sheet(p, f, 1.7320508075688772, period, min_thickness, n_periods);
}

float sdf_schwarz_p(vec3 p, float period, float min_thickness, vec3 n_periods) {
    vec3 q = p * (6.283185307179586 / period);
    float f = cos(q.x) + cos(q.y) + cos(q.z);
    return _tpms_sheet(p, f, 1.7320508075688772, period, min_thickness, n_periods);
}

float sdf_schwarz_d(vec3 p, float period, float min_thickness, vec3 n_periods) {
    vec3 q = p * (6.283185307179586 / period);
    float f = sin(q.x) * sin(q.y) * sin(q.z)
            + sin(q.x) * cos(q.y) * cos(q.z)
            + cos(q.x) * sin(q.y) * cos(q.z)
            + cos(q.x) * cos(q.y) * sin(q.z);
    return _tpms_sheet(p, f, 1.7320508075688772, period, min_thickness, n_periods);
}

float sdf_neovius(vec3 p, float period, float min_thickness, vec3 n_periods) {
    vec3 q = p * (6.283185307179586 / period);
    float f = 3.0 * (cos(q.x) + cos(q.y) + cos(q.z))
            + 4.0 * cos(q.x) * cos(q.y) * cos(q.z);
    return _tpms_sheet(p, f, 7.0, period, min_thickness, n_periods);
}

float sdf_lidinoid(vec3 p, float period, float min_thickness, vec3 n_periods) {
    vec3 q = p * (6.283185307179586 / period);
    float f =
        0.5 * (sin(2.0 * q.x) * cos(q.y) * sin(q.z)
             + sin(2.0 * q.y) * cos(q.z) * sin(q.x)
             + sin(2.0 * q.z) * cos(q.x) * sin(q.y))
      - 0.5 * (cos(2.0 * q.x) * cos(2.0 * q.y)
             + cos(2.0 * q.y) * cos(2.0 * q.z)
             + cos(2.0 * q.z) * cos(2.0 * q.x))
      - 0.15;
    return _tpms_sheet(p, f, 2.598076211353316, period, min_thickness, n_periods);
}


// ===========================================================================
// Compliant mechanism primitives
// ===========================================================================

float sdf_notch_hinge(vec3 p, float width, float depth, float notch_radius) {
    float beam = sdf_box(p, vec3(width * 0.5, depth * 0.5, width * 0.5));
    float cy = depth * 0.5 - notch_radius;
    float notch_top = length(p.xy - vec2(0.0, cy)) - notch_radius;
    float notch_bot = length(p.xy - vec2(0.0, -cy)) - notch_radius;
    return op_subtract(op_subtract(beam, notch_top), notch_bot);
}

float sdf_leaf_spring(vec3 p, float length_, float width, float thickness) {
    return sdf_box(p, vec3(length_ * 0.5, thickness * 0.5, width * 0.5));
}

float sdf_bellows(vec3 p, float outer_r, float inner_r, float period, float n_periods) {
    float total_length = n_periods * period;
    float pz_clamped = clamp(p.z, -total_length * 0.5, total_length * 0.5);
    float r_mod = inner_r + (outer_r - inner_r) * 0.5
                * (1.0 + cos(6.283185307179586 * pz_clamped / period));
    // length(p.xy) - r_mod measures radially, but the surface is tilted
    // wherever r_mod changes, so that offset exceeds the perpendicular
    // distance by sqrt(1 + r_mod'^2). r_mod' is a sine of known amplitude, so
    // dividing by its steepest value restores a (conservative) distance.
    float max_slope = (outer_r - inner_r) * 3.141592653589793 / period;
    // length(vec2(1, s)) is the hypotenuse of a 1-by-s right triangle,
    // more stable than sqrt(1 + s*s).
    float radial = (length(p.xy) - r_mod) / length(vec2(1.0, max_slope));
    float axial = abs(p.z) - total_length * 0.5;
    return max(radial, axial);
}

float sdf_serpentine(vec3 p, float amplitude, float wavelength,
                     float beam_width, float beam_height, float n_periods) {
    float total_length = n_periods * wavelength;
    float y_centre = amplitude * sin(6.283185307179586 * p.x / wavelength);
    float dist_to_centreline = abs(p.y - y_centre);
    // Vertical offset exceeds the perpendicular distance by
    // sqrt(1 + y_centre'^2); divide by the steepest tilt. Applied AFTER the
    // half-width subtraction so the beam keeps its Y extent.
    float max_slope = amplitude * 6.283185307179586 / wavelength;
    float beam = max((dist_to_centreline - beam_width * 0.5)
                     / length(vec2(1.0, max_slope)),
                     abs(p.z) - beam_height * 0.5);
    float axial = abs(p.x) - total_length * 0.5;
    return max(beam, axial);
}

float sdf_annular_sector(vec3 p, float inner_r, float outer_r,
                         float half_angle, float height) {
    // Distance to the two bounding half-planes, not abs(theta) - half_angle:
    // an angle is not a length (theta changes at rate 1/r, so the old form
    // over-reported by 1/inner_r near the bore). Both planes pass through the
    // Z axis, so each unit-normal dot product is the exact distance to its plane.
    // A sector up to pi/2 is the intersection of the two half-spaces; beyond
    // pi/2 it wraps and becomes their union. The result is a bound: short
    // outside near the edges and, past pi/2, short inside as half_angle nears
    // pi. half_angle must stay below pi: at pi the planes coincide and leave a
    // seam, and past it this is a different solid (sdf_shapes.annular_sector).
    float s_a = sin(half_angle);
    float c_a = cos(half_angle);
    float d_plane_pos = -s_a * p.x + c_a * p.y;
    float d_plane_neg = -s_a * p.x - c_a * p.y;
    float d_angular = (half_angle <= 1.5707963267948966)
                    ? max(d_plane_pos, d_plane_neg)
                    : min(d_plane_pos, d_plane_neg);
    float r = length(p.xy);
    float d_radial = max(inner_r - r, r - outer_r);
    float d_axial = abs(p.z) - height * 0.5;
    return max(max(d_radial, d_angular), d_axial);
}


// ===========================================================================
// 2-D primitives  (used inside extrusion / revolution)
// ===========================================================================

float sdf_circle_2d(vec2 p, float r) {
    return length(p) - r;
}

float sdf_box_2d(vec2 p, vec2 b) {
    vec2 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
}

float sdf_rounded_box_2d(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

float sdf_segment_2d(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float ba2 = dot(ba, ba);
    float h = clamp(dot(pa, ba) / ((ba2 > 0.0) ? ba2 : 1.0), 0.0, 1.0);
    return length(pa - ba * h);
}

float sdf_trapezoid_2d(vec2 p, float r1, float r2, float he) {
    vec2 k1 = vec2(r2, he);
    vec2 k2 = vec2(r2 - r1, 2.0 * he);
    vec2 q = vec2(abs(p.x), p.y);
    vec2 ca = vec2(q.x - min(q.x, q.y < 0.0 ? r1 : r2),
                   abs(q.y) - he);
    vec2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    float s = ((cb.x < 0.0) && (ca.y < 0.0)) ? -1.0 : 1.0;
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

float sdf_uneven_capsule_2d(vec2 p, float r1, float r2, float h) {
    vec2 q = vec2(abs(p.x), p.y);
    float b = (r1 - r2) / h;
    float a = sqrt(1.0 - b * b);
    float k = dot(q, vec2(-b, a));
    if (k < 0.0)     return length(q) - r1;
    if (k > a * h)   return length(q - vec2(0.0, h)) - r2;
    return dot(q, vec2(a, b)) - r1;
}

// ---------------------------------------------------------------------------
// Table-stored polygon vertices  (#ifdef SDM_POLY_TABLE)
// ---------------------------------------------------------------------------
// Above a whole-tree vertex budget the emitter stops writing outlines into the
// program text and writes them into ONE flat RG32F table instead, which the
// host binds as `u_sdm_poly`. The program then carries an index per outline
// rather than its coordinates. banana.sdm is what made this necessary: 13
// shape-lofts of 12 sections at 50 vertices put 7,800 `vec2(x, y)` literals in
// the source, 89% of a 207 KB shader, and a host that gates its fast path on
// shader BYTES refuses the part over it.
//
// The row width is the HOST's choice, not this library's, so it is an
// overridable default: sdm-core says WHAT is fetched and the host decides HOW
// it is packed. `emit_glsl` prepends this emission's real values ahead of the
// library, and the defaults below are what a host that defines nothing gets.
#ifndef SDM_POLY_TEX_W
#define SDM_POLY_TEX_W 1024
#endif
// Total texels in the bound table. Used to clamp a runtime-fetched vertex
// count, so garbage data cannot drive an edge loop.
#ifndef SDM_POLY_LEN
#define SDM_POLY_LEN (1 << 20)
#endif

#ifdef SDM_POLY_TABLE
uniform sampler2D u_sdm_poly;

vec2 sdm_poly_fetch(int i) {
    return texelFetch(u_sdm_poly,
                      ivec2(i % SDM_POLY_TEX_W, i / SDM_POLY_TEX_W), 0).rg;
}

// sdf_polygon_2d with the vertices read from the table. `hdr` indexes a HEADER
// texel holding the vertex count in .x; the vertices follow at hdr + 1.
//
// THE COUNT IS FETCHED AT RUN TIME ON PURPOSE. A literal would constant-fold
// after inlining and let the driver fully unroll the edge loop per call site,
// which is a compile-time explosion rather than a saving.
//
// Same edge convention and winding parity as the array form below, so the two
// agree vertex for vertex.
float sdm_polygon_2d_tab(vec2 p, int hdr) {
    int n = int(sdm_poly_fetch(hdr).x);
    // A garbage header (stale texture, lost bind, misaligned index) must never
    // size the loop. Unclamped, int(garbage) reaches ~2^31 and one dispatch
    // becomes a per-pixel hang that takes the command buffer with it.
    n = clamp(n, 0, SDM_POLY_LEN - hdr - 1);
    int base = hdr + 1;
    vec2 v0 = sdm_poly_fetch(base);
    float d = dot(p - v0, p - v0);
    float s = 1.0;
    vec2 vj = sdm_poly_fetch(base + n - 1);   // rolling prev vertex: one
    for (int i = 0; i < n; ++i) {             // fetch per edge, not two
        vec2 vi = sdm_poly_fetch(base + i);
        vec2 e = vj - vi;
        vec2 w = p - vi;
        float ee = dot(e, e);
        ee = (ee > 1e-12) ? ee : 1.0;
        vec2 b = w - e * clamp(dot(w, e) / ee, 0.0, 1.0);
        d = min(d, dot(b, b));
        bvec3 c = bvec3(p.y >= vi.y, p.y < vj.y, e.x * w.y > e.y * w.x);
        if (all(c) || all(not(c))) s = -s;
        vj = vi;
    }
    return s * sqrt(d);
}
#endif  // SDM_POLY_TABLE


// ---------------------------------------------------------------------------
// Table-stored sweep frames  (#ifdef SDM_SWEEP_TABLE)
// ---------------------------------------------------------------------------
// The sweep analogue of the polygon table. A sweep's per-segment frame is
// baked data (start point, tangent, length, normal, binormal), and a coil
// winding is hundreds of segments times dozens of conductors: as inline
// literals that is more shader text than every polygon in banana. Above the
// same whole-tree budget the emitter writes the frames into ONE flat RGBA32F
// table the host binds as `u_sdm_sweep`, and the program carries an index.
//
// Layout, in texels, from the header index `hdr`:
//   hdr          : (segment count, closed ? 1 : 0, 0, 0)
//   hdr + 1 + 4i : (A.xyz, L)   segment start and length
//   hdr + 2 + 4i : (T.xyz, 0)   unit tangent
//   hdr + 3 + 4i : (N.xyz, 0)   frame normal   (profile u axis)
//   hdr + 4 + 4i : (B.xyz, 0)   frame binormal (profile v axis)
#ifndef SDM_SWEEP_TEX_W
#define SDM_SWEEP_TEX_W 1024
#endif
#ifndef SDM_SWEEP_LEN
#define SDM_SWEEP_LEN (1 << 20)
#endif

#ifdef SDM_SWEEP_TABLE
uniform sampler2D u_sdm_sweep;

vec4 sdm_sweep_fetch(int i) {
    return texelFetch(u_sdm_sweep,
                      ivec2(i % SDM_SWEEP_TEX_W, i / SDM_SWEEP_TEX_W), 0);
}

// The nearest-segment search of ops.sweep over a tabled path. Returns the
// profile-plane coordinates (u, v) of the query on the chosen segment, with
// an interior-vertex ball joint already applied, and the exterior flat-cap
// overshoot (-1.0e9 otherwise); the caller evaluates its own profile
// at (u, v) and finishes with sdm_sweep_finish, because the profile is a
// per-node function this library cannot name.
// The fourth component is distance to the nearest segment, for cap exposure.
//
// The segment is chosen by true 3-D distance to the segment, NOT by the
// profile value: a far segment whose tangent points at the query would
// otherwise report "inside" (the phantom tube ops.sweep's docstring records).
vec4 sdm_sweep_tab(vec3 p, int hdr) {
    vec4 head = sdm_sweep_fetch(hdr);
    int n = int(head.x);
    bool closed = head.y > 0.5;
    // Same guard as sdm_polygon_2d_tab: a garbage header must never size
    // the loop. Four texels per segment follow the header.
    n = clamp(n, 0, (SDM_SWEEP_LEN - hdr - 1) / 4);
    int istar = 0;
    float best = 3.0e38;
    float s_star = 0.0;
    float l_star = 1.0;
    vec3 perp_star = vec3(0.0);
    for (int i = 0; i < n; ++i) {
        vec4 al = sdm_sweep_fetch(hdr + 1 + 4 * i);
        vec3 t = sdm_sweep_fetch(hdr + 2 + 4 * i).xyz;
        float s = dot(p - al.xyz, t);
        vec3 perp = p - (al.xyz + clamp(s, 0.0, al.w) * t);
        float d2 = dot(perp, perp);
        if (d2 < best) { best = d2; istar = i; s_star = s; l_star = al.w; perp_star = perp; }
    }
    vec3 nn = sdm_sweep_fetch(hdr + 3 + 4 * istar).xyz;
    vec3 bb = sdm_sweep_fetch(hdr + 4 + 4 * istar).xyz;
    float over_lo = -s_star;
    float over_hi = s_star - l_star;
    float over = max(over_lo, over_hi);
    bool end_cap = !closed && ((istar == 0 && over_lo > 0.0) || (istar == n - 1 && over_hi > 0.0));
    float cap = end_cap ? over : -1.0e9;
    vec2 uv = sdm_sweep_joint(vec2(dot(perp_star, nn), dot(perp_star, bb)), over, end_cap);
    return vec4(uv, cap, sqrt(best));
}
#endif  // SDM_SWEEP_TABLE


// Exact signed distance to a simple (non-self-intersecting) polygon.
// Direct translation of sdf_shapes.polygon_2d, which itself follows the
// Inigo Quilez sdPolygon: per-edge min foot-of-perpendicular distance for
// the magnitude, ray-crossing winding parity for the inside/outside sign.
//
// `v` is sized to SDM_POLY_MAX_N so a single helper serves polygons of any
// vertex count; the caller supplies `n = number of real vertices` and pads
// the tail. Each per-node function emits its own `V[SDM_POLY_MAX_N]` and
// calls this with its real N. Edge convention matches the Python: edge i runs
// from v[i] to v[i-1] (i.e. e = v_prev - v), so roll direction and sign line up.
// (Named sdf_polygon_2d to satisfy the emitter/lib `sdf_<kind>` lockstep test.)
float sdf_polygon_2d(vec2 p, vec2 v[SDM_POLY_MAX_N], int n) {
    float d = dot(p - v[0], p - v[0]);   // seed with squared dist to v[0]
    float s = 1.0;                        // sign accumulator (winding parity)
    for (int i = 0, j = n - 1; i < n; j = i, i++) {
        // Edge from v[i] to v[j] (j = i-1 with wrap), matching e = v_prev - v.
        vec2 e = v[j] - v[i];
        vec2 w = p - v[i];
        // Guard zero-length edges (duplicate closing vertex is a no-op in Python).
        float ee = dot(e, e);
        ee = (ee > 1e-12) ? ee : 1.0;
        vec2 b = w - e * clamp(dot(w, e) / ee, 0.0, 1.0);
        d = min(d, dot(b, b));
        // Winding number via three half-plane tests; flip sign on crossing.
        bvec3 c = bvec3(p.y >= v[i].y, p.y < v[j].y, e.x * w.y > e.y * w.x);
        if (all(c) || all(not(c))) s = -s;
    }
    return s * sqrt(d);
}


#ifdef SDM_GRID_TABLE
#ifndef SDM_GRID_TEX_W
#define SDM_GRID_TEX_W 4096
#endif
// Total texels in the bound table (emitter-defined). Every fetch clamps to
// it — the poly-table lesson: a garbage index from a stale bind must never
// address off the table (one bad dispatch is a per-pixel GPU hang).
#ifndef SDM_GRID_LEN
#define SDM_GRID_LEN (1 << 22)
#endif
uniform sampler2D u_sdm_grid;

float sdm_grid_fetch(int i) {
    i = clamp(i, 0, SDM_GRID_LEN - 1);
    return texelFetch(u_sdm_grid,
                      ivec2(i % SDM_GRID_TEX_W, i / SDM_GRID_TEX_W), 0).r;
}

// Trilinear sample of the grid at table offset `base` (dims n, min corner
// lo, inverse voxel pitch inv_h). Inside the domain: trilinear blend of the
// 8 surrounding samples. Outside: the value at the clamped coordinates plus
// the euclidean distance to the domain box — continuous, and safely
// positive for cutters whose zero-set keeps the authored >= 2-voxel margin.
// BOUND, not exact: gradient magnitude reaches sqrt(3) across cell
// diagonals; marchers scale steps by the node's step_scale. A degenerate
// axis (n == 1) has stride 0 and interpolates as constant.
// (Named sdf_raster_field to satisfy the emitter/lib `sdf_<kind>` lockstep
// test; the emitted per-node wrapper supplies the literal base/n/lo/inv_h.)
float sdf_raster_field(vec3 p, int base, ivec3 n, vec3 lo, vec3 inv_h) {
    vec3 hi = lo + vec3(n - 1) / inv_h;
    vec3 q = clamp(p, lo, hi);
    float d_out = length(p - q);
    vec3 u = (q - lo) * inv_h;
    ivec3 i0 = clamp(ivec3(floor(u)), ivec3(0), max(n - 2, ivec3(0)));
    vec3 f = clamp(u - vec3(i0), 0.0, 1.0);
    ivec3 s = ivec3(greaterThan(n, ivec3(1)));
    int c = base + i0.x + n.x * (i0.y + n.y * i0.z);
    int dx = s.x;
    int dy = s.y * n.x;
    int dz = s.z * n.x * n.y;
    float c000 = sdm_grid_fetch(c);
    float c100 = sdm_grid_fetch(c + dx);
    float c010 = sdm_grid_fetch(c + dy);
    float c110 = sdm_grid_fetch(c + dx + dy);
    float c001 = sdm_grid_fetch(c + dz);
    float c101 = sdm_grid_fetch(c + dx + dz);
    float c011 = sdm_grid_fetch(c + dy + dz);
    float c111 = sdm_grid_fetch(c + dx + dy + dz);
    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z) + d_out;
}
#endif

// ===========================================================================
// 2-D -> 3-D lifts (applied to a 2-D child SDF; the generated scene supplies
// the child via a function call from the emitted parent body)
// ===========================================================================
//
// Python:
//   revolution: q2d = [length(p.xy) - offset, p.z]; return sdf2d(q2d)
//   extrusion:  d = sdf2d(p.xy); w = [d, |p.z| - h]; return min(max(w),0) + length(max(w,0))
//
// We expose only the point-shaping / value-shaping helpers here; the
// emitter places the child SDF call.

vec2 lift_revolution_q(vec3 p, float offset) {
    return vec2(length(p.xy) - offset, p.z);
}

float lift_extrusion_finish(float d, vec3 p, float h) {
    vec2 w = vec2(d, abs(p.z) - h);
    return min(max(w.x, w.y), 0.0) + length(max(w, 0.0));
}


// ===========================================================================
// Scalar field primitives (used as displacement fields by op_displace).
// These return a displacement amplitude, NOT a distance.
// ===========================================================================

float field_sin_xyz(vec3 p, vec3 freq, float amp, vec3 phase) {
    vec3 arg = 6.283185307179586 * freq * p + phase;
    vec3 s = sin(arg);
    return amp * s.x * s.y * s.z;
}

float field_radial(vec3 p, float freq, float amp, float phase) {
    float r = length(p.xy);
    return amp * sin(6.283185307179586 * freq * r + phase);
}

float field_angular(vec3 p, float freq, float amp, float phase) {
    // GLSL leaves atan(0, 0) undefined. JAX defines the azimuth as zero on
    // the axis, so guard it explicitly to keep the emitted field deterministic.
    float theta = dot(p.xy, p.xy) > 0.0 ? atan(p.y, p.x) : 0.0;
    return amp * sin(freq * theta + phase);
}

#endif  // SDM_GLSL_LIB
