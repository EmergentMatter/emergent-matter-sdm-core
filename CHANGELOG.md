# Changelog

<!-- towncrier release notes start -->

## 1.6.0 (2026-12-30)

### Minor

- Add `compile_material_partition`, which names the material region that owns each point of a part with its free parameters live, following the documented order in which later regions override earlier ones, and `owner_from_fields`, the same rule applied to regional fields a caller already holds.

### Patch

- A metric given its own `grid_resolution`, such as `expr_metric("volume", grid_resolution=128)`, now returns the same number as that setting in the part's metadata. It used to scale the result by the wrong cell size. A per-axis list is refused.
- The validity audit now checks `annular_sector`: its half angle must lie strictly between 0 and pi (at pi the ring gets a seam, and past pi the formula draws a different solid), its inner radius must stay below its outer radius, and its outer radius and height must be positive. Its docstring now says where its value falls short of the distance.
- `infer_sdf_bbox` now encloses the solid of a `rotate_matrix` that is not a rotation, where its box could cut the solid off. A singular matrix, or one with a live entry, raises `BBoxInferenceError`, and an angle with infinite bounds sweeps a full turn instead of raising.
- `infer_sdf_max_rate` no longer under-reports a `rotate_matrix` that is not a rotation: the rate now includes a bound on the matrix's norm, and a matrix with a live entry reports `UNKNOWN`. A twist, bend or taper under a rotation or a constant matrix now gets a finite bound over the box it is sampled on, for a live angle over its whole range, instead of `UNKNOWN`. In bounds mode a derived parameter that follows a live one is no longer read at its cached value alone.
- `sdf_transform`'s docstring now states which way the rotations turn a shape: `rotate_x`, `rotate_y` and `rotate_z` evaluate their child at the query point turned by `angle`, so the shape turns by `-angle` (a body at +x under `rotate_z` with `angle=pi/2` lands at -y), and `rotate_matrix` turns it by `R`'s transpose. A test pins the convention on the compiled field.

## 1.5.1 (2026-12-15)

### Patch

- The GLSL emitter draws a shape-loft (`interp='shape'`) over `bspline_2d` or `bezier_2d` sections, instead of refusing it. The field samples each section to its outline and lofts the outlines (`loft_shape_curve`), and the emitter now lowers the sections the same way, so the shader draws the solid that gets meshed, linear or PCHIP. A section with a `$ref` or expression control point is still refused.

## 1.5.0 (2026-12-07)

### Minor

- New `validity.tree.audit_tree(part)`: the SDF tree with every check on the node it belongs to (rules and their failing points, magic numbers, the params each node reads, the subtree's worst status), plus `validity.minimal`: whether each param reaches the tree and gives a reason, and nodes the same shape could do without (identity transforms, one-operand booleans, nested unions, stacked transforms, repeated subtrees).
  A builder's recorded solves (`metadata.solves`, each with its inputs and outputs) put their inputs on the graph like a constraint's, and each param row names the solves it feeds (`solves`) and the one that sets it (`solved_by`). A `raster_field`'s origin, spacing and dims count as its data, not as magic numbers.
  `audit_part` and `audit_tree` take a total budget for the whole audit (`n_total_boxes`, `seconds`); rules left when it runs out are undecided and say why. Anything raised while reading or checking one rule is that rule's unsupported result, so one odd node never stops the audit, and the tree report is strict JSON (an undefined margin is `null` with `"undefined": true`). Two regions with one name get their own ids (`validity.nodes.region_roots`). The number coverage descends nodes of every type, a rule reading a fixed param is no longer counted as baked, copies of a shape at different placements are reported as a pattern (information) rather than redundancy, and tracing nudges float sequence elements and whole lengths, uses the other side's slope when a config refuses one, and lists what it could not nudge with why.
- New `validity` audit: proves that every validity rule of a part (node conditions such as a sphere radius above zero or a screw thread narrower than its pitch, the concentric hollow-sphere wall, derived-param bounds, and rules declared in `metadata["validity"]`) holds over the whole box of param bounds narrowed by the hard constraints, or returns the parameter point where it fails. Proof, counterexample and sampled evidence are reported separately. A soft constraint (a process rule or a requirement) does not narrow a proof, since a design may cross it; the report lists it as not used and says why.
- New number coverage check (`validity.coverage.number_coverage`): every number in a part's graph is classified as a param ref, a named constant, a neutral 0 or ±1, a math constant in an expression, or a magic number, and the magic numbers are reported by place and value. The live viewer shows it.
- New number tracing (`validity.trace.trace_numbers`): nudges each float field of a builder's config, rebuilds, and explains every number in the graph as an expression of config fields, a computed function of them, or a constant of the builder's code (with its name and line), with what the graph should carry instead. The live viewer shows it with `--config`.
- New well-formedness check (`validity.wellformed.check_well_formed`): rule 1, no typed-in number depends on a free param (needs a trace); rule 2, every named constant has a source; rule 3, numbers that may stay baked are counted. Number coverage also reports "named and sourced".
- `software_defined_matter.provenance` records where a param's value came from and why a param or a constraint is there: a `Source` with a repository-relative path, an http(s) URL or a reference into one of our packages (`emergent-matter-sdm-processes:<preset>#<rule>`), and an optional SHA-256, read date, kind and note, stored in `Part.metadata["sources"]["params"]` and `["constraints"]`. Its kinds cover documents (manufacturer, retailer, computed, measured, assumed) and reasons (design, derived, solve, process, requirement); process and requirement constraints are soft. It needs no schema change and never carries the source's content.

## 1.4.0 (2026-11-30)

### Minor

- Change distance-field magnitudes for `shear_linear`, `taper_linear`, `displace`, shape-interpolated `loft`, and screw-thread flanks to limit over-reporting under their documented assumptions. Their own zero sets are preserved, but enclosing `round`, `onion`, and smooth booleans can change geometry; field-dependent metrics and optimization objectives can also change. Recheck dimensions in composed models. These fields remain approximate, so rounding distances, shell thicknesses, and blend radii are not certified physical lengths. Displacement consumer fingerprints have changed. See `docs/adr/0012-conservative-field-scaling.md` for the policy and limitations.
- Normalize plane equations in JAX and GLSL, including tiny and large float32 normals, while preserving their zero sets. Correct pyramid interior distances near the base and elongation's interior core term. These value corrections can change geometry when composed with rounding, shells, or smooth booleans. Degenerate zero plane normals do not define a plane.
- Schema validation runs on jsonschema-rs (draft 2020-12, compiled), about a thousand times faster on large documents; jsonschema still writes the error message for a rejected document and decides alone for documents holding numpy values, NaN or infinity, or when jsonschema-rs is not installed.

### Patch

- A negated negative number (for example a rotation by minus a negative angle) now emits valid GLSL instead of a `--` decrement that failed to compile.
- Bound screw-thread flank distances throughout the bore, including shallow coarse-pitch teeth, with matching JAX and GLSL evaluation.
- Keep JAX gradients finite at zero-length norms, polygon and cone boundaries, coincident capsule and segment endpoints, sector folds, radial-twist axes, and zero-width smooth booleans. Preserve shader value parity for the corresponding branches.
- Keep capsule and segment_2d endpoint gradients finite at coincident endpoints under float32 JAX JIT, with matching GLSL point-distance evaluation.
- Keep open sweep cap depths continuous across segment switches in JAX and GLSL, including subdivided straight paths and cap faces partly covered by another leg.

  Open sweeps now evaluate the profile at both endpoint caps in addition to the selected segment, in JAX and emitted GLSL. Shader consumers such as sdm-view should account for these additional profile evaluations, particularly with complex profiles. This is not a measured whole-sweep slowdown. Cap correction does not make general sweeps exact distance fields.
- Saving a deeply nested part no longer takes tens of seconds to minutes when it holds `numpy.float64` values (a Python build's usual output), and rejecting a deeply nested document no longer takes minutes: schema validation now dispatches SDF, field and expression nodes on their `type` (generated from the published schema, which is unchanged), so the time grows linearly with nesting instead of exponentially, reads `numpy.float64` as `float` so the compiled validator decides, and the error names the node that is wrong rather than the root. A document nested deeper than 256 containers is rejected with a `ValidationError`. Documents with NaN, infinity, tuples or numpy integers or arrays still go to `jsonschema` alone.
- consolidate and expand tests for eikonal property (distance=1 or move of 1)

## 1.3.0 (2026-11-21)

### Minor

- Make compile_raster_field public in software_defined_matter.sdf.compile, so tools that walk an SDF tree reuse the raster decoder.

## 1.2.0 (2026-11-20)

### Minor

- Add extension nodes (schema 0.7): a registry lets another package add node kinds, each carrying a public fallback tree that stands in wherever the kind is not registered. Parts that do not use one save the same bytes as before.

## 1.1.0 (2026-11-16)

### Minor

- A box that `Part.infer_bbox_from_sdf` or `tighten_part_bbox` persists into `metadata["bbox"]` now carries a `metadata["bbox_basis"]` record of what it was inferred over, and sampling, export, metric compilation, shader emission and motion bounds set the box aside once the part has changed under it, so a stale box no longer cuts off a grown part. `tighten_part_bbox` writes the record only when it tightened inside a box derived from the part; tightened inside an authored or unlabelled box or `bbox_half_size`, the box keeps that label. An authored or unlabelled box is used as stored, as before. `sdf.bbox.stored_bbox` and `stored_bbox_status` expose the check. ADR 0010 records the convention.

### Patch

- Clarify when a sampled hard field may be retained as the geometry definition and which consumer checks remain application-owned.
- Raster spacing is checked where it is built and decoded: a string, a boolean, a nested or non-numeric entry, or a value that is not positive and finite now raises a ValueError naming spacing, instead of a bare TypeError or a silent conversion. A NumPy number or a 0-d numeric array is accepted as a scalar pitch.
- The consumer conformance README now lists the raster_field and kinematics_roundtrip fixtures, which were in the corpus but missing from its layout table.
- infer_sdf_max_rate now returns UNKNOWN for helix, pyramid and raster_field instead of a unit rate: a helix's value jumps across its axis, a pyramid's across its base plane, and a raster's rate follows its samples, so none of them has an established unit bound.

## 1.0.1 (2026-10-29)

### Patch

- capped_torus and solid_angle now use only the direction of their [sin, cos] angle vector, so a vector off the unit circle no longer moves the surface or returns NaN, and capped_torus stays finite on its own centreline.

## 1.0.0 (2026-10-03)

### Major

- Open Source Launch
