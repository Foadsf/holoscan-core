# ScannerMath: machine-checked maths for the scanner pipeline

A small Lean 4 development (core Lean only: no Mathlib, no other dependency) that proves the
algebraic facts the multi-camera Android 3D scanner relies on. It started as a design-document
sketch whose author never ran `lean`; it is now checked by CI on every change.

- Toolchain: pinned in `lean-toolchain` (`leanprover/lean4:v4.15.0`).
- Build: `cd lean && lake build` (builds `ScannerMath` and `AxiomsCheck`).
- Guarantees enforced by `.github/workflows/lean.yml`:
  - no `sorry`, `admit`, `native_decide` or `axiom` in any `.lean` file (grep gate);
  - `AxiomsCheck.lean` fails the build if any theorem in the `ScannerMath` namespace (186 at the
    time of writing) depends on anything other than `propext`, `Quot.sound`, `Classical.choice`;
  - the report from `#print axioms` for every headline theorem is re-checked in CI.
  At the time of writing every headline theorem uses at most `propext` (several use none).

## Layout

| File | Content |
|---|---|
| `ScannerMath/Field.lean` | the `OrderedField` axioms and the scalar algebra derived from them |
| `ScannerMath/Geometry.lean` | `Vec3`, `SO3`, `SE3`, rig chain |
| `ScannerMath/Optics.lean` | pinhole projection, OIS shift, translation parallax |
| `ScannerMath/Stereo.lean` | disparity bound, depth recovery |
| `ScannerMath/RollingShutter.lean` | scanline timestamps |
| `ScannerMath/Imu.lean` | IMU pre-integration residuals |
| `ScannerMath/Photometric.lean` | ambient-cancelling photometric stereo |
| `ScannerMath/Tsdf.lean` | TSDF fusion invariants |
| `AxiomsCheck.lean` | axiom audit (build fails on any non-standard axiom) |

## The scalar field

`OrderedField F` lists its axioms explicitly (additive group, commutative ring with unit,
division on non-zero denominators, a total order compatible with `+`, `*`, `/`). Every axiom
holds for the real numbers and for the rationals, so each theorem below is a statement about
exact real arithmetic. Floating point is out of scope (rounding is not modelled). Lean does not
check here that `OrderedField` is inhabited; that rests on the fact that the axioms are
standard properties of an ordered field.

## Theorems, in plain words

**SE(3) chain of the rig** (`Geometry.lean`; the World to IMU to ultrawide to wide pose chain)

- `SE3.comp_act`: applying the composed pose `T1 ∘ T2` to a point equals applying `T2`, then `T1`.
- `SE3.inv_left`: the inverse pose undoes the pose, `T⁻¹ (T p) = p`.
- `rig_wide_chain_exact`: a point in the wide camera frame is mapped to the world by the single
  pre-composed pose `T_world_wide` exactly as by three successive poses. So the calibrated
  baseline can be folded into one transform with no approximation.

**OIS and parallax** (`Optics.lean`; why the fixed ultrawide camera anchors the optically
stabilised wide camera)

- `ois_shift_exact_recovery`: the residual between the OIS-shifted pixel and the nominal pixel is
  exactly the principal-point shift (Δcx, Δcy), for any landmark, independent of depth.
- `translation_shift_u_formula`: a lateral camera translation `δtx` shifts a pixel by
  `(s·fx)·δtx/z`.
- `translation_decouples_across_depth`: if two landmarks show the same shift under a non-zero
  lateral translation, they are at the same depth. OIS shifts all depths equally, translation
  does not, so the two are separable.

**Stereo** (`Stereo.lean`; disparity search range of the GPU SGM matcher)

- `stereo_disparity_bound`: for points in focus (`z ≥ d_eff > 0`), disparity `f·B/z` is positive
  and at most `f·B/d_eff`, so a search range `[0, f·B/d_eff]` never misses a valid point.
- `stereo_depth_recovery`: triangulating the disparity of depth `z` gives back exactly `z`.

**Rolling shutter** (`RollingShutter.lean`; per-row timestamps for motion compensation)

- `scanline_time_mono`: row timestamps never decrease down the sensor.
- `scanline_time_bounds`: every row `0 ≤ v ≤ height - 1` is stamped within
  `[t_start + td + t_exp/2, t_start + td + t_read + t_exp/2]`.

**IMU pre-integration** (`Imu.lean`; the factor between keyframes)

- `imu_preint_exact_zero`: if the keyframe states follow exact constant-gravity kinematics, the
  velocity and position pre-integration residuals are exactly zero.
- `imu_preint_translation_invariance`: translating the whole trajectory (world origin shift
  `δp`) leaves both residuals unchanged, so bundle adjustment can move keyframes without
  re-integrating the raw IMU packets.

**Photometric stereo** (`Photometric.lean`; co-located flash, alternating ambient/strobe frames)

- `photometric_ambient_cancel`: (ambient + l·m) − ambient = l·m, so unknown ambient light drops
  out of every ambient/strobe pair.
- `photometric_gram_psd`: the weighted normal-equation operator `G(v) = Σ wᵢ (lᵢ·v) lᵢ` is
  positive semi-definite for non-negative weights (`vᵀ G v ≥ 0`).
- `photometric_gram_zero_implies_orth`: with positive weights, `vᵀ G v = 0` forces `v` to be
  orthogonal to every light direction.
- `photometric_wls_uniqueness`: with positive weights and light directions that span R³ (only
  the zero vector is orthogonal to all of them), `G m₁ = G m₂` implies `m₁ = m₂`: the scaled
  normal ρ·n is uniquely determined.

**TSDF fusion** (`Tsdf.lean`; the weighted running average per voxel)

- `tsdf_preserves_truncation`: fusing a measurement in `[−μ, μ]` (positive weight) into a voxel
  in `[−μ, μ]` (non-negative weight) stays in `[−μ, μ]`.
- `tsdf_fixed_point`: fusing a measurement equal to the voxel's value `c` leaves it at `c`.
- `tsdf_zero_crossing_invariant`: consistent surface observations (`d = 0`) keep a zero voxel at
  exactly zero, so the Marching Cubes zero crossing does not drift.

The remaining ~170 theorems are supporting lemmas (scalar algebra, vector algebra, Gram-operator
identities).

## Changes from the source

No statement of the source was false, and none was weakened. Hypotheses, conclusions and the
set of theorems are the same. What changed, and why:

1. **Split into modules and a Lake project**, so CI can build and audit it. The source was a
   single file that had never been compiled.
2. **Numerals in the class axioms.** The source class had fields `zero`/`one` but stated its
   axioms with `zero`/`one` while the lemmas used `0`/`1`. Zero and one are now provided by two
   one-field helper classes (`FZero`, `FOne`) that the class extends, so `0`, `1` appear
   identically in axioms and lemmas. The list of axioms is otherwise unchanged (same names,
   same content; `zero_ne_one` and `zero_lt_one` are stated with `0`, `1`).
3. **Scalar lemmas live in namespace `Fld`.** In the source, `add_zero`, `sub_self`, ... and
   `Vec3.add_zero`, `Vec3.sub_self`, ... would be ambiguous inside each other's proofs. All
   scalar lemmas are now referenced as `Fld.…`. Added helpers: `Fld.add_nonneg`,
   `Fld.le_refl`.
4. **Scalar-times-vector notation `•` is now `∙`.** The source redefined `•`, which clashes with
   core Lean's `HSMul` notation.
5. **`@[ext]` on `Vec3`/`Vec2`** replaces the hand-written `Vec3.ext` (same statement), and
   `Vec2` gets the same attribute.
6. **`let` removed from two statements** (`ois_shift_exact_recovery`,
   `imu_preint_translation_invariance`): the `let`-bound quantities are written out in the
   statement. Same meaning; this makes the statement readable without unfolding binders.
7. **Proofs rewritten** with explicit arguments (`rw [lemma a b c]` rather than bare `rw`), and
   `SO3.comp` fields via `simp only`, because the source's rewrites relied on unification
   behaviour that was never checked. `scanline_time_bounds` now proves the two endpoint values
   (`scanlineTime fr td 0` and `scanlineTime fr td (fr.height - 1)`) as separate equalities first.
8. **Added** `SO3.comp_act` and `SO3.inv_act` (both by `rfl`) as named lemmas, and the module
   docstrings. `translation_shift_u_formula`, `photometric_gram_zero_implies_orth` and the
   other helper theorems of the source are kept and audited too.
9. **Dropped**: the unused lemma `Vec3.add_comm` only.

## Not covered

- Floating-point behaviour, calibration noise, optimiser convergence and everything stochastic
  (for example robust-loss properties beyond non-negative weights) are not modelled.
- `OrderedField` is an assumed interface; no concrete model (such as the reals) is constructed in
  this development, because that would need Mathlib or a construction of the reals.
