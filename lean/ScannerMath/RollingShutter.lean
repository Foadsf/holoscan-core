import ScannerMath.Geometry

/-!
# ScannerMath.RollingShutter

Per-scanline timestamps of a rolling-shutter CMOS sensor.
-/

namespace ScannerMath

section RollingShutter
variable {F : Type} [OrderedField F]

structure RollingShutterFrame (F : Type) where
  t_start : F
  t_exp : F
  t_read : F
  height : F

def scanlineTime (fr : RollingShutterFrame F) (td row_v : F) : F :=
  fr.t_start + td + (row_v / (fr.height - 1)) * fr.t_read + fr.t_exp / 2

/-- Rows run `0 … height - 1`, so the denominator `height - 1` is positive whenever there is more
than one row (AN-16: the C++ core and UNITS.md both divide by `h - 1`). -/
theorem height_sub_one_pos {fr : RollingShutterFrame F} (hh : 1 < fr.height) :
    0 < fr.height - 1 := by
  rcases OrderedField.lt_trichotomy (fr.height - 1) 0 with hlt | heq | hgt
  · -- height - 1 < 0 would make height < 1
    have hle : fr.height ≤ 1 := by
      have h1 := OrderedField.add_le_add_right (OrderedField.le_of_lt hlt) (1 : F)
      rw [Fld.sub_add_cancel, Fld.zero_add] at h1
      exact h1
    exact False.elim ((OrderedField.ne_of_gt (OrderedField.lt_of_le_of_lt hle hh)) rfl)
  · -- height - 1 = 0 would make height = 1
    have heq1 : fr.height = 1 := by
      have h1 : fr.height - 1 + 1 = 0 + 1 := by rw [heq]
      rw [Fld.sub_add_cancel, Fld.zero_add] at h1
      exact h1
    exact False.elim ((OrderedField.ne_of_gt hh) heq1)
  · exact hgt

/-- Scanline timestamps never decrease going down the sensor. -/
theorem scanline_time_mono (fr : RollingShutterFrame F) (td v1 v2 : F)
    (hh : 1 < fr.height) (hread : 0 ≤ fr.t_read) (hv : v1 ≤ v2) :
    scanlineTime fr td v1 ≤ scanlineTime fr td v2 :=
  have hden : 0 < fr.height - 1 := height_sub_one_pos hh
  have h1 : v1 / (fr.height - 1) ≤ v2 / (fr.height - 1) :=
    OrderedField.div_le_div_of_nonneg_right hden hv
  have h2 : (v1 / (fr.height - 1)) * fr.t_read ≤ (v2 / (fr.height - 1)) * fr.t_read :=
    OrderedField.mul_le_mul_of_nonneg_right hread h1
  have h3 : (fr.t_start + td) + (v1 / (fr.height - 1)) * fr.t_read ≤
      (fr.t_start + td) + (v2 / (fr.height - 1)) * fr.t_read :=
    OrderedField.add_le_add_left h2 (fr.t_start + td)
  OrderedField.add_le_add_right h3 (fr.t_exp / 2)

/-- Every row `v ∈ [0, height - 1]` is timestamped inside
`[t_start + td + t_exp/2, t_start + td + t_read + t_exp/2]`: the last row is exposed a full
readout after row 0, matching the C++ core and UNITS.md. -/
theorem scanline_time_bounds (fr : RollingShutterFrame F) (td v : F)
    (hh : 1 < fr.height) (hread : 0 ≤ fr.t_read) (hv0 : 0 ≤ v) (hvH : v ≤ fr.height - 1) :
    fr.t_start + td + fr.t_exp / 2 ≤ scanlineTime fr td v ∧
    scanlineTime fr td v ≤ fr.t_start + td + fr.t_read + fr.t_exp / 2 :=
  have hden : 0 < fr.height - 1 := height_sub_one_pos hh
  have hden_ne : fr.height - 1 ≠ 0 := OrderedField.ne_of_gt hden
  have e0 : scanlineTime fr td 0 = fr.t_start + td + fr.t_exp / 2 := by
    show fr.t_start + td + (0 / (fr.height - 1)) * fr.t_read + fr.t_exp / 2
        = fr.t_start + td + fr.t_exp / 2
    rw [Fld.zero_div (fr.height - 1) hden_ne, Fld.zero_mul fr.t_read, Fld.add_zero (fr.t_start + td)]
  have e1 : scanlineTime fr td (fr.height - 1) = fr.t_start + td + fr.t_read + fr.t_exp / 2 := by
    show fr.t_start + td + ((fr.height - 1) / (fr.height - 1)) * fr.t_read + fr.t_exp / 2
        = fr.t_start + td + fr.t_read + fr.t_exp / 2
    rw [Fld.div_self (fr.height - 1) hden_ne, Fld.one_mul fr.t_read]
  have hlow := scanline_time_mono fr td 0 v hh hread hv0
  have hhigh := scanline_time_mono fr td v (fr.height - 1) hh hread hvH
  ⟨calc fr.t_start + td + fr.t_exp / 2 = scanlineTime fr td 0 := e0.symm
      _ ≤ scanlineTime fr td v := hlow,
   calc scanlineTime fr td v ≤ scanlineTime fr td (fr.height - 1) := hhigh
      _ = fr.t_start + td + fr.t_read + fr.t_exp / 2 := e1⟩

end RollingShutter

end ScannerMath
