//! Validation engine for comparing outputs against references.

use gpuemu_common::calibration::tolerance_multiplier;
use gpuemu_common::config::{InvariantConfig, NanPolicy, ValidationConfig};
use gpuemu_common::types::{
    DType, ErrorStats, FailureKind, TensorData, ValidationFailure, ValidationResult,
};
use std::time::Instant;
use tracing::{debug, warn};

/// Validator for comparing tensors.
pub struct Validator {
    config: ValidationConfig,
}

impl Validator {
    /// Create a new validator with the given configuration.
    pub fn new(config: ValidationConfig) -> Self {
        Self { config }
    }

    /// Validate output against reference.
    pub fn validate(
        &self,
        op_name: &str,
        output: &TensorData,
        reference: &TensorData,
        seed: u64,
        invariants: Option<&InvariantConfig>,
    ) -> ValidationResult {
        let start = Instant::now();
        let mut failures = Vec::new();

        // Check shape match
        if output.shape != reference.shape {
            failures.push(ValidationFailure {
                kind: FailureKind::ShapeMismatch,
                message: format!(
                    "Shape mismatch: output {:?} vs reference {:?}",
                    output.shape, reference.shape
                ),
                index: None,
                expected: None,
                actual: None,
            });
        }

        // Check dtype match. The fp64-oracle path legitimately compares a
        // lower-precision output against an fp64 reference, so a float/float
        // dtype difference is expected there and not a mismatch.
        let is_oracle = is_float_dtype(output.dtype)
            && is_float_dtype(reference.dtype)
            && output.dtype != reference.dtype;
        if output.dtype != reference.dtype && !is_oracle {
            failures.push(ValidationFailure {
                kind: FailureKind::DTypeMismatch,
                message: format!(
                    "DType mismatch: output {:?} vs reference {:?}",
                    output.dtype, reference.dtype
                ),
                index: None,
                expected: None,
                actual: None,
            });
        }

        // If shapes don't match, can't compare values
        if !failures.is_empty() {
            return ValidationResult::fail(
                op_name.to_string(),
                seed,
                failures,
                start.elapsed().as_millis() as u64,
            );
        }

        // Compare values
        let (max_diff, max_rel_diff, value_failures) =
            self.compare_values(op_name, output, reference, invariants);
        failures.extend(value_failures);

        // NaN/Inf checks, element-wise against the reference: a non-finite
        // output fails only where the reference is not the same non-finite.
        if self.config.check_nan {
            if let Some(nan_failures) = self.check_nan(output, reference) {
                failures.extend(nan_failures);
            }
        }

        if self.config.check_inf {
            if let Some(inf_failures) = self.check_inf(output, reference) {
                failures.extend(inf_failures);
            }
        }

        // Check invariants
        if let Some(inv) = invariants {
            if let Some(inv_failures) = self.check_invariants(output, inv) {
                failures.extend(inv_failures);
            }
        }

        let duration_ms = start.elapsed().as_millis() as u64;

        // Capture the full element-wise error distribution (float dtypes only).
        let error_stats = self.compute_error_stats(op_name, output, reference);

        if failures.is_empty() {
            debug!(
                "Validation passed for {} (max_diff={:.2e}, max_rel_diff={:.2e})",
                op_name, max_diff, max_rel_diff
            );
            ValidationResult::pass(
                op_name.to_string(),
                seed,
                max_diff,
                max_rel_diff,
                duration_ms,
            )
            .with_error_stats(error_stats)
        } else {
            warn!(
                "Validation failed for {} with {} failures",
                op_name,
                failures.len()
            );
            let mut result =
                ValidationResult::fail(op_name.to_string(), seed, failures, duration_ms);
            result.max_diff = max_diff;
            result.max_rel_diff = max_rel_diff;
            result.error_stats = error_stats;
            result
        }
    }

    /// Compare tensor values and return (max_diff, max_rel_diff, failures).
    fn compare_values(
        &self,
        op_name: &str,
        output: &TensorData,
        reference: &TensorData,
        _invariants: Option<&InvariantConfig>,
    ) -> (f64, f64, Vec<ValidationFailure>) {
        let dtype_str = match output.dtype {
            DType::Float32 => "float32",
            DType::Float16 => "float16",
            DType::BFloat16 => "bfloat16",
            DType::Float64 => "float64",
            _ => "float32",
        };
        // Base per-dtype tolerance widened by the op/dtype tolerance class
        // (fused-op compounding, bf16/fp16 accumulation).
        let tolerance =
            self.config.get_tolerance(dtype_str) * tolerance_multiplier(op_name, output.dtype);

        // Float dtypes, same precision or the fp64-oracle path (the reference
        // is a higher float precision than the output): decode both to f64
        // and compare element-wise with one NaN/Inf-aware helper, keyed to the
        // *output* dtype's tolerance (the output's precision sets the bar).
        if is_float_dtype(output.dtype) && is_float_dtype(reference.dtype) {
            if let (Some(o64), Some(r64)) = (
                decode_floats_to_f64(output),
                decode_floats_to_f64(reference),
            ) {
                let oracle = output.dtype != reference.dtype;
                return compare_f64_slices(&o64, &r64, tolerance, self.config.nan_policy, oracle);
            }
        }

        let mut max_diff: f64 = 0.0;
        let max_rel_diff: f64 = 0.0;
        let mut failures = Vec::new();

        match output.dtype {
            // Handled above.
            DType::Float32 | DType::Float64 | DType::Float16 | DType::BFloat16 => {}
            DType::Int8 | DType::UInt8 => {
                let output_vals: &[u8] = &output.data;
                let ref_vals: &[u8] = &reference.data;
                max_diff = self.compare_bytes(output_vals, ref_vals, &mut failures, tolerance);
            }
            DType::Int16 => {
                let output_vals = bytemuck_cast_slice::<i16>(&output.data);
                let ref_vals = bytemuck_cast_slice::<i16>(&reference.data);
                max_diff = self.compare_integers(output_vals, ref_vals, &mut failures, tolerance);
            }
            DType::UInt16 => {
                let output_vals = bytemuck_cast_slice::<u16>(&output.data);
                let ref_vals = bytemuck_cast_slice::<u16>(&reference.data);
                max_diff =
                    self.compare_unsigned_integers(output_vals, ref_vals, &mut failures, tolerance);
            }
            DType::Int32 => {
                let output_vals = bytemuck_cast_slice::<i32>(&output.data);
                let ref_vals = bytemuck_cast_slice::<i32>(&reference.data);
                max_diff = self.compare_integers(output_vals, ref_vals, &mut failures, tolerance);
            }
            DType::UInt32 => {
                let output_vals = bytemuck_cast_slice::<u32>(&output.data);
                let ref_vals = bytemuck_cast_slice::<u32>(&reference.data);
                max_diff =
                    self.compare_unsigned_integers(output_vals, ref_vals, &mut failures, tolerance);
            }
            DType::Int64 => {
                let output_vals = bytemuck_cast_slice::<i64>(&output.data);
                let ref_vals = bytemuck_cast_slice::<i64>(&reference.data);
                max_diff = self.compare_integers(output_vals, ref_vals, &mut failures, tolerance);
            }
            DType::UInt64 => {
                let output_vals = bytemuck_cast_slice::<u64>(&output.data);
                let ref_vals = bytemuck_cast_slice::<u64>(&reference.data);
                max_diff =
                    self.compare_unsigned_integers(output_vals, ref_vals, &mut failures, tolerance);
            }
            DType::Bool => {
                let output_vals = &output.data;
                let ref_vals = &reference.data;
                max_diff = self.compare_bytes(output_vals, ref_vals, &mut failures, tolerance);
            }
        }

        (max_diff, max_rel_diff, failures)
    }

    fn compare_integers<T: Copy + Into<i64> + std::fmt::Debug>(
        &self,
        output: &[T],
        reference: &[T],
        failures: &mut Vec<ValidationFailure>,
        tolerance: f64,
    ) -> f64 {
        let mut max_diff = 0.0f64;
        for (i, (o, r)) in output.iter().zip(reference.iter()).enumerate() {
            let diff = ((*o).into() - (*r).into()).abs() as f64;
            max_diff = max_diff.max(diff);
            if diff > tolerance && failures.is_empty() {
                failures.push(ValidationFailure {
                    kind: FailureKind::ToleranceExceeded,
                    message: format!(
                        "Integer mismatch at index {}: expected {:?}, got {:?}, diff={:.0}",
                        i, r, o, diff
                    ),
                    index: Some(i),
                    expected: Some((*r).into() as f64),
                    actual: Some((*o).into() as f64),
                });
            }
        }
        max_diff
    }

    fn compare_unsigned_integers<T: Copy + Into<u64> + std::fmt::Debug>(
        &self,
        output: &[T],
        reference: &[T],
        failures: &mut Vec<ValidationFailure>,
        tolerance: f64,
    ) -> f64 {
        let mut max_diff = 0.0f64;
        for (i, (o, r)) in output.iter().zip(reference.iter()).enumerate() {
            let diff = if (*o).into() >= (*r).into() {
                ((*o).into() - (*r).into()) as f64
            } else {
                ((*r).into() - (*o).into()) as f64
            };
            max_diff = max_diff.max(diff);
            if diff > tolerance && failures.is_empty() {
                failures.push(ValidationFailure {
                    kind: FailureKind::ToleranceExceeded,
                    message: format!(
                        "Unsigned integer mismatch at index {}: expected {:?}, got {:?}, diff={:.0}",
                        i, r, o, diff
                    ),
                    index: Some(i),
                    expected: Some((*r).into() as f64),
                    actual: Some((*o).into() as f64),
                });
            }
        }
        max_diff
    }

    fn compare_bytes(
        &self,
        output: &[u8],
        reference: &[u8],
        failures: &mut Vec<ValidationFailure>,
        tolerance: f64,
    ) -> f64 {
        let mut max_diff = 0.0f64;
        for (i, (o, r)) in output.iter().zip(reference.iter()).enumerate() {
            let diff = (*o as i64 - *r as i64).abs() as f64;
            max_diff = max_diff.max(diff);
            if diff > tolerance && failures.is_empty() {
                failures.push(ValidationFailure {
                    kind: FailureKind::ToleranceExceeded,
                    message: format!("Byte mismatch at index {}: expected {}, got {}", i, r, o),
                    index: Some(i),
                    expected: Some(*r as f64),
                    actual: Some(*o as f64),
                });
            }
        }
        max_diff
    }

    /// NaN in the output where the reference is not NaN at the same index.
    /// Reports the first occurrence. Positions where the reference is NaN are
    /// the value comparison's business (`nan_policy`).
    fn check_nan(
        &self,
        output: &TensorData,
        reference: &TensorData,
    ) -> Option<Vec<ValidationFailure>> {
        let (o, r) = (
            decode_floats_to_f64(output)?,
            decode_floats_to_f64(reference)?,
        );
        let i = o
            .iter()
            .zip(r.iter())
            .position(|(o, r)| o.is_nan() && !r.is_nan())?;
        Some(vec![ValidationFailure {
            kind: FailureKind::NaNDetected,
            message: format!("NaN at index {} where the reference is {:e}", i, r[i]),
            index: Some(i),
            expected: Some(r[i]),
            actual: None,
        }])
    }

    /// Inf in the output where the reference is not the same Inf at the same
    /// index. Reports the first occurrence.
    fn check_inf(
        &self,
        output: &TensorData,
        reference: &TensorData,
    ) -> Option<Vec<ValidationFailure>> {
        let (o, r) = (
            decode_floats_to_f64(output)?,
            decode_floats_to_f64(reference)?,
        );
        let i = o
            .iter()
            .zip(r.iter())
            .position(|(o, r)| o.is_infinite() && o != r)?;
        Some(vec![ValidationFailure {
            kind: FailureKind::InfDetected,
            message: format!("{} at index {} where the reference is {:e}", o[i], i, r[i]),
            index: Some(i),
            expected: Some(r[i]),
            actual: Some(o[i]),
        }])
    }

    /// Check invariants on the output.
    fn check_invariants(
        &self,
        output: &TensorData,
        invariants: &InvariantConfig,
    ) -> Option<Vec<ValidationFailure>> {
        let mut failures = Vec::new();

        if invariants.non_negative {
            match output.dtype {
                DType::Float32 => {
                    let vals = bytemuck_cast_slice::<f32>(&output.data);
                    for (i, v) in vals.iter().enumerate() {
                        if *v < 0.0 {
                            failures.push(ValidationFailure {
                                kind: FailureKind::InvariantViolation,
                                message: format!(
                                    "Non-negative invariant violated at index {}: value={}",
                                    i, v
                                ),
                                index: Some(i),
                                expected: None,
                                actual: Some(*v as f64),
                            });
                            break;
                        }
                    }
                }
                DType::Float64 => {
                    let vals = bytemuck_cast_slice::<f64>(&output.data);
                    for (i, v) in vals.iter().enumerate() {
                        if *v < 0.0 {
                            failures.push(ValidationFailure {
                                kind: FailureKind::InvariantViolation,
                                message: format!(
                                    "Non-negative invariant violated at index {}: value={}",
                                    i, v
                                ),
                                index: Some(i),
                                expected: None,
                                actual: Some(*v),
                            });
                            break;
                        }
                    }
                }
                _ => {}
            }
        }

        if invariants.shape_preserved {
            let expected_strides = TensorData::compute_contiguous_strides(&output.shape);
            if output.strides != expected_strides || !output.is_contiguous() {
                // Check that the number of elements is preserved regardless of layout
                let total_elements: usize = output.shape.iter().product();
                let expected_elements: usize = output.shape.iter().product();
                if total_elements != expected_elements {
                    failures.push(ValidationFailure {
                        kind: FailureKind::InvariantViolation,
                        message: format!(
                            "Shape preserved invariant violated: expected {} elements, got {}",
                            expected_elements, total_elements
                        ),
                        index: None,
                        expected: None,
                        actual: None,
                    });
                }
            }
        }

        // Strict, reference-independent: any NaN / Inf in the output fails,
        // even where the reference has the same value. (`check_nan` and
        // `check_inf` compare with the reference instead.)
        if invariants.no_nan || invariants.no_inf {
            if let Some(vals) = decode_floats_to_f64(output) {
                for (enabled, what, pred) in [
                    (invariants.no_nan, "no_nan", f64::is_nan as fn(f64) -> bool),
                    (
                        invariants.no_inf,
                        "no_inf",
                        f64::is_infinite as fn(f64) -> bool,
                    ),
                ] {
                    if !enabled {
                        continue;
                    }
                    if let Some(i) = vals.iter().position(|v| pred(*v)) {
                        failures.push(ValidationFailure {
                            kind: FailureKind::InvariantViolation,
                            message: format!(
                                "{} invariant violated at index {}: value={}",
                                what, i, vals[i]
                            ),
                            index: Some(i),
                            expected: None,
                            actual: Some(vals[i]),
                        });
                    }
                }
            }
        }

        if failures.is_empty() {
            None
        } else {
            Some(failures)
        }
    }
}

/// Helper to cast byte slices to typed slices.
pub(crate) fn bytemuck_cast_slice<T: bytemuck::Pod>(bytes: &[u8]) -> &[T] {
    bytemuck::cast_slice(bytes)
}

/// Helper to cast mutable byte slices to typed slices.
pub(crate) fn bytemuck_cast_slice_mut<T: bytemuck::Pod>(bytes: &mut [u8]) -> &mut [T] {
    bytemuck::cast_slice_mut(bytes)
}

// Add bytemuck dependency

/// Whether a dtype is a floating-point type.
pub(crate) fn is_float_dtype(d: DType) -> bool {
    matches!(
        d,
        DType::Float16 | DType::BFloat16 | DType::Float32 | DType::Float64
    )
}

/// Decode any float tensor's element values to `f64`. Returns `None` for
/// non-float dtypes. Used by the fp64-oracle comparison path, where the
/// reference is computed in fp64 and the output may be a lower precision.
pub(crate) fn decode_floats_to_f64(t: &TensorData) -> Option<Vec<f64>> {
    match t.dtype {
        DType::Float32 => Some(
            bytemuck_cast_slice::<f32>(&t.data)
                .iter()
                .map(|v| *v as f64)
                .collect(),
        ),
        DType::Float64 => Some(bytemuck_cast_slice::<f64>(&t.data).to_vec()),
        DType::Float16 => Some(
            bytemuck_cast_slice::<u16>(&t.data)
                .iter()
                .map(|b| f16_to_f32(*b) as f64)
                .collect(),
        ),
        DType::BFloat16 => Some(
            bytemuck_cast_slice::<u16>(&t.data)
                .iter()
                .map(|b| bf16_to_f32(*b) as f64)
                .collect(),
        ),
        _ => None,
    }
}

/// How an output/reference pair compares once either side is non-finite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pair {
    /// Both finite: the tolerance test decides.
    Finite,
    /// Same non-finite value (NaN and NaN, or the same infinity), or a NaN
    /// reference under `NanPolicy::Any`: passes, contributes no error.
    Match,
    /// Any other non-finite combination: fails.
    Mismatch,
}

/// Element-wise NaN/Inf semantics shared by the value comparison and the
/// error statistics. With `r` the reference and `o` the output:
/// `r` NaN needs `o` NaN (unless `nan_policy = "any"`); `r` ±Inf needs the
/// same infinity; `r` finite needs `o` finite.
fn classify_pair(o: f64, r: f64, policy: NanPolicy) -> Pair {
    if o.is_finite() && r.is_finite() {
        Pair::Finite
    } else if r.is_nan() {
        if o.is_nan() || policy == NanPolicy::Any {
            Pair::Match
        } else {
            Pair::Mismatch
        }
    } else if o == r {
        Pair::Match
    } else {
        Pair::Mismatch
    }
}

/// Compare two already-decoded f64 value slices under an absolute tolerance,
/// with NaN/Inf compared element-wise (`classify_pair`). Returns
/// `(max_diff, max_rel_diff, failures)` with the first failure recorded.
/// Non-finite pairs are judged by `classify_pair` and never enter `max_diff` /
/// `max_rel_diff`, which stay finite (JSON has no Inf/NaN: serde writes
/// `null`); a mismatch is reported through `failures` instead.
fn compare_f64_slices(
    output: &[f64],
    reference: &[f64],
    tolerance: f64,
    nan_policy: NanPolicy,
    oracle: bool,
) -> (f64, f64, Vec<ValidationFailure>) {
    let mut max_diff: f64 = 0.0;
    let mut max_rel_diff: f64 = 0.0;
    let mut failures = Vec::new();
    let path = if oracle { " (fp64 oracle)" } else { "" };

    for (i, (o, r)) in output.iter().zip(reference.iter()).enumerate() {
        let (diff, rel_diff, failed) = match classify_pair(*o, *r, nan_policy) {
            Pair::Match => (0.0, 0.0, false),
            Pair::Mismatch => (0.0, 0.0, true),
            Pair::Finite => {
                let diff = (*o - *r).abs();
                let rel_diff = if *r != 0.0 { diff / r.abs() } else { diff };
                (diff, rel_diff, diff > tolerance)
            }
        };
        max_diff = max_diff.max(diff);
        max_rel_diff = max_rel_diff.max(rel_diff);
        if failed && failures.is_empty() {
            let message = if o.is_finite() && r.is_finite() {
                format!(
                    "Tolerance exceeded at index {}{}: |{:.6e} - {:.6e}| = {:.3e} > tol {:.3e}",
                    i, path, o, r, diff, tolerance
                )
            } else {
                format!(
                    "Non-finite mismatch at index {}{}: output {} vs reference {}",
                    i, path, o, r
                )
            };
            failures.push(ValidationFailure {
                kind: FailureKind::ToleranceExceeded,
                message,
                index: Some(i),
                expected: Some(*r),
                actual: Some(*o),
            });
        }
    }

    (max_diff, max_rel_diff, failures)
}

// =============================================================================
// Float conversions (shared by value comparison, NaN/Inf checks, error stats)
// =============================================================================

/// Convert IEEE-754 half-precision (fp16) bits to f32.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let sign32 = sign << 31;
            let mant32 = mant << 13;
            let exp32 = 127 - 15 + 1;
            f32::from_bits(sign32 | ((exp32 as u32) << 23) | mant32) - f32::from_bits(1u32 << 23)
        }
    } else if exp == 31 {
        // fp16 Inf/NaN -> f32 Inf/NaN: exponent field must be all ones (0xFF).
        let signed = (sign << 31) | (0xFFu32 << 23) | (mant << 13);
        f32::from_bits(signed)
    } else {
        let sign32 = sign << 31;
        let exp32 = (exp + 127 - 15) as u32;
        let mant32 = mant << 13;
        f32::from_bits(sign32 | (exp32 << 23) | mant32)
    }
}

/// Convert bfloat16 bits (1 sign, 8 exp, 7 mantissa) to f32.
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 7) & 0xFF) as u32;
    let mant = (bits & 0x7F) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let sign32 = sign << 31;
            let mant32 = mant << 16;
            let exp32 = 1;
            f32::from_bits(sign32 | (exp32 << 23) | mant32) - f32::from_bits(1u32 << 23)
        }
    } else if exp == 255 {
        f32::from_bits((sign << 31) | (0xFFu32 << 23) | (mant << 16))
    } else {
        let sign32 = sign << 31;
        let exp32 = exp;
        let mant32 = mant << 16;
        f32::from_bits(sign32 | (exp32 << 23) | mant32)
    }
}

// =============================================================================
// ULP (units-in-the-last-place) distance
// =============================================================================
//
// Sign-magnitude floats become monotonically-ordered integers via the standard
// transform (flip sign bit for positives, flip all bits for negatives); the
// absolute difference of the ordered keys is the ULP distance. Non-finite
// inputs yield u64::MAX (treated as "infinitely far").

fn f32_ulp(a: f32, b: f32) -> u64 {
    if !a.is_finite() || !b.is_finite() {
        return u64::MAX;
    }
    let key = |x: f32| -> u32 {
        let bits = x.to_bits();
        if bits >> 31 == 0 {
            bits | 0x8000_0000
        } else {
            !bits
        }
    };
    let (ka, kb) = (key(a), key(b));
    (ka.max(kb) - ka.min(kb)) as u64
}

fn f64_ulp(a: f64, b: f64) -> u64 {
    if !a.is_finite() || !b.is_finite() {
        return u64::MAX;
    }
    let key = |x: f64| -> u64 {
        let bits = x.to_bits();
        if bits >> 63 == 0 {
            bits | 0x8000_0000_0000_0000
        } else {
            !bits
        }
    };
    let (ka, kb) = (key(a), key(b));
    ka.max(kb) - ka.min(kb)
}

/// ULP distance for 16-bit sign-magnitude floats (fp16 or bf16) from raw bits.
/// `finite` reports whether both values are finite in f32 space.
fn u16_ulp(a: u16, b: u16, finite: bool) -> u64 {
    if !finite {
        return u64::MAX;
    }
    let key = |x: u16| -> u16 {
        if x >> 15 == 0 {
            x | 0x8000
        } else {
            !x
        }
    };
    let (ka, kb) = (key(a), key(b));
    (ka.max(kb) - ka.min(kb)) as u64
}

/// Streaming accumulator for element-wise error statistics.
struct StatsAccum {
    abs_errs: Vec<f64>,
    sum_abs: f64,
    max_abs: f64,
    sum_rel: f64,
    max_rel: f64,
    rel_count: usize,
    sum_ulp: f64,
    max_ulp: u64,
    num_exceeding: usize,
    tol: f64,
    nan_policy: NanPolicy,
}

impl StatsAccum {
    fn with_capacity(n: usize, tol: f64, nan_policy: NanPolicy) -> Self {
        Self {
            abs_errs: Vec::with_capacity(n),
            sum_abs: 0.0,
            max_abs: 0.0,
            sum_rel: 0.0,
            max_rel: 0.0,
            rel_count: 0,
            sum_ulp: 0.0,
            max_ulp: 0,
            num_exceeding: 0,
            tol,
            nan_policy,
        }
    }

    fn push(&mut self, o: f64, r: f64, ulp: u64) {
        // Matching NaN/Inf pairs are exact; any other non-finite pair is an
        // infinite error (sorts last; signals a blow-up).
        let (abs, ulp) = match classify_pair(o, r, self.nan_policy) {
            Pair::Match => (0.0, 0),
            Pair::Mismatch => (f64::INFINITY, u64::MAX),
            Pair::Finite => ((o - r).abs(), ulp),
        };
        self.abs_errs.push(abs);
        self.sum_abs += abs;
        self.max_abs = self.max_abs.max(abs);
        if r != 0.0 {
            let rel = abs / r.abs();
            self.sum_rel += rel;
            self.max_rel = self.max_rel.max(rel);
            self.rel_count += 1;
        }
        self.sum_ulp += ulp as f64;
        self.max_ulp = self.max_ulp.max(ulp);
        if abs > self.tol {
            self.num_exceeding += 1;
        }
    }

    fn finish(mut self) -> ErrorStats {
        let count = self.abs_errs.len();
        self.abs_errs
            .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |p: f64| -> f64 {
            if count == 0 {
                0.0
            } else {
                let idx = ((p * (count as f64 - 1.0)).round() as usize).min(count - 1);
                self.abs_errs[idx]
            }
        };
        ErrorStats {
            count,
            num_exceeding: self.num_exceeding,
            max_abs: self.max_abs,
            mean_abs: if count > 0 {
                self.sum_abs / count as f64
            } else {
                0.0
            },
            p50_abs: pct(0.50),
            p90_abs: pct(0.90),
            p99_abs: pct(0.99),
            max_rel: self.max_rel,
            mean_rel: if self.rel_count > 0 {
                self.sum_rel / self.rel_count as f64
            } else {
                0.0
            },
            max_ulp: self.max_ulp,
            mean_ulp: if count > 0 {
                self.sum_ulp / count as f64
            } else {
                0.0
            },
        }
    }
}

impl Validator {
    /// Tolerance for an `(op, dtype)` pair: the base per-dtype tolerance
    /// widened by the op/dtype tolerance class. Mirrors `compare_values`.
    fn tolerance_for(&self, op_name: &str, dtype: DType) -> f64 {
        let s = match dtype {
            DType::Float32 => "float32",
            DType::Float16 => "float16",
            DType::BFloat16 => "bfloat16",
            DType::Float64 => "float64",
            _ => "float32",
        };
        self.config.get_tolerance(s) * tolerance_multiplier(op_name, dtype)
    }

    /// Compute the full element-wise error distribution for float outputs.
    /// Returns `None` for non-float dtypes or on shape/length mismatch.
    pub fn compute_error_stats(
        &self,
        op_name: &str,
        output: &TensorData,
        reference: &TensorData,
    ) -> Option<ErrorStats> {
        if output.shape != reference.shape {
            return None;
        }
        let tol = self.tolerance_for(op_name, output.dtype);
        // fp64-oracle path: mixed float precisions. Compute the error
        // distribution in f64, keyed to the output dtype's tolerance.
        if output.dtype != reference.dtype {
            if !(is_float_dtype(output.dtype) && is_float_dtype(reference.dtype)) {
                return None;
            }
            let (o64, r64) = (
                decode_floats_to_f64(output)?,
                decode_floats_to_f64(reference)?,
            );
            let mut acc = StatsAccum::with_capacity(o64.len(), tol, self.config.nan_policy);
            for (a, b) in o64.iter().zip(r64.iter()) {
                acc.push(*a, *b, f64_ulp(*a, *b));
            }
            return Some(acc.finish());
        }
        match output.dtype {
            DType::Float32 => {
                let o = bytemuck_cast_slice::<f32>(&output.data);
                let r = bytemuck_cast_slice::<f32>(&reference.data);
                let mut acc = StatsAccum::with_capacity(o.len(), tol, self.config.nan_policy);
                for (a, b) in o.iter().zip(r.iter()) {
                    acc.push(*a as f64, *b as f64, f32_ulp(*a, *b));
                }
                Some(acc.finish())
            }
            DType::Float64 => {
                let o = bytemuck_cast_slice::<f64>(&output.data);
                let r = bytemuck_cast_slice::<f64>(&reference.data);
                let mut acc = StatsAccum::with_capacity(o.len(), tol, self.config.nan_policy);
                for (a, b) in o.iter().zip(r.iter()) {
                    acc.push(*a, *b, f64_ulp(*a, *b));
                }
                Some(acc.finish())
            }
            DType::Float16 => {
                let o = bytemuck_cast_slice::<u16>(&output.data);
                let r = bytemuck_cast_slice::<u16>(&reference.data);
                let mut acc = StatsAccum::with_capacity(o.len(), tol, self.config.nan_policy);
                for (a, b) in o.iter().zip(r.iter()) {
                    let (af, bf) = (f16_to_f32(*a), f16_to_f32(*b));
                    let ulp = u16_ulp(*a, *b, af.is_finite() && bf.is_finite());
                    acc.push(af as f64, bf as f64, ulp);
                }
                Some(acc.finish())
            }
            DType::BFloat16 => {
                let o = bytemuck_cast_slice::<u16>(&output.data);
                let r = bytemuck_cast_slice::<u16>(&reference.data);
                let mut acc = StatsAccum::with_capacity(o.len(), tol, self.config.nan_policy);
                for (a, b) in o.iter().zip(r.iter()) {
                    let (af, bf) = (bf16_to_f32(*a), bf16_to_f32(*b));
                    let ulp = u16_ulp(*a, *b, af.is_finite() && bf.is_finite());
                    acc.push(af as f64, bf as f64, ulp);
                }
                Some(acc.finish())
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_f32_tensor(shape: Vec<usize>, values: Vec<f32>) -> TensorData {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        TensorData::new(shape, DType::Float32, data)
    }

    #[test]
    fn test_validate_pass() {
        let config = ValidationConfig::default();
        let validator = Validator::new(config);

        let output = make_f32_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let reference = make_f32_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);

        let result = validator.validate("test", &output, &reference, 123, None);
        assert!(result.passed);
    }

    #[test]
    fn test_validate_tolerance_fail() {
        let config = ValidationConfig::default();
        let validator = Validator::new(config);

        let output = make_f32_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let reference = make_f32_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 5.0]); // Last value differs

        let result = validator.validate("test", &output, &reference, 123, None);
        assert!(!result.passed);
        assert!(!result.failures.is_empty());
    }

    fn make_f64_tensor(shape: Vec<usize>, values: Vec<f64>) -> TensorData {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        TensorData::new(shape, DType::Float64, data)
    }

    fn make_f16_tensor(shape: Vec<usize>, values: Vec<f32>) -> TensorData {
        // Encode via the round-trip used elsewhere: f32 -> half bits.
        let data: Vec<u8> = values
            .iter()
            .flat_map(|v| {
                // reuse the daemon's half encoding for test fixtures
                let bits = v.to_bits();
                let sign = (bits >> 16) & 0x8000;
                let half = if v.is_nan() {
                    (sign | 0x7E00) as u16
                } else {
                    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
                    let mant = (bits >> 13) & 0x3FF;
                    if exp <= 0 {
                        sign as u16
                    } else if exp >= 31 {
                        (sign | 0x7C00) as u16
                    } else {
                        (sign | ((exp as u32) << 10) | mant) as u16
                    }
                };
                half.to_le_bytes()
            })
            .collect();
        TensorData::new(shape, DType::Float16, data)
    }

    #[test]
    fn test_oracle_f32_output_vs_f64_reference_passes() {
        // fp64 oracle: lower-precision output vs high-precision reference of
        // the same values should validate without a DTypeMismatch.
        let validator = Validator::new(ValidationConfig::default());
        let output = make_f32_tensor(vec![3], vec![1.0, 2.0, 3.0]);
        let reference = make_f64_tensor(vec![3], vec![1.0, 2.0, 3.0]);

        let result = validator.validate("oracle", &output, &reference, 7, None);
        assert!(result.passed, "failures: {:?}", result.failures);
        assert!(!result
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::DTypeMismatch));
        assert!(result.error_stats.is_some());
        assert_eq!(result.error_stats.unwrap().count, 3);
    }

    #[test]
    fn test_oracle_detects_real_error_against_f64() {
        // A genuinely wrong output is still caught against the f64 oracle.
        let validator = Validator::new(ValidationConfig::default());
        let output = make_f32_tensor(vec![3], vec![1.0, 2.0, 9.0]);
        let reference = make_f64_tensor(vec![3], vec![1.0, 2.0, 3.0]);

        let result = validator.validate("oracle", &output, &reference, 7, None);
        assert!(!result.passed);
        assert!(result
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::ToleranceExceeded));
    }

    #[test]
    fn test_oracle_f16_output_vs_f64_reference() {
        // f16 output vs f64 reference — exercises the half-decode oracle path.
        let validator = Validator::new(ValidationConfig::default());
        let output = make_f16_tensor(vec![2], vec![1.0, 2.0]);
        let reference = make_f64_tensor(vec![2], vec![1.0, 2.0]);

        let result = validator.validate("oracle", &output, &reference, 7, None);
        assert!(result.passed, "failures: {:?}", result.failures);
    }

    #[test]
    fn test_tolerance_class_admits_fused_op_error() {
        // A 2e-5 diff exceeds the base float32 tol (1e-5) for a plain op, but
        // the attention tolerance class (×2.5 -> 2.5e-5) admits it.
        let validator = Validator::new(ValidationConfig::default());
        let output = make_f32_tensor(vec![2], vec![1.0, 2.000_02]);
        let reference = make_f32_tensor(vec![2], vec![1.0, 2.0]);

        let plain = validator.validate("elementwise", &output, &reference, 1, None);
        assert!(
            !plain.passed,
            "plain op should reject a 2e-5 diff at 1e-5 tol"
        );

        let fused = validator.validate("attention", &output, &reference, 1, None);
        assert!(
            fused.passed,
            "attention tolerance class should admit it: {:?}",
            fused.failures
        );
    }

    #[test]
    fn test_validate_shape_mismatch() {
        let config = ValidationConfig::default();
        let validator = Validator::new(config);

        let output = make_f32_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let reference = make_f32_tensor(vec![4], vec![1.0, 2.0, 3.0, 4.0]);

        let result = validator.validate("test", &output, &reference, 123, None);
        assert!(!result.passed);
        assert!(result
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::ShapeMismatch));
    }

    #[test]
    fn test_validate_nan_detection() {
        let config = ValidationConfig::default();
        let validator = Validator::new(config);

        let output = make_f32_tensor(vec![4], vec![1.0, f32::NAN, 3.0, 4.0]);
        let reference = make_f32_tensor(vec![4], vec![1.0, 2.0, 3.0, 4.0]);

        let result = validator.validate("test", &output, &reference, 123, None);
        assert!(!result.passed);
        assert!(result
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::NaNDetected));
    }

    #[test]
    fn test_f32_ulp_distance() {
        assert_eq!(f32_ulp(1.0, 1.0), 0);
        // One ULP above 1.0.
        let next = f32::from_bits(1.0f32.to_bits() + 1);
        assert_eq!(f32_ulp(1.0, next), 1);
        // Under the monotonic-key transform, -0.0 and +0.0 are adjacent (1 ULP).
        assert_eq!(f32_ulp(-0.0, 0.0), 1);
        // Non-finite -> saturates.
        assert_eq!(f32_ulp(1.0, f32::NAN), u64::MAX);
        assert_eq!(f32_ulp(1.0, f32::INFINITY), u64::MAX);
    }

    #[test]
    fn test_f16_inf_nan_conversion_fixed() {
        // fp16 +Inf = 0x7C00, NaN = 0x7E00 must decode to f32 Inf/NaN.
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
        // A normal fp16 value (1.0 = 0x3C00) still decodes correctly.
        assert_eq!(f16_to_f32(0x3C00), 1.0);
    }

    #[test]
    fn test_error_stats_basic() {
        let config = ValidationConfig::default(); // float32 tol = 1e-5
        let validator = Validator::new(config);

        // diffs: 0, 0, 0.5, 2.0  -> two exceed tol; max_abs = 2.0
        let output = make_f32_tensor(vec![4], vec![1.0, 2.0, 3.5, 6.0]);
        let reference = make_f32_tensor(vec![4], vec![1.0, 2.0, 3.0, 4.0]);

        let stats = validator
            .compute_error_stats("elementwise", &output, &reference)
            .expect("float stats");
        assert_eq!(stats.count, 4);
        assert_eq!(stats.num_exceeding, 2);
        assert!((stats.max_abs - 2.0).abs() < 1e-9);
        assert!((stats.mean_abs - (0.0 + 0.0 + 0.5 + 2.0) / 4.0).abs() < 1e-9);
        // max relative error is at the last element: 2.0 / 4.0 = 0.5
        assert!((stats.max_rel - 0.5).abs() < 1e-9);
        assert!(stats.max_ulp > 0);
    }

    #[test]
    fn test_error_stats_attached_to_result() {
        let validator = Validator::new(ValidationConfig::default());
        let output = make_f32_tensor(vec![3], vec![1.0, 2.0, 3.0]);
        let reference = make_f32_tensor(vec![3], vec![1.0, 2.0, 3.0]);
        let result = validator.validate("test", &output, &reference, 1, None);
        assert!(result.passed);
        let stats = result.error_stats.expect("stats present on pass");
        assert_eq!(stats.count, 3);
        assert_eq!(stats.max_abs, 0.0);
    }

    #[test]
    fn test_f16_nan_detected() {
        let validator = Validator::new(ValidationConfig::default());
        // output fp16 [1.0, NaN] = [0x3C00, 0x7E00] against a finite reference [1.0, 1.0]
        let f16 = |bits: [u16; 2]| {
            let data: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            TensorData::new(vec![2], DType::Float16, data)
        };
        let output = f16([0x3C00, 0x7E00]);
        let result = validator.validate("test", &output, &f16([0x3C00, 0x3C00]), 1, None);
        assert!(!result.passed);
        assert!(result
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::NaNDetected));
        // The same NaN in the reference: a correct, NaN-propagating output.
        let result = validator.validate("test", &output, &f16([0x3C00, 0x7E00]), 1, None);
        assert!(result.passed, "{:?}", result.failures);
    }

    // ---- NaN/Inf compared element-wise with the reference (#84, #93) ----

    fn no_nan_inf_checks() -> ValidationConfig {
        ValidationConfig {
            check_nan: false,
            check_inf: false,
            ..ValidationConfig::default()
        }
    }

    #[test]
    fn nan_matching_reference_nan_passes_with_default_checks() {
        let v = Validator::new(ValidationConfig::default());
        let x = make_f32_tensor(
            vec![4],
            vec![1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        );
        let result = v.validate("identity", &x, &x, 1, None);
        assert!(result.passed, "{:?}", result.failures);
        assert_eq!(result.max_diff, 0.0);
        let stats = result.error_stats.unwrap();
        assert_eq!((stats.num_exceeding, stats.max_ulp), (0, 0));
    }

    #[test]
    fn nan_output_against_finite_reference_fails_even_with_check_nan_off() {
        let v = Validator::new(no_nan_inf_checks());
        let out = make_f32_tensor(vec![3], vec![1.0, f32::NAN, 3.0]);
        let reference = make_f32_tensor(vec![3], vec![1.0, 2.0, 3.0]);
        let result = v.validate("test", &out, &reference, 1, None);
        assert!(!result.passed);
        assert_eq!(result.failures[0].kind, FailureKind::ToleranceExceeded);
        assert_eq!(result.failures[0].index, Some(1));
        assert!(result.max_diff.is_finite());
    }

    #[test]
    fn finite_output_against_nan_reference_fails_unless_nan_policy_any() {
        // relu written as where(x > 0, x, 0) maps NaN to 0; np.maximum propagates it.
        let out = make_f32_tensor(vec![2], vec![0.0, 1.0]);
        let reference = make_f32_tensor(vec![2], vec![f32::NAN, 1.0]);
        let strict = Validator::new(ValidationConfig::default());
        let result = strict.validate("relu", &out, &reference, 1, None);
        assert!(!result.passed);
        assert!(result.failures[0]
            .message
            .contains("Non-finite mismatch at index 0"));

        let any = Validator::new(ValidationConfig {
            nan_policy: NanPolicy::Any,
            ..ValidationConfig::default()
        });
        let result = any.validate("relu", &out, &reference, 1, None);
        assert!(result.passed, "{:?}", result.failures);
        // "any" only relaxes positions where the reference is NaN.
        let bad = make_f32_tensor(vec![2], vec![0.0, f32::NAN]);
        assert!(!any.validate("relu", &bad, &reference, 1, None).passed);
    }

    #[test]
    fn same_infinity_passes_opposite_infinity_fails() {
        for cfg in [ValidationConfig::default(), no_nan_inf_checks()] {
            let v = Validator::new(cfg);
            let pos = make_f32_tensor(vec![1], vec![f32::INFINITY]);
            let neg = make_f32_tensor(vec![1], vec![f32::NEG_INFINITY]);
            let one = make_f32_tensor(vec![1], vec![1.0]);
            assert!(v.validate("t", &pos, &pos, 1, None).passed);
            assert!(!v.validate("t", &pos, &neg, 1, None).passed);
            assert!(!v.validate("t", &pos, &one, 1, None).passed);
            assert!(!v.validate("t", &one, &pos, 1, None).passed);
        }
    }

    #[test]
    fn inf_check_reports_only_unmatched_infinities() {
        let v = Validator::new(ValidationConfig::default());
        let out = make_f32_tensor(vec![3], vec![f32::INFINITY, 2.0, f32::NEG_INFINITY]);
        let reference = make_f32_tensor(vec![3], vec![f32::INFINITY, 2.0, 3.0]);
        let result = v.validate("t", &out, &reference, 1, None);
        let inf: Vec<_> = result
            .failures
            .iter()
            .filter(|f| f.kind == FailureKind::InfDetected)
            .collect();
        assert_eq!(inf.len(), 1);
        assert_eq!(inf[0].index, Some(2));
    }

    #[test]
    fn oracle_path_compares_nan_and_inf_with_the_fp64_reference() {
        let v = Validator::new(ValidationConfig::default());
        let out = make_f32_tensor(vec![3], vec![f32::NAN, f32::INFINITY, 1.0]);
        let good = make_f64_tensor(vec![3], vec![f64::NAN, f64::INFINITY, 1.0]);
        assert!(v.validate("t", &out, &good, 1, None).passed);
        let finite = make_f64_tensor(vec![3], vec![0.5, f64::INFINITY, 1.0]);
        let result = v.validate("t", &out, &finite, 1, None);
        assert!(!result.passed);
        assert!(result
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::NaNDetected && f.index == Some(0)));
    }

    #[test]
    fn no_nan_and_no_inf_invariants_reject_any_non_finite_output() {
        let v = Validator::new(ValidationConfig::default());
        let x = make_f32_tensor(vec![3], vec![1.0, f32::NAN, f32::INFINITY]);
        assert!(v.validate("t", &x, &x, 1, None).passed);
        let strict = InvariantConfig {
            no_nan: true,
            no_inf: true,
            ..InvariantConfig::default()
        };
        let result = v.validate("t", &x, &x, 1, Some(&strict));
        assert!(!result.passed);
        let idx: Vec<_> = result.failures.iter().map(|f| f.index).collect();
        assert_eq!(idx, vec![Some(1), Some(2)]);
        assert!(result
            .failures
            .iter()
            .all(|f| f.kind == FailureKind::InvariantViolation));
    }
}
