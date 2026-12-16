//! Probability helpers for MoE expert reads (`cost-model.md` §2).

use std::collections::HashMap;

/// Standard normal CDF, Φ(x) = ½·erfc(−x/√2), to full double precision.
pub fn ndtr(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// P(expert touched in one step) = 1 − (1 − p)^(ρ·T). O(1).
pub fn touched_probability(p: f64, tokens: f64, rho: f64) -> f64 {
    1.0 - (1.0 - p.clamp(0.0, 1.0)).powf(rho * tokens)
}

/// Grid points of the expected-maximum integral (matches the reference).
const GRID: usize = 4097;

/// E[max_d X_d] for independent X_d ~ N(μ_d, σ²_d), truncated at 0 (times are ≥ 0).
///
/// The integral of 1 − Π_d Φ((x − μ_d)/σ_d) over x ∈ [0, max(μ + 8σ)] by the trapezoid rule
/// on 4097 points, exactly as the reference. O(D·G).
pub fn expected_max_normal(mu: &[f64], var: &[f64]) -> f64 {
    if mu.is_empty() {
        return 0.0;
    }
    let sd: Vec<f64> = var.iter().map(|v| v.max(0.0).sqrt()).collect();
    if sd.iter().all(|s| *s == 0.0) {
        return mu
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .max(0.0);
    }
    let hi = mu
        .iter()
        .zip(&sd)
        .map(|(m, s)| m + 8.0 * s)
        .fold(f64::NEG_INFINITY, f64::max);
    if hi <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let step = hi / (GRID - 1) as f64;
    // Devices that share the same (μ, σ) have the same Φ at every grid point, so Φ is evaluated
    // once per distinct pair (compared by bits) and the product is still taken over every
    // device in the original order: same factors, same order, bit-identical result.
    let mut uniq: Vec<(f64, f64)> = Vec::new();
    let mut seen: HashMap<(u64, u64), usize> = HashMap::new();
    let idx: Vec<usize> = mu
        .iter()
        .zip(&sd)
        .map(|(m, s)| {
            *seen.entry((m.to_bits(), s.to_bits())).or_insert_with(|| {
                uniq.push((*m, *s));
                uniq.len() - 1
            })
        })
        .collect();
    let mut vals = vec![0.0_f64; uniq.len()];
    let mut f = |x: f64| {
        for (v, &(m, s)) in vals.iter_mut().zip(&uniq) {
            *v = if s > 0.0 {
                ndtr((x - m) / s)
            } else if x >= m {
                1.0
            } else {
                0.0
            };
        }
        let mut prod = 1.0;
        for &k in &idx {
            prod *= vals[k];
        }
        1.0 - prod
    };
    let mut total = 0.0;
    let mut prev = f(0.0);
    for i in 1..GRID {
        #[allow(clippy::cast_precision_loss)]
        let x = if i == GRID - 1 { hi } else { i as f64 * step };
        let cur = f(x);
        total += f64::midpoint(prev, cur) * step;
        prev = cur;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndtr_values() {
        assert!((ndtr(0.0) - 0.5).abs() < 1e-16);
        assert!((ndtr(1.959_963_984_540_054) - 0.975).abs() < 1e-15);
        assert!(ndtr(-40.0) >= 0.0 && ndtr(40.0) <= 1.0);
    }

    #[test]
    fn degenerate_max() {
        assert!((expected_max_normal(&[2.0, 1.0], &[0.0, 0.0]) - 2.0).abs() < 1e-15);
        assert_eq!(expected_max_normal(&[], &[]), 0.0);
    }

    /// The plain O(D·G) evaluation this module used before deduplication.
    fn expected_max_normal_reference(mu: &[f64], var: &[f64]) -> f64 {
        if mu.is_empty() {
            return 0.0;
        }
        let sd: Vec<f64> = var.iter().map(|v| v.max(0.0).sqrt()).collect();
        if sd.iter().all(|s| *s == 0.0) {
            return mu
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .max(0.0);
        }
        let hi = mu
            .iter()
            .zip(&sd)
            .map(|(m, s)| m + 8.0 * s)
            .fold(f64::NEG_INFINITY, f64::max);
        if hi <= 0.0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let step = hi / (GRID - 1) as f64;
        let f = |x: f64| {
            let mut prod = 1.0;
            for (m, s) in mu.iter().zip(&sd) {
                prod *= if *s > 0.0 {
                    ndtr((x - m) / s)
                } else if x >= *m {
                    1.0
                } else {
                    0.0
                };
            }
            1.0 - prod
        };
        let mut total = 0.0;
        let mut prev = f(0.0);
        for i in 1..GRID {
            #[allow(clippy::cast_precision_loss)]
            let x = if i == GRID - 1 { hi } else { i as f64 * step };
            let cur = f(x);
            total += f64::midpoint(prev, cur) * step;
            prev = cur;
        }
        total
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

        /// Deduplicating (μ, σ) pairs must not change a single bit, whatever the mix of
        /// repeats, zero or negative variances, negative means and device counts (up to 1024).
        #[test]
        fn dedup_is_bit_identical(
            pool in proptest::collection::vec(
                (-2.0_f64..5.0, proptest::prop_oneof![
                    proptest::strategy::Just(0.0_f64),
                    proptest::strategy::Just(-0.0_f64),
                    proptest::strategy::Just(-1.0_f64),
                    0.0_f64..4.0,
                    1e-12_f64..1e-6,
                ]),
                1..6,
            ),
            picks in proptest::collection::vec(0_usize..1000, 1..1025),
        ) {
            let mu: Vec<f64> = picks.iter().map(|k| pool[k % pool.len()].0).collect();
            let var: Vec<f64> = picks.iter().map(|k| pool[k % pool.len()].1).collect();
            proptest::prop_assert_eq!(
                expected_max_normal(&mu, &var).to_bits(),
                expected_max_normal_reference(&mu, &var).to_bits()
            );
        }

        /// The same when no pair repeats.
        #[test]
        fn distinct_is_bit_identical(
            dev in proptest::collection::vec((-2.0_f64..5.0, 0.0_f64..4.0), 1..65),
        ) {
            let mu: Vec<f64> = dev.iter().map(|d| d.0).collect();
            let var: Vec<f64> = dev.iter().map(|d| d.1).collect();
            proptest::prop_assert_eq!(
                expected_max_normal(&mu, &var).to_bits(),
                expected_max_normal_reference(&mu, &var).to_bits()
            );
        }
    }
}
