use num::{Float, FromPrimitive};
use std::ops::{AddAssign, SubAssign};

use crate::count::Count;
use crate::stats::Univariate;
use serde::{Deserialize, Serialize};
/// Computes central moments using Welford's algorithm.
/// # References
/// [^1]: [Wikipedia article on algorithms for calculating variance](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Covariance)
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(from = "CentralMomentsState<F>", into = "CentralMomentsState<F>")]
pub struct CentralMoments<F: Float + FromPrimitive + AddAssign + SubAssign> {
    pub delta: F,
    pub sum_delta: F,
    /// Mean of sum of differences.
    pub m1: F,
    /// Sums of powers of differences from the mean order 1.
    pub m2: F,
    /// Sums of powers of differences from the mean order 2.
    pub m3: F,
    /// Sums of powers of differences from the mean order 3.
    pub m4: F,
    /// Sums of powers of differences from the mean order 4.
    pub count: Count<F>,
    scale: F,
}

#[derive(Serialize, Deserialize)]
struct CentralMomentsState<F: Float + FromPrimitive + AddAssign + SubAssign> {
    delta: F,
    sum_delta: F,
    #[serde(rename = "m1")]
    m1_or_scale: F,
    m2: F,
    m3: F,
    m4: F,
    count: Count<F>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_unscaled_moments() {
        let legacy = (1.0_f64, 2.0_f64, 6.0_f64, 8.0_f64, 0.0_f64, 32.0_f64, 3.0_f64);
        let bytes = bincode::serialize(&legacy).unwrap();
        let mut moments: CentralMoments<f64> = bincode::deserialize(&bytes).unwrap();
        assert_eq!(moments.count.get(), 3.0);
        assert_eq!(moments.m2, 8.0);
        assert_eq!(moments.m4, 32.0);
        let x = moments.scale_observation(1e200);
        assert!((1.0..2.0).contains(&x));
        assert!(moments.m2.is_finite());
    }
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> From<CentralMomentsState<F>>
    for CentralMoments<F>
{
    fn from(saved: CentralMomentsState<F>) -> Self {
        let mut count = saved.count;
        let scaled = count.count.is_sign_negative();
        count.count = count.count.abs();
        let scale = if scaled {
            saved.m1_or_scale
        } else if saved.sum_delta == F::zero() && saved.m2 == F::zero() {
            F::zero()
        } else {
            F::one()
        };
        Self {
            delta: saved.delta,
            sum_delta: saved.sum_delta,
            m1: if scaled { F::zero() } else { saved.m1_or_scale },
            m2: saved.m2,
            m3: saved.m3,
            m4: saved.m4,
            count,
            scale,
        }
    }
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> From<CentralMoments<F>>
    for CentralMomentsState<F>
{
    fn from(value: CentralMoments<F>) -> Self {
        let mut count = value.count;
        count.count = -count.count;
        Self {
            delta: value.delta,
            sum_delta: value.sum_delta,
            m1_or_scale: value.scale,
            m2: value.m2,
            m3: value.m3,
            m4: value.m4,
            count,
        }
    }
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> Default for CentralMoments<F> {
    fn default() -> Self {
        let _0 = F::from_f64(0.).unwrap();
        Self {
            delta: _0,
            sum_delta: _0,
            m1: _0,
            m2: _0,
            m3: _0,
            m4: _0,
            count: Count::new(),
            scale: _0,
        }
    }
}
impl<F: Float + FromPrimitive + AddAssign + SubAssign> CentralMoments<F> {
    pub fn new() -> Self {
        Self::default()
    }

    fn power_of_two_scale(magnitude: F) -> F {
        let two = F::one() + F::one();
        let (mantissa, exponent, _) = magnitude.integer_decode();
        let exponent = i32::from(exponent) + mantissa.ilog2() as i32;
        let min_normal = F::min_positive_value();
        if magnitude < min_normal {
            let (mantissa, min_exponent, _) = min_normal.integer_decode();
            let min_exponent = i32::from(min_exponent) + mantissa.ilog2() as i32;
            min_normal * two.powi(exponent - min_exponent)
        } else {
            two.powi(exponent)
        }
    }

    #[inline(always)]
    pub(crate) fn scale_observation(&mut self, x: F) -> F {
        let magnitude = x.abs();
        let lower = F::epsilon().sqrt();
        let upper = lower.recip();
        if self.scale == F::one() && magnitude <= upper {
            return x;
        }
        if magnitude == F::zero() || !magnitude.is_finite() {
            return x;
        }
        if self.scale == F::zero() {
            self.scale = if magnitude < lower || magnitude > upper {
                Self::power_of_two_scale(magnitude)
            } else {
                F::one()
            };
        } else if magnitude / self.scale > upper {
            let new_scale = Self::power_of_two_scale(magnitude);
            let ratio = self.scale / new_scale;
            let square = ratio * ratio;
            self.sum_delta = self.sum_delta * ratio;
            self.m2 = self.m2 * square;
            self.m3 = self.m3 * (square * ratio);
            self.m4 = self.m4 * (square * square);
            self.scale = new_scale;
        }
        x / self.scale
    }
    #[inline(always)]
    pub fn update_delta(&mut self, x: F) {
        self.delta = (x - self.sum_delta) / self.count.get()
    }
    #[inline(always)]
    pub fn update_sum_delta(&mut self) {
        self.sum_delta += self.delta
    }
    #[inline(always)]
    pub fn update_m1(&mut self, x: F) {
        self.m1 = (x - self.sum_delta) * self.delta * (self.count.get() - F::from_f64(1.).unwrap())
    }
    #[inline(always)]
    pub fn update_m2(&mut self) {
        self.m2 += self.m1
    }
    #[inline(always)]
    pub fn update_m3(&mut self) {
        self.m3 += self.m1 * self.delta * (self.count.get() - F::from_f64(2.).unwrap())
            - F::from_f64(3.).unwrap() * self.delta * self.m2
    }
    #[inline(always)]
    pub fn update_m4(&mut self) {
        let delta_square = self.delta * self.delta;
        let n = self.count.get();
        self.m4 += self.m1
            * delta_square
            * (n * n
                - F::from_f64(3.).unwrap() * n
                + F::from_f64(3.).unwrap())
            + F::from_f64(6.).unwrap() * delta_square * self.m2
            - F::from_f64(4.).unwrap() * self.delta * self.m3
    }
}
