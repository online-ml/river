use num::{Float, FromPrimitive};
use std::ops::{AddAssign, SubAssign};

use crate::mean::Mean;
use crate::stats::{Revertable, RollableUnivariate, Univariate};
use serde::{Deserialize, Serialize};
/// Running variance using Belford Algorithm.
/// # Arguments
/// * `ddof` - Delta Degrees of Freedom. The divisor used in calculations is `n - ddof`, where `n` represents the number of seen elements.
/// # Examples
/// ```
/// use river::variance::Variance;
/// use river::stats::{Univariate, Revertable};
/// let data: Vec<f64> = vec![3., 5., 4., 7., 10., 12.];
/// let data_revert = data.clone();
/// let mut running_variance: Variance<f64> = Variance::default();
/// for x in data.into_iter(){
///     running_variance.update(x);
/// }
/// assert!((running_variance.get() - 12.566666666666668).abs() < 1e-12);
/// // You can revert the variance
///
/// for x in data_revert.into_iter().rev(){
///     running_variance.revert(x);
/// }
/// assert_eq!(running_variance.get(), 0.);
/// ```
/// # References
/// [^1]: [Wikipedia article on algorithms for calculating variance](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Covariance)
///
/// [^2]: [Chan, T.F., Golub, G.H. and LeVeque, R.J., 1983. Algorithms for computing the sample variance: Analysis and recommendations. The American Statistician, 37(3), pp.242-247.](https://amstat.tandfonline.com/doi/abs/10.1080/00031305.1983.10483115)
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(from = "VarianceState<F>", into = "VarianceState<F>")]
pub struct Variance<F: Float + FromPrimitive + AddAssign + SubAssign> {
    pub mean: Mean<F>,
    pub ddof: u32,
    pub state: F,
}

#[derive(Serialize, Deserialize)]
struct VarianceState<F: Float + FromPrimitive + AddAssign + SubAssign> {
    mean: Mean<F>,
    ddof: u32,
    state: F,
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> From<VarianceState<F>> for Variance<F> {
    fn from(saved: VarianceState<F>) -> Self {
        let mut mean = saved.mean;
        let normalized = mean.n.count.is_sign_negative();
        mean.n.count = mean.n.count.abs();
        let state = if normalized || mean.n.get() == F::zero() {
            saved.state
        } else {
            saved.state / mean.n.get()
        };
        Self {
            mean,
            ddof: saved.ddof,
            state,
        }
    }
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> From<Variance<F>> for VarianceState<F> {
    fn from(value: Variance<F>) -> Self {
        let mut mean = value.mean;
        mean.n.count = -mean.n.count;
        Self {
            mean,
            ddof: value.ddof,
            state: value.state,
        }
    }
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> Variance<F> {
    pub fn new(ddof: u32) -> Self {
        Self {
            mean: Mean::new(),
            ddof,
            state: F::from_f64(0.).unwrap(),
        }
    }

    #[inline(always)]
    pub fn update_weighted(&mut self, x: F, weight: F) {
        if weight == F::zero() {
            return;
        }
        let mean_old = self.mean.get();
        self.mean.update_weighted(x, weight);
        let mean_new = self.mean.get();
        let fraction = weight / self.mean.n.get();
        let contribution = (fraction * (x - mean_old)) * (x - mean_new);
        if contribution.is_nan() && x != mean_old {
            self.state = F::infinity();
        } else {
            self.state = (F::one() - fraction) * self.state + contribution.max(F::zero());
        }
    }

    #[inline(always)]
    pub fn revert_weighted(&mut self, x: F, weight: F) -> Result<(), &'static str> {
        if weight == F::zero() {
            return Ok(());
        }
        let mean_old = self.mean.get();
        self.mean.revert_weighted(x, weight)?;
        let n = self.mean.n.get();
        if n == F::zero() {
            self.state = F::zero();
        } else {
            let fraction = weight / n;
            let contribution = (fraction * (x - mean_old)) * (x - self.mean.get());
            self.state += fraction * self.state - contribution;
            self.state = self.state.max(F::zero());
        }
        Ok(())
    }
}

impl<F> Default for Variance<F>
where
    F: Float + FromPrimitive + AddAssign + SubAssign,
{
    fn default() -> Self {
        Self {
            mean: Mean::new(),
            ddof: 1,
            state: F::from_f64(0.).unwrap(),
        }
    }
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> Univariate<F> for Variance<F> {
    #[inline(always)]
    fn update(&mut self, x: F) {
        self.update_weighted(x, F::one());
    }
    #[inline(always)]
    fn get(&self) -> F {
        let mean_n = self.mean.n.get();
        let ddof_f = F::from_u32(self.ddof).unwrap();
        if mean_n > ddof_f {
            return self.state * (mean_n / (mean_n - ddof_f));
        }
        F::from_f64(0.).unwrap()
    }
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> Revertable<F> for Variance<F> {
    #[inline(always)]
    fn revert(&mut self, x: F) -> Result<(), &'static str> {
        self.revert_weighted(x, F::one())
    }
}

impl<F: Float + FromPrimitive + AddAssign + SubAssign> RollableUnivariate<F> for Variance<F> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_update_matches_repetition() {
        let mut weighted = Variance::default();
        let mut repeated = Variance::default();
        for (value, weight) in [(1.0, 2), (3.0, 1), (-2.0, 4)] {
            weighted.update_weighted(value, weight as f64);
            for _ in 0..weight {
                repeated.update(value);
            }
        }
        assert!((weighted.mean.get() - repeated.mean.get()).abs() < 1e-12);
        assert!((weighted.get() - repeated.get()).abs() < 1e-12);
    }

    #[test]
    fn weighted_revert_matches_repetition() {
        let mut weighted = Variance::default();
        let mut repeated = Variance::default();
        for (value, weight) in [(1.0, 2), (3.0, 1), (-2.0, 4)] {
            weighted.update_weighted(value, weight as f64);
            for _ in 0..weight {
                repeated.update(value);
            }
        }
        weighted.revert_weighted(-2.0, 3.0).unwrap();
        for _ in 0..3 {
            repeated.revert(-2.0).unwrap();
        }
        assert!((weighted.mean.get() - repeated.mean.get()).abs() < 1e-12);
        assert!((weighted.get() - repeated.get()).abs() < 1e-12);
    }

    #[test]
    fn normalized_state_handles_large_weights() {
        let mut variance = Variance::<f64>::default();
        variance.update_weighted(0.0, 1e308);
        variance.update_weighted(4.0, 5e307);
        assert!((variance.get() - 32.0 / 9.0).abs() < 1e-12);
        let serialized = bincode::serialize(&variance).unwrap();
        let mut round_trip: Variance<f64> = bincode::deserialize(&serialized).unwrap();
        round_trip.revert_weighted(4.0, 5e307).unwrap();
        assert!(round_trip.get().abs() < 1e-12);
    }

    #[test]
    fn reads_unnormalized_state() {
        let mut mean = Mean::<f64>::new();
        mean.update_weighted(2.0, 3.0);
        let serialized = bincode::serialize(&(mean, 1_u32, 8.0_f64)).unwrap();
        let mut variance: Variance<f64> = bincode::deserialize(&serialized).unwrap();
        assert_eq!(variance.get(), 4.0);
        variance.revert_weighted(4.0, 1.0).unwrap();
        assert!((variance.get() - 2.0).abs() < 1e-12);
    }
}
