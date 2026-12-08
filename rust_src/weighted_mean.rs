use serde::{Deserialize, Serialize};

use crate::stats::RollableSample;

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
pub(crate) struct WeightedMean {
    pub(crate) n: f64,
    pub(crate) value: f64,
    weight_error: Option<f64>,
}

impl RollableSample for WeightedMean {
    type Sample = (f64, f64);

    fn update_sample(&mut self, (x, w): Self::Sample) {
        self.update(x, w);
    }

    fn revert_sample(&mut self, (x, w): Self::Sample) -> Result<(), &'static str> {
        self.revert(x, w)
    }
}

impl WeightedMean {
    pub(crate) fn new(n: f64, value: f64) -> Self {
        Self {
            n,
            value,
            weight_error: (n.fract() != 0.0).then_some(0.0),
        }
    }

    fn with_weight(&self, w: f64) -> (f64, Option<f64>) {
        let sum = self.n + w;
        let added = sum - self.n;
        let roundoff = (self.n - (sum - added)) + (w - added);
        let correction = self.weight_error.unwrap_or(0.0) + roundoff;
        let count = sum + correction;
        let error = correction - (count - sum);
        let weight_error = (error != 0.0 || count.fract() != 0.0).then_some(error);
        (count, weight_error)
    }

    fn add_weight(&mut self, w: f64) -> f64 {
        let count = self.n + w;
        if self.weight_error.is_none() && w == 1.0 && count - self.n == 1.0 {
            self.n = count;
        } else {
            (self.n, self.weight_error) = self.with_weight(w);
        }
        w / self.n
    }

    fn remove_weight(&mut self, w: f64) -> Result<f64, &'static str> {
        let (count, error) = self.with_weight(-w);
        if count < 0.0 {
            return Err("Cannot go below 0");
        }
        self.n = count;
        self.weight_error = error;
        if count == 0.0 {
            self.value = 0.0;
            return Ok(0.0);
        }
        Ok(w / count)
    }

    #[inline]
    pub(crate) fn update(&mut self, x: f64, w: f64) {
        if w != 0.0 {
            let fraction = self.add_weight(w);
            self.value += fraction * (x - self.value);
        }
    }

    #[inline]
    pub(crate) fn revert(&mut self, x: f64, w: f64) -> Result<(), &'static str> {
        if w != 0.0 {
            self.revert_step(x, w)?;
        }
        Ok(())
    }

    fn revert_step(&mut self, x: f64, w: f64) -> Result<(f64, f64), &'static str> {
        let dx = x - self.value;
        let fraction = self.remove_weight(w)?;
        let delta = fraction * dx;
        if self.n != 0.0 {
            self.value -= delta;
        }
        Ok((fraction, delta))
    }

    #[inline]
    pub(crate) fn update_var(&mut self, x: f64, w: f64, variance: f64) -> f64 {
        if w == 0.0 {
            return variance;
        }
        let fraction = self.add_weight(w);
        let delta = fraction * (x - self.value);
        self.value += delta;
        variance + (delta * (x - self.value) - fraction * variance)
    }

    pub(crate) fn revert_var(
        &mut self,
        x: f64,
        w: f64,
        variance: f64,
    ) -> Result<f64, &'static str> {
        if w == 0.0 {
            return Ok(variance);
        }
        let (fraction, delta) = self.revert_step(x, w)?;
        if self.n == 0.0 {
            return Ok(0.0);
        }
        let result = variance + (fraction * variance - delta * (x - self.value));
        Ok(if result < 0.0 { 0.0 } else { result })
    }

    #[inline]
    pub(crate) fn update_cov(
        &mut self,
        other: &mut Self,
        x: f64,
        y: f64,
        w: f64,
        covariance: f64,
    ) -> f64 {
        if w == 0.0 {
            return covariance;
        }
        let fraction = self.add_weight(w);
        let delta = fraction * (x - self.value);
        self.value += delta;
        other.n = self.n;
        other.weight_error = self.weight_error;
        other.value += fraction * (y - other.value);
        covariance + (delta * (y - other.value) - fraction * covariance)
    }

    pub(crate) fn revert_cov(
        &mut self,
        other: &mut Self,
        x: f64,
        y: f64,
        w: f64,
        covariance: f64,
    ) -> Result<f64, &'static str> {
        if w == 0.0 {
            return Ok(covariance);
        }
        let (fraction, delta) = self.revert_step(x, w)?;
        if self.n == 0.0 {
            *other = Self::default();
            return Ok(0.0);
        }
        other.n = self.n;
        other.weight_error = self.weight_error;
        other.value -= fraction * (y - other.value);
        Ok(covariance - (delta * (y - other.value) - fraction * covariance))
    }

    pub(crate) fn merge(&mut self, other: Self) {
        let old_n = self.n;
        (self.n, self.weight_error) = self.with_weight(other.n);
        if let Some(error) = other.weight_error.filter(|e| *e != 0.0) {
            (self.n, self.weight_error) = self.with_weight(error);
        }
        if self.n != 0.0 {
            self.value = (old_n / self.n) * self.value + (other.n / self.n) * other.value;
        }
    }

    pub(crate) fn subtract(&mut self, other: Self) {
        (self.n, self.weight_error) = self.with_weight(-other.n);
        if let Some(error) = other.weight_error.filter(|e| *e != 0.0) {
            (self.n, self.weight_error) = self.with_weight(-error);
        }
        if self.n > 0.0 {
            self.value += (other.n / self.n) * (self.value - other.value);
        } else {
            *self = Self::default();
        }
    }
}
