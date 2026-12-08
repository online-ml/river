use num::{Float, FromPrimitive};
use std::ops::{AddAssign, SubAssign};
pub trait Univariate<F: Float + FromPrimitive + AddAssign + SubAssign> {
    fn update(&mut self, x: F);
    fn get(&self) -> F;
}

pub trait Bivariate<F: Float + FromPrimitive + AddAssign + SubAssign> {
    fn update(&mut self, x: F, y: F);
    fn get(&self) -> F;
}

pub trait Revertable<F: Float + FromPrimitive + AddAssign + SubAssign> {
    fn revert(&mut self, x: F) -> Result<(), &'static str>;
}

pub trait RollableUnivariate<F: Float + FromPrimitive + AddAssign + SubAssign>:
    Revertable<F> + Univariate<F>
{
}

pub(crate) trait RollableSample {
    type Sample;

    fn update_sample(&mut self, sample: Self::Sample);
    fn revert_sample(&mut self, sample: Self::Sample) -> Result<(), &'static str>;

    fn replace_sample(&mut self, old: Self::Sample, new: Self::Sample) -> Result<(), &'static str> {
        self.revert_sample(old)?;
        self.update_sample(new);
        Ok(())
    }
}
