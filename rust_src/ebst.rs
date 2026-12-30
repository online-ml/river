use std::mem::size_of;
use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

use crate::weighted_mean::WeightedMean;

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
pub(crate) struct Distribution {
    pub(crate) mean: WeightedMean,
    pub(crate) population_variance: f64,
}

impl Distribution {
    fn update(&mut self, value: f64, weight: f64) {
        self.population_variance = self
            .mean
            .update_var(value, weight, self.population_variance);
    }

    fn add(&mut self, other: Self) {
        if other.mean.n == 0.0 {
            return;
        }
        let count = self.mean.n;
        let delta = self.mean.value - other.mean.value;
        self.mean.merge(other.mean);
        let left = count / self.mean.n;
        let right = other.mean.n / self.mean.n;
        self.population_variance = left * self.population_variance
            + right * other.population_variance
            + (left * delta) * (right * delta);
    }

    fn subtract(&mut self, other: Self) {
        if other.mean.n == 0.0 {
            return;
        }
        let count = self.mean.n;
        self.mean.subtract(other.mean);
        if self.mean.n == 0.0 {
            self.population_variance = 0.0;
        } else {
            let removed = other.mean.n / count;
            let delta = self.mean.value - other.mean.value;
            let variance = (self.population_variance - removed * other.population_variance)
                / (self.mean.n / count)
                - (removed * delta) * delta;
            self.population_variance = if variance < 0.0 { 0.0 } else { variance };
        }
    }

    fn variance(self) -> f64 {
        let n = self.mean.n;
        if n > 1.0 {
            self.population_variance * (n / (n - 1.0))
        } else {
            0.0
        }
    }
}

pub(crate) struct Split {
    pub(crate) merit: f64,
    pub(crate) threshold: f64,
    pub(crate) integer_threshold: bool,
    pub(crate) left: Distribution,
    pub(crate) right: Distribution,
}

struct VarianceSplit {
    total: Distribution,
    variance: f64,
    auxiliary: Distribution,
    min_samples: f64,
    best: Option<Split>,
}

impl VarianceSplit {
    fn new(total: Distribution, min_samples: f64) -> Self {
        Self {
            total,
            variance: total.variance(),
            auxiliary: Distribution::default(),
            min_samples,
            best: None,
        }
    }

    fn update_auxiliary(&mut self, distribution: Distribution, subtract: bool) {
        if subtract {
            self.auxiliary.subtract(distribution);
        } else {
            self.auxiliary.add(distribution);
        }
    }

    fn evaluate(&self, mut left: Distribution) -> (f64, Distribution, Distribution) {
        left.add(self.auxiliary);
        let mut right = self.total;
        right.subtract(left);
        let n = self.total.mean.n;
        let merit = if left.mean.n >= self.min_samples && right.mean.n >= self.min_samples {
            self.variance - left.mean.n / n * left.variance() - right.mean.n / n * right.variance()
        } else {
            0.0
        };
        (merit, left, right)
    }

    fn consider(&mut self, node: &Node) {
        let (merit, left, right) = self.evaluate(node.distribution);
        if merit
            > self
                .best
                .as_ref()
                .map_or(f64::NEG_INFINITY, |best| best.merit)
        {
            self.best = Some(Split {
                merit,
                threshold: node.threshold,
                integer_threshold: node.integer_threshold,
                left,
                right,
            });
        }
    }

    fn merit(&self, distribution: Distribution) -> f64 {
        self.evaluate(distribution).0
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Node {
    pub(crate) threshold: f64,
    pub(crate) integer_threshold: bool,
    pub(crate) distribution: Distribution,
    pub(crate) left: Option<NonZeroU32>,
    pub(crate) right: Option<NonZeroU32>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(crate) struct Ebst {
    nodes: Vec<Node>,
    free: Vec<NonZeroU32>,
    root: Option<NonZeroU32>,
}

enum Scan {
    Visit(NonZeroU32),
    Score(NonZeroU32),
    EnterRight(NonZeroU32),
    LeaveRight(NonZeroU32),
}

enum Prune {
    Visit(NonZeroU32),
    AfterLeft(NonZeroU32),
    AfterRight(NonZeroU32),
}

fn slot(node: NonZeroU32) -> usize {
    node.get() as usize - 1
}

impl Ebst {
    pub(crate) fn update(
        &mut self,
        threshold: f64,
        integer_threshold: bool,
        target: f64,
        weight: f64,
    ) {
        let mut current = self.root;
        let mut link = None;
        while let Some(index) = current {
            let node = &mut self.nodes[slot(index)];
            if threshold == node.threshold {
                node.distribution.update(target, weight);
                return;
            }
            let left = threshold < node.threshold;
            current = if left {
                node.distribution.update(target, weight);
                node.left
            } else {
                node.right
            };
            link = Some((index, left));
        }

        let mut distribution = Distribution::default();
        distribution.update(target, weight);
        let node = Node {
            threshold,
            integer_threshold,
            distribution,
            left: None,
            right: None,
        };
        let index = if let Some(index) = self.free.pop() {
            self.nodes[slot(index)] = node;
            index
        } else {
            self.nodes.push(node);
            NonZeroU32::new(u32::try_from(self.nodes.len()).expect("too many split points"))
                .unwrap()
        };
        match link {
            Some((parent, true)) => self.nodes[slot(parent)].left = Some(index),
            Some((parent, false)) => self.nodes[slot(parent)].right = Some(index),
            None => self.root = Some(index),
        }
    }

    pub(crate) fn best_split(&self, total: Distribution, min_samples: f64) -> Option<Split> {
        let mut scorer = VarianceSplit::new(total, min_samples);
        let mut stack = Vec::with_capacity(16);
        stack.push(Scan::Visit(self.root?));
        while let Some(action) = stack.pop() {
            match action {
                Scan::Visit(index) => {
                    let node = &self.nodes[slot(index)];
                    if let Some(right) = node.right {
                        stack.push(Scan::LeaveRight(index));
                        stack.push(Scan::Visit(right));
                        stack.push(Scan::EnterRight(index));
                    }
                    stack.push(Scan::Score(index));
                    if let Some(left) = node.left {
                        stack.push(Scan::Visit(left));
                    }
                }
                Scan::Score(index) => {
                    let node = &self.nodes[slot(index)];
                    scorer.consider(node);
                }
                Scan::EnterRight(index) => {
                    scorer.update_auxiliary(self.nodes[slot(index)].distribution, false);
                }
                Scan::LeaveRight(index) => {
                    scorer.update_auxiliary(self.nodes[slot(index)].distribution, true);
                }
            }
        }
        scorer.best
    }

    pub(crate) fn prune(
        &mut self,
        total: Distribution,
        min_samples: f64,
        best_merit: f64,
        cutoff: f64,
    ) {
        let Some(root) = self.root else {
            return;
        };
        let mut scorer = VarianceSplit::new(total, min_samples);
        let mut stack = Vec::with_capacity(16);
        stack.push(Prune::Visit(root));
        let mut bad_subtree = false;
        while let Some(action) = stack.pop() {
            match action {
                Prune::Visit(index) => {
                    stack.push(Prune::AfterLeft(index));
                    if let Some(left) = self.nodes[slot(index)].left {
                        stack.push(Prune::Visit(left));
                    } else {
                        bad_subtree = true;
                    }
                }
                Prune::AfterLeft(index) => {
                    if !bad_subtree {
                        continue;
                    }
                    let node = &mut self.nodes[slot(index)];
                    node.left = None;
                    if let Some(right) = node.right {
                        scorer.update_auxiliary(node.distribution, false);
                        stack.push(Prune::AfterRight(index));
                        stack.push(Prune::Visit(right));
                    } else {
                        bad_subtree = scorer.merit(node.distribution) / best_merit < cutoff;
                        if bad_subtree {
                            self.free.push(index);
                        }
                    }
                }
                Prune::AfterRight(index) => {
                    let node = &mut self.nodes[slot(index)];
                    scorer.update_auxiliary(node.distribution, true);
                    if bad_subtree {
                        node.right = None;
                        bad_subtree = scorer.merit(node.distribution) / best_merit < cutoff;
                        if bad_subtree {
                            self.free.push(index);
                        }
                    }
                }
            }
        }
        if bad_subtree {
            *self = Self::default();
        }
    }

    pub(crate) fn snapshot(&self) -> (Option<usize>, Vec<Option<Node>>) {
        let mut nodes: Vec<_> = self.nodes.iter().copied().map(Some).collect();
        for index in &self.free {
            nodes[slot(*index)] = None;
        }
        (self.root.map(slot), nodes)
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.nodes.capacity() * size_of::<Node>()
            + self.free.capacity() * size_of::<NonZeroU32>()
    }
}
