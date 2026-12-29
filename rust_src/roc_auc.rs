use std::cmp::Ordering;

use ordered_float::OrderedFloat;
use serde::{Deserialize, Serialize};

type Link = Option<Box<Node>>;

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
struct Summary {
    weights: [f64; 2],
    auc: f64,
}

#[derive(Clone, Serialize, Deserialize)]
struct Node {
    score: OrderedFloat<f64>,
    weights: [f64; 2],
    weight_correction: [f64; 2],
    observations: [u64; 2],
    summary: Summary,
    left: Link,
    right: Link,
    height: u8,
}

impl Node {
    fn height(link: &Link) -> u8 {
        link.as_ref().map_or(0, |node| node.height)
    }

    fn summary(link: &Link) -> Summary {
        link.as_ref()
            .map_or_else(Summary::default, |node| node.summary)
    }

    fn refresh(&mut self) {
        let left = Self::summary(&self.left);
        let right = Self::summary(&self.right);
        let negative = self.weights[0] + self.weight_correction[0];
        let positive = self.weights[1] + self.weight_correction[1];
        let total_negative = left.weights[0] + negative + right.weights[0];
        let total_positive = left.weights[1] + positive + right.weights[1];

        let auc = if total_positive > 0.0 && total_negative > 0.0 {
            let below = left.weights[0] / total_negative;
            let at = negative / total_negative;
            let above = right.weights[0] / total_negative;
            let left_wins = left.auc * (left.weights[1] / total_positive)
                + (positive + right.weights[1]) / total_positive;
            let tie_wins = 0.5 * (positive / total_positive) + right.weights[1] / total_positive;
            let right_wins = right.auc * (right.weights[1] / total_positive);
            below * left_wins + at * tie_wins + above * right_wins
        } else {
            0.0
        };
        self.summary = Summary {
            weights: [total_negative, total_positive],
            auc,
        };
        self.height = 1 + Self::height(&self.left).max(Self::height(&self.right));
    }

    fn add_weight(&mut self, class: usize, delta: f64) {
        let weight = self.weights[class];
        let updated = weight + delta;
        self.weight_correction[class] += if weight.abs() >= delta.abs() {
            (weight - updated) + delta
        } else {
            (delta - updated) + weight
        };
        self.weights[class] = updated;
    }

    fn balance(&self) -> i16 {
        i16::from(Self::height(&self.left)) - i16::from(Self::height(&self.right))
    }

    fn rotate_left(mut self: Box<Self>) -> Box<Self> {
        let mut root = self.right.take().unwrap();
        self.right = root.left.take();
        self.refresh();
        root.left = Some(self);
        root.refresh();
        root
    }

    fn rotate_right(mut self: Box<Self>) -> Box<Self> {
        let mut root = self.left.take().unwrap();
        self.left = root.right.take();
        self.refresh();
        root.right = Some(self);
        root.refresh();
        root
    }

    fn rebalance(mut self: Box<Self>) -> Box<Self> {
        self.refresh();
        match self.balance() {
            2 => {
                if self.left.as_ref().unwrap().balance() < 0 {
                    self.left = self.left.take().map(Self::rotate_left);
                }
                self.rotate_right()
            }
            -2 => {
                if self.right.as_ref().unwrap().balance() > 0 {
                    self.right = self.right.take().map(Self::rotate_right);
                }
                self.rotate_left()
            }
            _ => self,
        }
    }

    fn insert(link: Link, score: OrderedFloat<f64>, class: usize, weight: f64) -> Box<Self> {
        let mut node = link.unwrap_or_else(|| {
            Box::new(Self {
                score,
                weights: [0.0; 2],
                weight_correction: [0.0; 2],
                observations: [0; 2],
                summary: Summary::default(),
                left: None,
                right: None,
                height: 1,
            })
        });
        match score.cmp(&node.score) {
            Ordering::Less => {
                node.left = Some(Self::insert(node.left.take(), score, class, weight));
            }
            Ordering::Greater => {
                node.right = Some(Self::insert(node.right.take(), score, class, weight));
            }
            Ordering::Equal => {
                node.add_weight(class, weight);
                node.observations[class] += 1;
            }
        }
        node.rebalance()
    }

    fn remove(link: Link, score: OrderedFloat<f64>, class: usize, weight: f64) -> Link {
        let mut node = link?;
        match score.cmp(&node.score) {
            Ordering::Less => node.left = Self::remove(node.left.take(), score, class, weight),
            Ordering::Greater => node.right = Self::remove(node.right.take(), score, class, weight),
            Ordering::Equal => {
                if node.observations[class] == 0 {
                    return Some(node);
                }
                node.observations[class] -= 1;
                if node.observations == [0; 2] {
                    return node.remove_root();
                }
                if node.observations[class] == 0 {
                    node.weights[class] = 0.0;
                    node.weight_correction[class] = 0.0;
                } else {
                    node.add_weight(class, -weight);
                }
            }
        }
        Some(node.rebalance())
    }

    fn remove_root(mut self) -> Link {
        let Some(left) = self.left.take() else {
            return self.right.take();
        };
        let Some(right) = self.right.take() else {
            return Some(left);
        };
        let (mut root, rest) = right.take_min();
        root.left = Some(left);
        root.right = rest;
        Some(root.rebalance())
    }

    fn take_min(mut self: Box<Self>) -> (Box<Self>, Link) {
        let Some(left) = self.left.take() else {
            let right = self.right.take();
            return (self, right);
        };
        let (min, rest) = left.take_min();
        self.left = rest;
        (min, Some(self.rebalance()))
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(crate) struct RocAuc {
    root: Link,
}

impl RocAuc {
    pub(crate) fn update(
        &mut self,
        positive: bool,
        score: f64,
        weight: f64,
    ) -> Result<(), &'static str> {
        let score = Self::validate(score, weight)?;
        if weight > 0.0 {
            self.root = Some(Node::insert(
                self.root.take(),
                score,
                usize::from(positive),
                weight,
            ));
        }
        Ok(())
    }

    pub(crate) fn revert(
        &mut self,
        positive: bool,
        score: f64,
        weight: f64,
    ) -> Result<(), &'static str> {
        let score = Self::validate(score, weight)?;
        if weight > 0.0 {
            self.root = Node::remove(self.root.take(), score, usize::from(positive), weight);
        }
        Ok(())
    }

    pub(crate) fn get(&self) -> f64 {
        Node::summary(&self.root).auc.clamp(0.0, 1.0)
    }

    fn validate(score: f64, weight: f64) -> Result<OrderedFloat<f64>, &'static str> {
        if score.is_nan() {
            return Err("score must not be NaN");
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err("weight must be finite and non-negative");
        }
        Ok(OrderedFloat(score))
    }
}
