from __future__ import annotations

import collections
import copy
import functools
import typing

import numpy as np

from river import optim, utils

from .base import Context, Ranker, Reward

if typing.TYPE_CHECKING:
    from .base import LatentVector, Weights

__all__ = ["FunkMF"]


class FunkMF(Ranker):
    r"""Funk Matrix Factorization for recommender systems.

    The model equation is defined as:

    $$\hat{y}(x) = \langle \mathbf{v}_u, \mathbf{v}_i \rangle = \sum_{f=1}^{k} \mathbf{v}_{u, f} \cdot \mathbf{v}_{i, f}$$

    where $k$ is the number of latent factors.

    This model expects a dict input with a `user` and an `item` entries without any type
    constraint on their values (i.e. can be strings or numbers). Other entries are ignored.

    Parameters
    ----------
    n_factors
        Dimensionality of the factorization or number of latent factors.
    optimizer
        The sequential optimizer used for updating the latent factors.
    loss
        The loss function to optimize for.
    l2
        Amount of L2 regularization used to push weights towards 0.
    initializer
        Latent factors initialization scheme.
    clip_gradient
        Clips the absolute value of each gradient value.
    seed
        Random number generation seed. Set this for reproducibility.

    Attributes
    ----------
    u_latents : collections.defaultdict
        The user latent vectors randomly initialized.
    i_latents : collections.defaultdict
        The item latent vectors randomly initialized.
    u_optimizer : optim.base.Optimizer
        The sequential optimizer used for updating the user latent weights.
    i_optimizer : optim.base.Optimizer
        The sequential optimizer used for updating the item latent weights.

    Examples
    --------
    >>> from river import optim
    >>> from river import reco

    >>> dataset = (
    ...     ({'user': 'Alice', 'item': 'Superman'}, 8),
    ...     ({'user': 'Alice', 'item': 'Terminator'}, 9),
    ...     ({'user': 'Alice', 'item': 'Star Wars'}, 8),
    ...     ({'user': 'Alice', 'item': 'Notting Hill'}, 2),
    ...     ({'user': 'Alice', 'item': 'Harry Potter'}, 5),
    ...     ({'user': 'Bob', 'item': 'Superman'}, 8),
    ...     ({'user': 'Bob', 'item': 'Terminator'}, 9),
    ...     ({'user': 'Bob', 'item': 'Star Wars'}, 8),
    ...     ({'user': 'Bob', 'item': 'Notting Hill'}, 2)
    ... )

    >>> model = reco.FunkMF(
    ...     n_factors=10,
    ...     optimizer=optim.SGD(0.1),
    ...     initializer=optim.initializers.Normal(mu=0., sigma=0.1, seed=11),
    ... )

    >>> for x, y in dataset:
    ...     model.learn_one(**x, y=y)

    >>> model.predict_one(user='Bob', item='Harry Potter')
    1.866272

    References
    ----------
    [^1]: [Netflix update: Try this at home](https://sifter.org/simon/journal/20061211.html)
    [^2]: [Matrix factorization techniques for recommender systems](https://datajobs.com/data-science-repo/Recommender-Systems-[Netflix].pdf)

    """

    def __init__(
        self,
        n_factors: int = 10,
        optimizer: optim.base.Optimizer | None = None,
        loss: optim.losses.Loss | None = None,
        l2: float = 0.0,
        initializer: optim.initializers.Initializer | None = None,
        clip_gradient: float = 1e12,
        seed: int | None = None,
    ):
        super().__init__(seed=seed)

        self.optimizer = optimizer

        self.n_factors = n_factors
        self.u_optimizer = optim.SGD(0.1) if optimizer is None else copy.deepcopy(optimizer)
        self.i_optimizer = optim.SGD(0.1) if optimizer is None else copy.deepcopy(optimizer)
        self.loss = optim.losses.Squared() if loss is None else loss
        self.l2 = l2

        if initializer is None:
            initializer = optim.initializers.Normal(mu=0.0, sigma=0.1, seed=self.seed)
        self.initializer = initializer

        self.clip_gradient = clip_gradient

        random_latents = functools.partial(self.initializer, shape=self.n_factors)
        self.u_latents: Weights[LatentVector] = collections.defaultdict(random_latents)
        self.i_latents: Weights[LatentVector] = collections.defaultdict(random_latents)

    @property
    def _mutable_attributes(self) -> set[str]:
        return {"optimizer", "l2", "loss", "clip_gradient", "initializer"}

    def predict_one(
        self, user: typing.Hashable, item: typing.Hashable, x: Context | None = None
    ) -> Reward:
        prediction: Reward = np.dot(self.u_latents[user], self.i_latents[item]).item()
        return prediction

    def learn_one(
        self, user: typing.Hashable, item: typing.Hashable, y: Reward, x: Context | None = None
    ) -> None:
        # Calculate the gradient of the loss with respect to the prediction
        g_loss = self.loss.gradient(y, self.predict_one(user, item))

        # Clamp the gradient to avoid numerical instability
        g_loss = utils.math.clamp(g_loss, minimum=-self.clip_gradient, maximum=self.clip_gradient)

        # Calculate latent gradients
        item_latents = self.i_latents[item]
        user_latents = self.u_latents[user]
        u_latent_grad = {user: g_loss * item_latents + self.l2 * user_latents}
        i_latent_grad = {item: g_loss * user_latents + self.l2 * item_latents}

        # Update latent weights
        self.u_latents = self.u_optimizer.step(self.u_latents, u_latent_grad)
        self.i_latents = self.i_optimizer.step(self.i_latents, i_latent_grad)
