from __future__ import annotations

import math

from river import metrics
from river.metrics.base import _ClusterCenters, _ClusterPoint
from river.utils.vectordict import euclidean_distance_dict


class Silhouette(metrics.base.ClusteringMetric):
    """
    Silhouette coefficient [^1], roughly speaking, is the ratio between cohesion and the average distances
    from the points to their second-closest centroid. It rewards the clustering algorithm where
    points are very close to their assigned centroids and far from any other centroids,
    that is, clustering results with good cohesion and good separation.

    It rewards clusterings where points are very close to their assigned centroids and far from any other
    centroids, that is clusterings with good cohesion and good separation. [^2]

    The definition of Silhouette coefficient for online clustering evaluation is different from that of
    batch learning. It does not store information and calculate pairwise distances between all points at the
    same time, since the practice is too expensive for an incremental metric.

    Examples
    --------
    >>> from river import cluster
    >>> from river import stream
    >>> from river import metrics

    >>> X = [
    ...     [1, 2],
    ...     [1, 4],
    ...     [1, 0],
    ...     [4, 2],
    ...     [4, 4],
    ...     [4, 0],
    ...     [-2, 2],
    ...     [-2, 4],
    ...     [-2, 0]
    ... ]

    >>> k_means = cluster.KMeans(n_clusters=3, halflife=0.4, sigma=3, seed=0)
    >>> metric = metrics.Silhouette()

    >>> for x, _ in stream.iter_array(X):
    ...     k_means.learn_one(x)
    ...     y_pred = k_means.predict_one(x)
    ...     metric.update(x, y_pred, k_means.centers)

    >>> metric
    Silhouette: 0.32145

    References
    ----------
    [^1]: Rousseeuw, P. (1987). Silhouettes: a graphical aid to the interpretation and validation
          of cluster analysis 20, 53 - 65. DOI: 10.1016/0377-0427(87)90125-7
    [^2]: Bifet, A. et al. (2018). "Machine Learning for Data Streams".
          DOI: 10.7551/mitpress/10654.001.0001.

    """

    def __init__(self) -> None:
        super().__init__()
        self._sum_distance_closest_centroid: float = 0
        self._sum_distance_second_closest_centroid: float = 0

    @staticmethod
    def _find_distance_second_closest_center(centers: _ClusterCenters, x: _ClusterPoint) -> float:
        distances = {i: euclidean_distance_dict(centers[i], x) for i in centers}
        return sorted(distances.values())[-2]

    def update(
        self, x: _ClusterPoint, y_pred: int, centers: _ClusterCenters, w: float = 1.0
    ) -> None:
        if y_pred not in centers or len(centers) < 2:
            return

        distance_closest_centroid = euclidean_distance_dict(centers[y_pred], x)
        self._sum_distance_closest_centroid += distance_closest_centroid

        distance_second_closest_centroid = self._find_distance_second_closest_center(centers, x)
        self._sum_distance_second_closest_centroid += distance_second_closest_centroid

    def revert(
        self, x: _ClusterPoint, y_pred: int, centers: _ClusterCenters, w: float = 1.0
    ) -> None:
        if y_pred not in centers or len(centers) < 2:
            return

        distance_closest_centroid = euclidean_distance_dict(centers[y_pred], x)
        self._sum_distance_closest_centroid -= distance_closest_centroid

        distance_second_closest_centroid = self._find_distance_second_closest_center(centers, x)
        self._sum_distance_second_closest_centroid -= distance_second_closest_centroid

    def get(self) -> float:
        try:
            return self._sum_distance_closest_centroid / self._sum_distance_second_closest_centroid
        except ZeroDivisionError:
            return math.inf

    @property
    def bigger_is_better(self) -> bool:
        return False

    @property
    def works_with_weights(self) -> bool:
        return False
