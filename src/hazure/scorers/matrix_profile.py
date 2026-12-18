"""Distance from each subsequence to the nearest one like it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hazure.scorers._profile import _ProfileScorer

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

__all__ = [
    "MatrixProfileScorer",
]


class MatrixProfileScorer(_ProfileScorer):
    """Score each point by how unlike the rest of the series its shape is.

    For every subsequence of ``window`` consecutive observations, the matrix
    profile records the distance to the closest other subsequence in the series.
    A subsequence with no close match is a discord, and its distance is the score.

    Distances are z-normalised by default, which is what makes the comparison one
    of *shape*: a pattern is judged the same whether it happened at a high level
    or a low one, loudly or quietly. Set ``normalize=False`` to compare raw
    amplitudes instead, which is right when the level itself is part of the
    pattern.

    Parameters
    ----------
    window
        Subsequence length, in observations. This is the one parameter that
        matters: it declares how long the pattern of interest is. Roughly one
        period of the behaviour being described is the usual starting point.
    normalize
        Compare shapes (z-normalised) rather than raw amplitudes.

    Raises
    ------
    TypeError
        ``window`` is not an integer count of observations.
    ValueError
        ``window`` is below 3, or the series is shorter than two windows and so
        contains nothing for a subsequence to be compared against.
    ImportError
        ``stumpy`` is not installed.

    Notes
    -----
    A distance belongs to a subsequence, not to a point, so it is broadcast back
    over the ``window`` observations the subsequence covers, and each point takes
    the largest distance of any subsequence containing it. The maximum rather than
    the mean because a point that participates in one unmatched shape is
    implicated by it, however many ordinary shapes it also belongs to; the cost is
    that the flagged region is a window wide rather than a single point.

    Nothing is learned. The matrix profile is a self-join — the series is compared
    against itself — so it is a property of the series being scored, and
    :meth:`fit` is optional.

    Subsequences containing a missing observation have no comparable neighbour,
    and the points covered only by such subsequences score NaN.

    References
    ----------
    .. [1] C.-C. M. Yeh et al., "Matrix Profile I: All Pairs Similarity Joins for
       Time Series", IEEE ICDM 2016, pp. 1317-1322.

    Examples
    --------
    >>> from hazure.scorers import MatrixProfileScorer
    >>> MatrixProfileScorer(window=24)
    MatrixProfileScorer(window=24)
    """

    def _distances(
        self, column: NDArray[np.float64], profile: NDArray[Any]
    ) -> NDArray[Any]:
        return profile[:, 0]
