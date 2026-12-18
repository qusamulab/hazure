"""Driving a fitted component one observation at a time.

Everything else in hazure takes a whole series and answers about all of it. That
is the right shape for looking back over a month of history, and the wrong shape
for the thing the library is aimed at: a metric that is still being produced, one
sample at a time, where the question is asked again every minute and the answer
has to arrive before the next sample does.

:class:`Stream` bridges the two without a second implementation of any algorithm.
It keeps the recent past in a buffer, and for each arriving observation runs the
component over that buffer and returns the verdict on the last row. So the online
answer is the batch answer, by construction — not a reimplementation that agrees
with it on the cases anyone thought to test.

What that costs is a buffer long enough for the component to see what it needs.
Get it wrong and a rolling window is computed over a window that was never full,
which is the kind of mistake that produces plausible numbers rather than an error.
And not every component can be streamed at all: one that reads *forward* — a
centred window, the right-hand window of a double rolling aggregate — needs
observations that have not happened yet.

:meth:`Stream.prime` refuses both. It computes the component's answers from the
full history you hand it, recomputes several of them from the buffer alone, and
says which of the two problems it found when they disagree.

The other half of the story is that the fit does not move. A component is fitted
once, on a period you are willing to call normal, and can be stored with
:meth:`~hazure.Component.to_dict` and reloaded next week — so what "normal" means
is a decision you made deliberately and can point at, rather than a property of
whatever window the monitor happens to be looking at. Where you *do* want the
fence to move as scores arrive, :meth:`hazure.thresholds.PotThreshold.update` is
the piece that does it, and the two compose: stream the scorer, and hand each
score to the threshold.
"""

from __future__ import annotations

from hazure.streaming._stream import Stream

__all__ = ["Stream"]

# Existing JSON snapshots and pickles refer to hazure.streaming.Stream.
Stream.__module__ = __name__

# Moving the class's module leaves doctest unable to discover method examples.
__test__ = {"Stream.prime": Stream.prime}
