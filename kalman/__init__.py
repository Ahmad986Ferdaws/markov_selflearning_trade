"""Kalman-filter pairs-trading research framework.

SIMULATION / RESEARCH ONLY — a paper-trading study harness in the same honest
spirit as the rest of this repo: causal by construction, costs charged on real
two-leg notional, walk-forward validated, and committed to reporting "no edge"
when that is what the data says. No broker integration, no live orders, ever.
"""

from importlib import metadata as _metadata

# `app` and `kalman` ship in one distribution, so there is one version: the
# installed project's. Run from a checkout that was never installed, the
# version is unknown -- never a made-up release number.
try:
    __version__ = _metadata.version("markov-selflearning-trade")
except _metadata.PackageNotFoundError:
    __version__ = "0+unknown"
