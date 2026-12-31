"""Typed failures of the solver layer. Each class says who can act: the user, the operator or nobody yet."""

from __future__ import annotations

from .core import InputError


class SolverRejected(InputError):
    """The solver understood the request and refused it. The user must change the input."""


class ResourceLimitExceeded(InputError):
    """The calculation needs more time, memory or output than one call may use."""


class OptionalComponentMissing(InputError):
    """The route needs a component that is not installed on this computer."""


class ServiceUnavailable(RuntimeError):
    """The solver process could not work. The same request may succeed later."""

    http_status = 503
    retryable = True


class CapacityReached(ServiceUnavailable):
    """All calculation slots are in use."""


class CircuitOpen(ServiceUnavailable):
    """A route failed several times in a row and is paused for a short time."""
