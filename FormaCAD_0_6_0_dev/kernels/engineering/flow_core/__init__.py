"""Shared infrastructure for the CFD 1000 code base.

* errors          -- exception hierarchy (every domain failure is a CFDError subclass)
* logging_setup   -- one structured logging configuration for all entry points
* patterns        -- Registry/Factory, Observer (EventBus) and the fail-closed boundary helper
* repository      -- atomic, integrity-checked JSON / CSV persistence (Repository pattern)
* guards          -- precondition and numerical-sanity checks that raise typed errors
"""

from kernels.engineering.flow_core.errors import (
    CFDError,
    ConfigurationError,
    ConvergenceError,
    EvidenceIntegrityError,
    ExternalSourceError,
    InputDataError,
    NotApplicableError,
    ReportError,
    ReviewerNotHumanError,
    ReviewError,
    SolverDivergenceError,
    SolverError,
    VerificationError,
)
from kernels.engineering.flow_core.logging_setup import get_logger

__all__ = [
    "CFDError",
    "ConfigurationError",
    "ConvergenceError",
    "EvidenceIntegrityError",
    "ExternalSourceError",
    "InputDataError",
    "NotApplicableError",
    "ReportError",
    "ReviewError",
    "ReviewerNotHumanError",
    "SolverDivergenceError",
    "SolverError",
    "VerificationError",
    "get_logger",
]
