"""Platform-wide exception hierarchy and error-boundary utilities.

Every failure the platform raises on purpose is a PlatformError. Each subclass also inherits the matching built-in
exception, so existing callers that catch ValueError, KeyError or RuntimeError keep working:

  PlatformError
   +- InputError (ValueError)            bad argument, malformed workbook, unknown option
   |   +- InputTypeError (TypeError)     wrong type of argument
   +- NotFoundError (KeyError)           unknown model ID, archetype, principle, file entry
   |   +- InputDataError                 malformed data (equation text, parameter tables, workbooks)
   +- ConfigurationError (ValueError)    invalid or inconsistent configuration; catalogue invariant broken
   +- ComputationError (RuntimeError)    a numerical computation could not produce a result
   |   +- SolverError                    integrator failed (step or event limit, solver error)
   |   |   +- ConvergenceError           iteration did not converge
   |   +- BudgetExceededError            time or event budget exhausted
   +- ValidationFailure (AssertionError) a verification check did not hold (survives python -O)
   +- ExternalServiceError (OSError)     network, remote database or file-system failure
   |   +- ExternalSourceError            a literature / model source failed or returned unusable data
   +- IntegrityError                     record, signature or manifest does not verify
   +- ReviewError (ValueError)           an admin review action that is not allowed
       +- ReviewerNotHumanError          review actions need a named human reviewer

NUMERICAL_FAILURES is the tuple a numerical step may legitimately raise (catch it, never bare Exception).

Package-level bases (ComplianceError, AgentError, PipelineError, CFDError, ...) inherit PlatformError, so a single
`except PlatformError` at a boundary catches every expected failure and lets programming errors propagate.

Boundaries (CLI, API, batch loops over models or cases) use:
  error_boundary(stage, ...)   context manager / decorator: records the failure, logs it, re-raises or swallows by
                               policy; never hides KeyboardInterrupt / SystemExit
  failure_record(exc, ...)     a JSON-safe dict describing the failure (type, code, message, context, trace)
  ensure(cond, exc_type, msg)  explicit check that survives python -O (use instead of assert in library code)
  translate(mapping)           decorator that converts third-party exceptions into platform errors
"""

from __future__ import annotations

import contextlib
import functools
import logging
import traceback
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

log = logging.getLogger("kernels.biology.errors")

F = TypeVar("F", bound=Callable[..., Any])


class PlatformError(Exception):
    """Base class of every deliberate platform failure. `code` is a stable machine-readable identifier."""

    code = "PLATFORM_ERROR"
    http_status = 500

    def __init__(self, message: str = "", *, context: dict | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context = dict(context or {})
        if code:
            self.code = code

    def __str__(self) -> str:  # KeyError would otherwise quote the message
        return self.message if self.args else super().__str__()

    def to_dict(self) -> dict:
        return {
            "error": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "context": _jsonable(self.context),
        }


class InputError(PlatformError, ValueError):
    code, http_status = "INPUT_ERROR", 400


class InputTypeError(InputError, TypeError):
    code = "INPUT_TYPE_ERROR"


class NotFoundError(PlatformError, KeyError):
    code, http_status = "NOT_FOUND", 404


class InputDataError(InputError):
    code = "INPUT_DATA_ERROR"


class ConfigurationError(PlatformError, ValueError):
    code, http_status = "CONFIGURATION_ERROR", 400


class ComputationError(PlatformError, RuntimeError):
    code, http_status = "COMPUTATION_ERROR", 422


class SolverError(ComputationError):
    code = "SOLVER_ERROR"


class ConvergenceError(SolverError):
    code = "CONVERGENCE_ERROR"


class BudgetExceededError(ComputationError):
    code = "BUDGET_EXCEEDED"


class ValidationFailure(PlatformError, AssertionError):
    code, http_status = "VALIDATION_FAILED", 422


class ExternalServiceError(PlatformError, OSError):
    code, http_status = "EXTERNAL_SERVICE_ERROR", 502


class ExternalSourceError(ExternalServiceError):
    code = "EXTERNAL_SOURCE_ERROR"


class IntegrityError(PlatformError):
    code, http_status = "INTEGRITY_ERROR", 409


class ReviewError(PlatformError, ValueError):
    code, http_status = "REVIEW_ERROR", 403


class ReviewerNotHumanError(ReviewError):
    code = "REVIEWER_NOT_HUMAN"


# What a numerical step may legitimately raise. Programming errors (NameError, AttributeError, ...) are excluded so
# they surface. ValueError/RuntimeError cover scipy and numpy failures and every InputError / ComputationError.
NUMERICAL_FAILURES: tuple[type[BaseException], ...] = (ArithmeticError, ValueError, RuntimeError, ComputationError)
try:  # numpy is a hard dependency of the platform, but keep this module importable on its own
    import numpy as _np

    NUMERICAL_FAILURES = NUMERICAL_FAILURES + (_np.linalg.LinAlgError,)
except ImportError:  # pragma: no cover
    pass


# ------------------------------------------------------------------------------------------------------- helpers
def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return repr(o)


def ensure(
    condition: Any, exc_type: type[PlatformError] = ValidationFailure, message: str = "check failed", **context: Any
) -> None:
    """Raise exc_type(message) unless condition holds. Unlike assert, this is not removed by python -O."""
    if not condition:
        raise exc_type(message, context=context or None)


def failure_record(exc: BaseException, stage: str = "", trace: bool = True, **context: Any) -> dict:
    """JSON-safe description of a failure, for result tables, audit trails and API responses."""
    rec = {"stage": stage, "error": type(exc).__name__, "code": getattr(exc, "code", "UNEXPECTED_ERROR"), "message": str(exc)[:500],
           "expected": isinstance(exc, PlatformError), "context": _jsonable({**getattr(exc, "context", {}), **context})}  # fmt: skip
    if trace:
        rec["trace"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=4))[-2000:]
    return rec


class _Boundary:
    """State of one error_boundary use; `.failure` holds the failure record when the block failed and was swallowed."""

    def __init__(self) -> None:
        self.failure: dict | None = None

    @property
    def ok(self) -> bool:
        return self.failure is None


@contextlib.contextmanager
def error_boundary(
    stage: str,
    *,
    swallow: tuple[type[BaseException], ...] = (Exception,),
    logger: logging.Logger | None = None,
    on_failure: Callable[[dict], None] | None = None,
    **context: Any,
) -> Iterator[_Boundary]:
    """A documented point where failures stop propagating (one model in a batch, one case, one request).

        with error_boundary("validate", model_id=mid) as b:
            res = validate(m)
        if not b.ok: rows.append(b.failure)

    Exceptions listed in `swallow` (default: any Exception) are recorded, logged and not re-raised; anything else
    propagates. KeyboardInterrupt and SystemExit always propagate. Unexpected (non-PlatformError) failures are logged
    at ERROR with the trace, expected ones at WARNING.
    """
    b = _Boundary()
    lg = logger or log
    try:
        yield b
    except (KeyboardInterrupt, SystemExit):
        raise
    except swallow as exc:  # noqa: BLE001 -- this is the platform's single documented failure boundary
        b.failure = failure_record(exc, stage, **context)
        if isinstance(exc, PlatformError):
            lg.warning("%s failed: %s %s", stage, type(exc).__name__, exc)
        else:
            lg.error("%s failed unexpectedly: %s", stage, b.failure["trace"])
        if on_failure is not None:
            on_failure(b.failure)


def boundary(
    stage: str,
    *,
    default: Any = None,
    swallow: tuple[type[BaseException], ...] = (Exception,),
    result_key: str | None = None,
) -> Callable[[F], F]:
    """Decorator form of error_boundary: on a swallowed failure the function returns `default`, or — with result_key —
    a dict {result_key: failure_record}."""

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*a: Any, **kw: Any) -> Any:
            with error_boundary(stage or fn.__name__, swallow=swallow) as b:
                return fn(*a, **kw)
            return {result_key: b.failure} if result_key else default

        return wrapper  # type: ignore[return-value]

    return deco


def translate(
    mapping: dict[type[BaseException] | tuple[type[BaseException], ...], type[PlatformError]], message: str = ""
) -> Callable[[F], F]:
    """Convert third-party exceptions to platform errors at a module boundary, keeping the cause chained.

    @translate({np.linalg.LinAlgError: ComputationError, OSError: ExternalServiceError})
    def solve(...): ...
    """
    items = list(mapping.items())

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*a: Any, **kw: Any) -> Any:
            try:
                return fn(*a, **kw)
            except PlatformError:
                raise
            except tuple(t for k, _ in items for t in (k if isinstance(k, tuple) else (k,))) as exc:
                for k, target in items:
                    if isinstance(exc, k):
                        raise target(
                            f"{message or fn.__name__}: {type(exc).__name__}: {exc}",
                            context={"function": fn.__qualname__},
                        ) from exc
                raise

        return wrapper  # type: ignore[return-value]

    return deco


def exit_code(exc: BaseException) -> int:
    """CLI exit status: 2 for invalid input or unknown items, 3 for computation/validation failures,
    4 for external or integrity problems, 1 for anything unexpected."""
    if isinstance(exc, (InputError, NotFoundError)):
        return 2
    if isinstance(exc, (ComputationError, ValidationFailure, ConfigurationError)):
        return 3
    if isinstance(exc, (ExternalServiceError, IntegrityError)):
        return 4
    return 1
