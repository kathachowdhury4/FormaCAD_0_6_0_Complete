"""Exception hierarchy for the platform. Catch PlatformError to handle any platform failure; catch a subclass for one kind.

PlatformError
  ConfigurationError        bad configuration or registration (duplicate ids, missing modules)
  InputValidationError      inputs outside the declared validity range, wrong type, missing field
  ModelError                a model failed to produce a usable result
    ConvergenceError        iterative solve did not converge
    NumericalError          non-finite or physically impossible result
  UpgradeError              an upgrade evaluation could not be completed
  SelectionError            the selector could not choose a model
  DataError                 stored data missing or malformed
  OperationTimeout          an operation exceeded its time budget
  CircuitOpenError          a dependency is failing repeatedly and calls are being short-circuited
"""

from __future__ import annotations


class PlatformError(Exception):
    """Base class. `context` carries structured details (ids, inputs) for logs and reports."""

    def __init__(self, message: str = "", **context):
        super().__init__(message)
        self.context = context

    def __str__(self):
        base = super().__str__()
        return f"{base} ({', '.join(f'{k}={v!r}' for k, v in self.context.items())})" if self.context else base


class ConfigurationError(PlatformError):
    pass


class InputValidationError(PlatformError, ValueError):
    pass


class ModelError(PlatformError):
    pass


class ConvergenceError(ModelError):
    pass


class NumericalError(ModelError, ArithmeticError):
    pass


class UpgradeError(PlatformError):
    pass


class SelectionError(PlatformError):
    pass


class DataError(PlatformError):
    pass


class OperationTimeout(PlatformError, TimeoutError):
    pass


class CircuitOpenError(PlatformError):
    pass
