"""Engineering solver library (release 2.0): real reduced-order solvers for the model roles the 3,500-UC registry
did not cover (or covered only with proxy kernels). Each module exposes solver functions and a verify() returning
named checks {name: {"value", "limit", "pass"}}. SOLVERS maps solver IDs to (role, description, callable, verify).
"""

from kernels.engineering.engineering_solvers.catalog import SOLVERS, solvers_for_role

__all__ = ["SOLVERS", "solvers_for_role"]
