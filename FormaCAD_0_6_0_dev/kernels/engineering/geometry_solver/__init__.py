"""3D geometry-solver layer (release 1.4).

Takes a client case (data workbook) and the model chain selected by the engine, and either
  * solves it with the built-in 3D conjugate-heat-transfer solver (heat-transfer problem types), or
  * writes a complete open-source finite-volume CFD case and an SU2 configuration + mesh, and runs them when the solver is installed
    (fail-closed: without the binaries the case is reported as PREPARED, never as solved).
"""

from kernels.engineering.geometry_solver.case_spec import CaseSpec, spec_from_workbook
from kernels.engineering.geometry_solver.runner import GeometryResult, solve_case

__all__ = ["CaseSpec", "GeometryResult", "solve_case", "spec_from_workbook"]
