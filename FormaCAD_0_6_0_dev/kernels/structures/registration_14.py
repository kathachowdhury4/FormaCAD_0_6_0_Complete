"""Release 14 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever
from kernels.structures.integrated_workflow import engineering_workflow, DEFAULT_LIMITS

OPS14 = {
    "engineering_workflow": op(
        engineering_workflow,
        "Integrated model analysis, exact force envelopes and design screening",
        {"model": cantilever(), "limits": DEFAULT_LIMITS},
    )
}
