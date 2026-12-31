"""Explicit advanced workflow command registry used by both independent SKUs."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import inspect, math, logging, time
from threading import BoundedSemaphore

LOG = logging.getLogger("workbench.operations")
_SLOTS = BoundedSemaphore(4)
from .core import require, clean, InputError
from . import (
    design,
    direct,
    manufacturing,
    nc,
    fea,
    fabrication,
    intelligence,
    planning,
    metrology,
    meshing,
    dynamics,
    projection,
    gouge,
    sketch,
    optimization,
    cad_engineering,
    cam_engineering,
    handoff,
)
from .cad import evaluate
from . import sector_physics as sp, production_screen as ps
from . import geometry_maturity as gm, motion_maturity as mm
from . import industrial_geometry as ig, solid_solver as ss
from . import physics_depth as px
from . import geometry_depth as gx
from . import numerical_portfolio as npf
from . import scientific_uncertainty as su
from . import assembly_depth as ad, manufacturing_depth as md
from . import motion_depth as motion, nonlinear_depth as nl
from . import advanced_brep as br, contact_material as cm, adaptive_stock as stock
from . import fracture_contact as fc, adaptive_fem as af, continuation as ct, trochoidal as tr, substructure as sub
from . import mixed_fem as mf, tet_refinement as tref, channel_schedule as cs, sparse_compute as sc
from . import kinematic_joints as kj, mesh_contact as mc, axis_optimization as ao
from . import topology_lineage as tl, scattered_surface as surf, turning_depth as turn
from . import finite_strain_mixed as fm, friction_equilibrium as feq, profile_post as pp
from . import finite_plasticity as fp, mesh_transfer as mt, scan_parameterization as scan
from . import nonlinear_plate as plate, phase_field as pf, chatter_screen as chatter


@dataclass(frozen=True)
class Operation:
    id: str
    title: str
    products: tuple[str, ...]
    group: str
    function: Callable
    example: Callable


def _box():
    return {"features": [{"op": "base", "shape": {"type": "box", "width": 20, "depth": 10, "height": 5}}]}


def _bored():
    d = _box()
    d["features"].append({"op": "cut", "shape": {"type": "cylinder", "radius": 2, "height": 5, "at": [5, 5, 0]}})
    return d


def _fea():
    return {
        "nodes": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "elements": [[0, 1, 2, 3]],
        "E": 200e9,
        "nu": 0.3,
        "fixed": [{"node": i, "component": j} for i in (0, 2, 3) for j in range(3)],
        "loads": [{"node": 1, "force_N": [1000, 0, 0]}],
    }


def _thermal():
    r = _fea()
    return {
        "nodes": r["nodes"],
        "elements": r["elements"],
        "conductivity": 10,
        "fixed": [{"node": i, "value": 300 + 10 * p[0]} for i, p in enumerate(r["nodes"])],
    }


def _nc():
    return "G21 G90 G17 G94\nT1 M6 S3000 M3\nG0 X10 Y0 Z5\nG1 Z0 F100\nG3 X0 Y10 I-10 J0 F200\nG0 Z5\nM5 M30"


def _ml():
    data = [
        dict(
            toolpath_length_mm=i * 100,
            feed_mm_min=100,
            spindle_rpm=2000,
            stock_volume_mm3=1000,
            operation_count=1,
            cycle_time_s=i * 60,
        )
        for i in range(1, 41)
    ]
    return {
        "layer": "manufacturing",
        "observations": data,
        "queries": [data[10]],
        "provenance": "synthetic demonstration only",
        "consent": False,
        "algorithm": "ridge",
        "validation": "random",
    }


def _job():
    from .industry import example

    return example(11)["cam"]


def _multijob():
    j = _job()
    dia = j["tool_diameter"]
    j["operations"][0]["tool"] = 1
    t = {
        "id": 1,
        "kind": "drill",
        "diameter_mm": dia,
        "length_mm": j["tool_length"],
        "flute_mm": j["tool_length"],
        "holder_radius_mm": j["holder_radius"],
        "feed_mm_min": j["feed"],
        "rpm": j["rpm"],
    }
    return {"job": j, "tools": [t]}


def _exact():
    from .industry import example
    from .cam import path_plan

    e = example(11)
    return {"job": e["cam"], "document": e["cad"], "plan": path_plan(e["cam"])}


def _ply(angle):
    return {"E1_pa": 130e9, "E2_pa": 10e9, "G12_pa": 5e9, "nu12": 0.3, "thickness_m": 0.000125, "angle_deg": angle}


def _native_example():
    import base64, hashlib
    from .cad import exchange_export

    raw = exchange_export(_box(), "BREP")
    return {"encoded": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest(), "format": "BREP"}


def _hex8():
    nodes = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    return {
        "nodes": nodes,
        "elements": [{"nodes": list(range(8)), "material": "steel"}],
        "materials": {"steel": {"E_pa": 200e9, "nu": 0.3}},
        "fixed": [{"node": i, "component": j, "value": p[j] * 0.0001} for i, p in enumerate(nodes) for j in range(3)],
    }


def _plane_patch(x):
    return {
        "control_points": [[[x, 0, 0], [x, 10, 0]], [[x + 10, 0, 0], [x + 10, 10, 0]]],
        "weights": [[1, 1], [1, 1]],
        "u_knots": [0, 0, 1, 1],
        "v_knots": [0, 0, 1, 1],
        "u_degree": 1,
        "v_degree": 1,
    }


def _trace_example():
    moves = [
        {"kind": "rapid", "end": [0, 0, 5, 0, 0, 0], "tool": 1, "rpm": 2000},
        {"kind": "feed", "end": [10, 0, 5, 0, 0, 0], "tool": 1, "rpm": 2000, "feed": 300},
    ]
    return {"program": nc.post(moves), "expected": moves}


def _trim_patch():
    p = _plane_patch(0)
    p.update(
        outer_uv=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        holes_uv=[[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]],
    )
    return p


def _vertical_patch():
    p = _plane_patch(0)
    p["control_points"] = [[[5, 0, -5], [5, 10, -5]], [[5, 0, 5], [5, 10, 5]]]
    return p


def _cube_patches():
    patches = []
    for axis in range(3):
        remaining = [k for k in range(3) if k != axis]
        for side in (0, 10):
            p = _plane_patch(0)
            p["control_points"] = [
                [[side if k == axis else [i * 10, j * 10][remaining.index(k)] for k in range(3)] for j in range(2)]
                for i in range(2)
            ]
            patches.append(p)
    return patches


def _partition_example():
    a = _box()
    b = _box()
    b["features"][0]["shape"]["at"] = [10, 0, 0]
    return {"left": a, "right": b}


def _snap_truss():
    return {
        "nodes": [[-1, 0, 0], [1, 0, 0], [0, 0.2, 0]],
        "elements": [{"a": i, "b": 2, "E_pa": 1000, "area_m2": 1} for i in (0, 1)],
        "fixed": [{"node": i, "component": j} for i in (0, 1) for j in range(3)]
        + [{"node": 2, "component": j} for j in (0, 2)],
        "reference_loads": [{"node": 2, "force_N": [0, -1, 0]}],
        "displacement_scale_m": 0.2,
        "step_size": 0.05,
        "steps": 200,
    }


def _substructure_example():
    return {
        "blocks": [{"stiffness": [[10]], "loads": [0]}, {"stiffness": [[20]], "loads": [30]}],
        "constraints": [],
        "links": [
            {
                "terms": [{"block": 0, "dof": 0, "coefficient": 1}, {"block": 1, "dof": 0, "coefficient": -1}],
                "linear_stiffness": 1,
                "cubic_stiffness": 10,
            }
        ],
    }


def _mixed_frame():
    return {
        "nodes": [[0, 0, 0], [1, 0, 0]],
        "elements": [
            {
                "kind": "frame",
                "nodes": [0, 1],
                "material": {
                    "E_pa": 200e9,
                    "G_pa": 80e9,
                    "area_m2": 0.01,
                    "Iy_m4": 1e-6,
                    "Iz_m4": 1e-6,
                    "J_m4": 2e-6,
                    "local_y": [0, 1, 0],
                },
            }
        ],
        "fixed": [{"node": 0, "component": i} for i in range(6)],
        "loads": [{"node": 1, "component": 1, "value": 1000}],
    }


def _joint_example():
    return {
        "joints": [
            {
                "id": "slide",
                "parent": "ground",
                "child": "carriage",
                "kind": "prismatic",
                "axis": [1, 0, 0],
                "limits": [0, 20],
            },
            {
                "id": "follow",
                "parent": "ground",
                "child": "follower",
                "kind": "prismatic",
                "axis": [1, 0, 0],
                "limits": [0, 20],
                "passive": True,
            },
        ],
        "closure_constraints": [{"a": "carriage", "b": "follower", "kind": "frame"}],
        "driver_history": [{"slide": 5}, {"slide": 10}],
    }


def _axis_graph():
    return {
        "waypoints": [
            {
                "tcp": [x, 0, 0],
                "reference_axis": [0, 0, 1],
                "axis_tolerance_deg": 50,
                "candidates_deg": [[0, 0], [45, 0]],
            }
            for x in (0, 10)
        ],
        "tool_length_mm": 10,
        "axis_limits": [[-100, -100, -100, -90, -360], [100, 100, 100, 90, 360]],
        "axis_velocity": [100] * 5,
        "axis_acceleration": [100] * 5,
        "axis_jerk": [1000] * 5,
        "components": [{"start_mm": 4, "end_mm": 8, "radius_mm": 0.3}],
        "obstacles": [[[4, -1, 4], [6, 1, 8]]],
    }


def _lineage_example():
    a = {"features": [{"op": "base", "shape": {"type": "box", "width": 10, "depth": 10, "height": 5}}]}
    b = {
        "features": a["features"]
        + [{"op": "cut", "shape": {"type": "box", "width": 2, "depth": 10, "height": 2, "at": [4, 0, 3]}}]
    }
    return {"before": a, "after": b}


def _surface_fit_example():
    return {
        "samples": [
            {"uv": [i / 5, j / 5], "point_mm": [10 * i / 5, 10 * j / 5, 2 * i * j / 25]}
            for i in range(6)
            for j in range(6)
        ],
        "u_controls": 3,
        "v_controls": 3,
        "degree": 2,
        "validation_samples": [{"uv": [0.35, 0.65], "point_mm": [3.5, 6.5, 0.455]}],
    }


def _finite_bar():
    return {
        "nodes": [[0, 0, 0], [1, 0, 0]],
        "elements": [{"kind": "bar", "nodes": [0, 1], "E_pa": 1000, "area_m2": 1}],
        "fixed": [{"node": 0, "component": i} for i in range(3)] + [{"node": 1, "component": i} for i in (1, 2)],
        "loads": [{"node": 1, "force_N": [50, 0, 0]}],
    }


def _friction_equilibrium():
    return {
        "stiffness": [[100, 0], [0, 100]],
        "contacts": [
            {
                "operator": [[0, 1], [1, 0], [0, 0]],
                "gap_m": 0,
                "normal_stiffness_n_m": 1000,
                "tangential_stiffness_n_m": 500,
                "friction": 0.3,
            }
        ],
        "load_history": [[0, -11], [1, -11], [10, -11], [0, -11], [0, 1]],
    }


def _transfer_example():
    return {
        "source_nodes": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "source_elements": [[0, 1, 2, 3]],
        "nodal_fields": {"temperature": [[300], [310], [320], [330]]},
        "target_nodes": [[0.1, 0.2, 0.3], [0.25, 0.25, 0.25]],
    }


def _untangle_example():
    return {
        "reference_nodes": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "elements": [[0, 1, 2, 3]],
        "current_nodes": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -0.2]],
        "movable_nodes": [3],
    }


def _phase_example():
    return {
        "nodes": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "elements": [[0, 1, 2], [0, 2, 3]],
        "shear_modulus_pa": 1000,
        "fracture_energy_j_m2": 10,
        "length_scale_m": 0.2,
        "fixed_displacement": [{"node": i, "value_m": v} for i, v in ((0, 0), (3, 0), (1, 0.1), (2, 0.1))],
        "steps": 4,
    }


from . import volumetric_fracture as vf, conservative_transfer as ctr, manufacturing_physics as mph
from . import plastic_fem as plf, curved_shell as csh, affine_calibration as ac


def _plastic_example():
    q = _fea()
    q["E_pa"] = q.pop("E")
    q.update(yield_pa=250e6, hardening_pa=1e9, steps=3)
    return q


def _fracture_3d_example():
    q = _plastic_example()
    q.pop("loads")
    q.pop("yield_pa")
    q.pop("hardening_pa")
    q["fixed"] = [
        {"node": i, "component": j, "value": 0.01 if (i, j) == (1, 0) else 0} for i in range(4) for j in range(3)
    ]
    q.update(fracture_energy_j_m2=1000, length_scale_m=0.1)
    return q


def _shell_example():
    x = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.2]]
    return {
        "reference_nodes": x,
        "current_nodes": [*x[:3], [1, 1, 0.4]],
        "triangles": [[0, 1, 2], [1, 3, 2]],
        "bending_stiffness_nm": 10,
    }


def _remap_example():
    q = _fea()
    return {
        "source_nodes": q["nodes"],
        "source_elements": q["elements"],
        "source_values": [7],
        "target_nodes": q["nodes"],
        "target_elements": q["elements"],
    }


def _heat_example():
    slab = {"cells": 20, "length_m": 0.01, "conductivity": 40, "volumetric_capacity": 3e6, "convection": 50}
    return {
        "force_n": 100,
        "speed_m_s": 2,
        "contact_area_m2": 0.0001,
        "tool_fraction": 0.3,
        "tool": slab,
        "workpiece": slab,
        "dt_s": 0.01,
        "steps": 20,
    }


def _calibration_example():
    x = [[i, j, k] for i in (0, 10) for j in (0, 10) for k in (0, 10)]
    a = [[2, 3, 4], [6, 7, 8]]
    return {
        "commanded_mm": x,
        "measured_mm": [[p[0] + 0.1, p[1], p[2]] for p in x],
        "validation_commanded_mm": a,
        "validation_measured_mm": [[p[0] + 0.1, p[1], p[2]] for p in a],
        "correction_targets_mm": a,
    }


from . import mesh_uv, scan_icp, viscoelastic, shell_equilibrium, milling_force, radiative_thermal


def _uv_disk_example():
    return {
        "nodes": [[0, 0, 0], [1, 0, 0], [1, 1, 0.1], [0, 1, 0], [0.5, 0.5, 0.15]],
        "triangles": [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
    }


def _icp_example():
    from itertools import product

    q = []
    n = []
    for j in range(3):
        for a, b in product((1, 2, 3), repeat=2):
            p = [a, b, 0]
            p.insert(j, p.pop())
            q.append(p)
            normal = [0, 0, 0]
            normal[j] = 1
            n.append(normal)
    return {
        "source_points": [[v + 0.02 * (i + 1) for i, v in enumerate(p)] for p in q],
        "target_points": q,
        "target_normals": n,
        "max_distance_mm": 0.5,
    }


def _shell_solve_example():
    return {
        "nodes": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.2]],
        "triangles": [[0, 1, 2], [1, 3, 2]],
        "E_pa": 1e6,
        "nu": 0.3,
        "thickness_m": 0.05,
        "fixed": [
            {"node": i, "component": j, "value": 0.01 if (i, j) == (3, 2) else 0} for i in range(4) for j in range(3)
        ],
    }


def _life_example():
    def row(t):
        return {"speed_m_min": 200 * t ** (-0.25), "life_min": t}

    return {
        "training": [row(t) for t in (5, 10, 20, 40)],
        "validation": [row(t) for t in (8, 30)],
        "query_speed_m_min": [100],
    }


def _radiative_example():
    q = _thermal()
    return {
        "nodes": q["nodes"],
        "elements": q["elements"],
        "conductivity": 10,
        "faces": [{"nodes": [0, 1, 2], "ambient_K": 300, "emissivity": 0.8, "h_W_m2K": 10}],
        "loads": [{"node": 3, "watts": 10}],
    }


OPS = [
    Operation(
        "cad.harmonic_disk_uv",
        "Positive-weight harmonic triangle-mesh disk parameterization",
        ("cad",),
        "Geometry",
        mesh_uv.harmonic_disk_uv,
        _uv_disk_example,
    ),
    Operation(
        "cad.point_plane_icp",
        "Robust local rigid point-to-plane scan registration",
        ("cad",),
        "Geometry",
        scan_icp.point_plane_icp,
        _icp_example,
    ),
    Operation(
        "science.maxwell_history",
        "Generalized Maxwell exact-ramp viscoelastic material history",
        ("cad", "cam"),
        "Simulation",
        viscoelastic.maxwell_history,
        lambda: {
            "bulk_pa": 1e9,
            "equilibrium_shear_pa": 1e6,
            "branches": [{"shear_pa": 2e6, "relaxation_s": 1}],
            "times_s": [0.1, 1, 3],
            "strain_history": [[0, 0, 0, 0.01, 0, 0]] * 3,
        },
    ),
    Operation(
        "science.faceted_shell_equilibrium",
        "Nonlinear faceted membrane and dihedral-hinge shell equilibrium",
        ("cad", "cam"),
        "Simulation",
        shell_equilibrium.faceted_shell_equilibrium,
        _shell_solve_example,
    ),
    Operation(
        "cam.helical_milling_forces",
        "Mechanistic helical tooth cutting force and spindle power",
        ("cam",),
        "Manufacturing",
        milling_force.helical_milling_forces,
        lambda: {
            "diameter_mm": 10,
            "teeth": 4,
            "helix_deg": 30,
            "axial_depth_mm": 5,
            "feed_per_tooth_mm": 0.05,
            "rpm": 3000,
            "engagement_deg": [30, 150],
            "coefficients": {"Kt": 1000, "Kr": 300, "Ka": 100},
        },
    ),
    Operation(
        "cam.taylor_tool_life",
        "Taylor tool-life calibration with held-out validation",
        ("cam",),
        "Manufacturing",
        milling_force.taylor_tool_life,
        _life_example,
    ),
    Operation(
        "science.radiative_thermal",
        "Steady nonlinear radiative and convective tetrahedral conduction",
        ("cad", "cam"),
        "Simulation",
        radiative_thermal.radiative_thermal,
        _radiative_example,
    ),
    Operation(
        "science.phase_field_3d",
        "Three-dimensional irreversible AT2 tetrahedral fracture",
        ("cad", "cam"),
        "Simulation",
        vf.phase_field_3d,
        _fracture_3d_example,
    ),
    Operation(
        "science.plastic_tetrahedra",
        "Incremental finite-deformation Hencky J2 tetrahedral equilibrium",
        ("cad", "cam"),
        "Simulation",
        plf.plastic_tetrahedra,
        _plastic_example,
    ),
    Operation(
        "science.shell_hinges",
        "Objective curved-shell discrete dihedral bending",
        ("cad", "cam"),
        "Simulation",
        csh.shell_hinge_energy,
        _shell_example,
    ),
    Operation(
        "science.conservative_tet_remap",
        "Conservative tetrahedral cell-average intersection remap",
        ("cad", "cam"),
        "Simulation",
        ctr.conservative_tet_remap,
        _remap_example,
    ),
    Operation(
        "cam.multimode_chatter",
        "Multimode directional regenerative chatter boundary",
        ("cam",),
        "Manufacturing",
        mph.multimode_chatter,
        lambda: {
            "modes": [
                {"frequency_hz": 500, "damping_ratio": 0.02, "stiffness_n_mm": 10000, "direction": [1, 0]},
                {"frequency_hz": 700, "damping_ratio": 0.03, "stiffness_n_mm": 15000, "direction": [0, 1]},
            ],
            "directional_cutting_matrix": [[1000, 200], [100, 800]],
            "teeth": 4,
            "frequency_range_hz": [450, 1000],
        },
    ),
    Operation(
        "cam.cutting_heat_slabs",
        "Transient two-slab cutting heat partition and balance",
        ("cam",),
        "Manufacturing",
        mph.cutting_heat_slabs,
        _heat_example,
    ),
    Operation(
        "cam.affine_calibration",
        "Robust offline affine CNC calibration with held-out checks",
        ("cam",),
        "Verification",
        ac.affine_machine_calibration,
        _calibration_example,
    ),
    Operation(
        "science.hencky_j2",
        "Multiplicative finite-deformation Hencky J2 material update",
        ("cad", "cam"),
        "Simulation",
        fp.hencky_j2_history,
        lambda: {
            "E_pa": 200e9,
            "nu": 0.3,
            "yield_pa": 250e6,
            "hardening_pa": 1e9,
            "deformation_history": [
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                [[1.1, 0, 0], [0, 1, 0], [0, 0, 1]],
                [[1.05, 0, 0], [0, 1, 0], [0, 0, 1]],
            ],
        },
    ),
    Operation(
        "science.tet_field_transfer",
        "Barycentric tetrahedral continuous nodal field transfer",
        ("cad", "cam"),
        "Simulation",
        mt.transfer_tet_fields,
        _transfer_example,
    ),
    Operation(
        "science.tet_untangle",
        "Local signed-Jacobian mesh untangling with fixed boundary",
        ("cad", "cam"),
        "Simulation",
        mt.untangle_tetrahedra,
        _untangle_example,
    ),
    Operation(
        "cad.scan_chart",
        "Automatic PCA single-chart scan parameterization and spline fitting",
        ("cad",),
        "Geometry",
        scan.reconstruct_scan_chart,
        lambda: {
            "points": [[i, j, 0.02 * i * j] for i in range(6) for j in range(6)],
            "u_controls": 3,
            "v_controls": 3,
            "degree": 2,
        },
    ),
    Operation(
        "science.nonlinear_plate",
        "Clamped von Karman/Mindlin nonlinear bending plate",
        ("cad", "cam"),
        "Simulation",
        plate.nonlinear_clamped_plate,
        lambda: {
            "length_m": 1,
            "width_m": 1,
            "thickness_m": 0.05,
            "E_pa": 1e7,
            "nu": 0.3,
            "pressure_pa": 1000,
            "nx": 3,
            "ny": 3,
            "steps": 5,
        },
    ),
    Operation(
        "science.antiplane_phase_field",
        "2D irreversible anti-plane AT2 phase-field fracture",
        ("cad", "cam"),
        "Simulation",
        pf.antiplane_phase_field,
        _phase_example,
    ),
    Operation(
        "cam.regenerative_lobes",
        "Single-mode regenerative machining chatter boundary",
        ("cam",),
        "Manufacturing",
        chatter.regenerative_lobes,
        lambda: {
            "natural_frequency_hz": 500,
            "damping_ratio": 0.02,
            "modal_stiffness_n_mm": 10000,
            "cutting_coefficient_n_mm2": 1000,
            "teeth": 4,
            "frequency_samples": 100,
            "lobe_count": 6,
        },
    ),
    Operation(
        "cad.coincident_lineage",
        "Coincident planar face and edge split/merge overlap lineage",
        ("cad", "cam"),
        "Geometry",
        tl.coincident_lineage,
        _lineage_example,
    ),
    Operation(
        "cad.reconstruct_uv_surface",
        "Robust scattered known-UV tensor B-spline reconstruction",
        ("cad",),
        "Geometry",
        surf.reconstruct_uv_surface,
        _surface_fit_example,
    ),
    Operation(
        "cam.radial_groove",
        "Axisymmetric rectangular insert multi-pass grooving",
        ("cam",),
        "Manufacturing",
        turn.radial_groove,
        lambda: {
            "stock_diameter_mm": 40,
            "stock_z_mm": [0, 50],
            "groove_z_mm": [10, 20],
            "root_diameter_mm": 30,
            "insert_width_mm": 3,
            "max_radial_pass_mm": 1,
        },
    ),
    Operation(
        "cam.thread_helix",
        "Ideal multi-start helical threading geometry and feed",
        ("cam",),
        "Manufacturing",
        turn.thread_helix,
        lambda: {"major_diameter_mm": 20, "root_diameter_mm": 18, "pitch_mm": 2, "axial_span_mm": [0, 10], "starts": 2},
    ),
    Operation(
        "science.mixed_finite_strain",
        "Total-Lagrangian mixed bar/membrane/tetrahedral StVK solver",
        ("cad", "cam"),
        "Simulation",
        fm.mixed_finite_strain,
        _finite_bar,
    ),
    Operation(
        "science.friction_contact_equilibrium",
        "Incremental reduced elastic Coulomb contact equilibrium",
        ("cad", "cam"),
        "Simulation",
        feq.friction_contact_equilibrium,
        _friction_equilibrium,
    ),
    Operation(
        "cam.verified_linear_post",
        "Neutral modal-profile NC post with independent trace reconciliation",
        ("cam",),
        "Verification",
        pp.verified_linear_post,
        lambda: {
            "moves": [
                {"kind": "rapid", "end": [1, 2, 3, 0, 0, 0]},
                {"kind": "feed", "end": [2, 3, 4, 0, 0, 0], "feed": 123},
            ],
            "profile": {"units": "inch", "distance_mode": "incremental", "axes": "XYZ", "line_numbers": True},
        },
    ),
    Operation(
        "science.mixed_structure",
        "Spatial frame, tetrahedral continuum and membrane coupled FEM",
        ("cad", "cam"),
        "Simulation",
        mf.mixed_structure,
        _mixed_frame,
    ),
    Operation(
        "science.tet_refinement",
        "Conforming tetrahedral edge-star refinement with nodal transfer",
        ("cad", "cam"),
        "Simulation",
        tref.refine_tetrahedra,
        lambda: {
            "nodes": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]],
            "elements": [[0, 1, 2, 3], [0, 2, 1, 4]],
            "marked_elements": [0],
            "nodal_fields": {"temperature": [[300], [310], [320], [330], [270]]},
        },
    ),
    Operation(
        "science.sparse_spd",
        "Sparse Jacobi-PCG with explicit CPU or optional CUDA backend",
        ("cad", "cam"),
        "Numerical methods",
        sc.sparse_spd,
        lambda: {
            "matrix_size": 3,
            "entries": [[0, 0, 4], [1, 1, 4], [2, 2, 4], [0, 1, -1], [1, 0, -1], [1, 2, -1], [2, 1, -1]],
            "rhs": [3, 2, 3],
        },
    ),
    Operation(
        "science.node_triangle_contact",
        "Interior node-to-triangle frictionless penalty contact",
        ("cad", "cam"),
        "Simulation",
        mc.node_triangle_contact,
        lambda: {
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "triangles": [[0, 1, 2]],
            "slave_points": [[0.2, 0.2, -0.01], [0.3, 0.3, 0.01]],
            "normal_penalty_n_m": 1000,
            "search_distance_m": 0.1,
        },
    ),
    Operation(
        "cad.joint_motion",
        "Driven rigid joint tree with passive closed-loop solving",
        ("cad",),
        "Geometry",
        kj.joint_motion,
        _joint_example,
    ),
    Operation(
        "cam.channel_sync",
        "Multi-channel shared-resource and barrier schedule",
        ("cam",),
        "Manufacturing",
        cs.synchronized_channels,
        lambda: {
            "channels": [
                {
                    "id": "turn",
                    "operations": [
                        {"id": "rough", "duration_s": 3, "resources": ["spindle"]},
                        {"id": "sync1", "duration_s": 2, "start_group": "transfer"},
                    ],
                },
                {
                    "id": "mill",
                    "operations": [
                        {"id": "probe", "duration_s": 1},
                        {"id": "sync2", "duration_s": 1, "start_group": "transfer"},
                    ],
                },
            ]
        },
    ),
    Operation(
        "cam.collision_aware_ac",
        "Collision-aware five-axis candidate graph optimization",
        ("cam",),
        "Manufacturing",
        ao.collision_aware_ac,
        _axis_graph,
    ),
    Operation(
        "science.frictional_interface",
        "Incremental normal-penalty Coulomb stick-slip interface",
        ("cad", "cam"),
        "Simulation",
        fc.frictional_interface,
        lambda: {
            "normal_stiffness_n_m": 1000,
            "tangential_stiffness_n_m": 500,
            "friction": 0.3,
            "relative_motion_m": [
                [0.001, 0, 0],
                [-0.01, 0, 0],
                [-0.01, 0.002, 0],
                [-0.01, 0.02, 0],
                [-0.01, 0.01, 0],
                [0.001, 0.01, 0],
            ],
        },
    ),
    Operation(
        "science.cohesive_interface",
        "Irreversible effective-separation cohesive damage",
        ("cad", "cam"),
        "Simulation",
        fc.cohesive_interface,
        lambda: {
            "stiffness_pa_m": 1e12,
            "peak_traction_pa": 1e6,
            "fracture_energy_j_m2": 10,
            "separation_history_m": [[0, 0, 0], [1e-6, 0, 0], [5e-6, 0, 0], [1e-6, 0, 0], [2e-5, 0, 0]],
        },
    ),
    Operation(
        "science.paris_crack_life",
        "Constant-amplitude Paris fatigue crack-life and fracture-limit screen",
        ("cad", "cam"),
        "Simulation",
        fc.paris_crack_life,
        lambda: {
            "initial_crack_m": 0.001,
            "maximum_crack_m": 0.02,
            "stress_range_pa": 50e6,
            "maximum_stress_pa": 80e6,
            "geometry_factor": 1.12,
            "C": 1e-29,
            "m": 3,
            "fracture_toughness_pa_sqrt_m": 30e6,
        },
    ),
    Operation(
        "science.adaptive_diffusion",
        "Residual-driven conforming adaptive diffusion FEM",
        ("cad", "cam"),
        "Simulation",
        af.adaptive_diffusion,
        lambda: {
            "regions": [
                {"length_m": 0.5, "conductivity": 1, "source": 1},
                {"length_m": 0.5, "conductivity": 10, "source": 0},
            ],
            "boundary_values": [0, 0],
            "estimator_tolerance": 0.05,
        },
    ),
    Operation(
        "science.truss_arclength",
        "3D geometric truss pseudo-arclength limit-point continuation",
        ("cad", "cam"),
        "Simulation",
        ct.truss_arclength,
        _snap_truss,
    ),
    Operation(
        "science.coupled_substructures",
        "Constrained reduced substructure nonlinear spring coupling",
        ("cad", "cam"),
        "Simulation",
        sub.coupled_substructures,
        _substructure_example,
    ),
    Operation(
        "cam.slot_trochoid",
        "Bounded straight-slot trochoidal milling proposal",
        ("cam",),
        "Manufacturing",
        tr.straight_slot_trochoid,
        lambda: {
            "slot_length_mm": 30,
            "slot_width_mm": 10,
            "tool_radius_mm": 1,
            "loop_radius_mm": 3,
            "maximum_pitch_mm": 2,
        },
    ),
    Operation(
        "cad.trimmed_patch",
        "Native rational B-rep patch with UV trims and holes",
        ("cad", "cam"),
        "Geometry",
        br.trimmed_patch,
        lambda: {"surface": _trim_patch()},
    ),
    Operation(
        "cad.patch_intersection",
        "Bounded trimmed surface intersection",
        ("cad", "cam"),
        "Geometry",
        br.patch_intersection,
        lambda: {"left": _trim_patch(), "right": _vertical_patch()},
    ),
    Operation(
        "cad.sew_patches",
        "Rational patch sewing and closed-solid recovery",
        ("cad", "cam"),
        "Geometry",
        br.sew_patches,
        lambda: {"patches": _cube_patches()},
    ),
    Operation(
        "cad.boolean_partition",
        "Conservation-checked B-rep Boolean partition",
        ("cad", "cam"),
        "Geometry",
        br.boolean_partition,
        _partition_example,
    ),
    Operation(
        "cam.adaptive_stock",
        "Conservative swept-sphere octree stock removal",
        ("cam",),
        "Manufacturing",
        stock.swept_ball_stock,
        lambda: {
            "bounds": [[-2, -2, -2], [2, 2, 2]],
            "centers": [[-1, 0, 0], [1, 0, 0]],
            "radius_mm": 0.5,
            "volume_uncertainty_mm3": 1.0,
            "cell_budget": 15000,
        },
    ),
    Operation(
        "science.elastic_contact",
        "Complementarity-checked elastic unilateral contact",
        ("cad", "cam"),
        "Simulation",
        cm.elastic_plane_contact,
        lambda: {
            "stiffness": [[100, 0], [0, 100]],
            "loads": [0, -20],
            "contacts": [{"normal_dof": [0, 1], "gap_m": 0.1}],
        },
    ),
    Operation(
        "science.j2_material",
        "3D small-strain J2 plasticity radial return",
        ("cad", "cam"),
        "Simulation",
        cm.j2_material_history,
        lambda: {
            "E_pa": 200e9,
            "nu": 0.3,
            "yield_pa": 250e6,
            "hardening_pa": 1e9,
            "strain_history": [[0, 0, 0, 0, 0, 0], [0.003, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
        },
    ),
    Operation(
        "cam.tool_assembly_clearance",
        "Continuous compound tool and holder capsule screen",
        ("cam",),
        "Verification",
        motion.tool_assembly_clearance,
        lambda: {
            "poses": [{"tcp": [0, 0, 0], "axis": [0, 0, 1]}, {"tcp": [10, 0, 0], "axis": [0, 0, 1]}],
            "components": [{"id": "holder", "start_mm": 5, "end_mm": 10, "radius_mm": 2}],
            "obstacles": [[[20, -2, 6], [22, 2, 8]]],
        },
    ),
    Operation(
        "cam.ac_machine_clearance",
        "Continuous ideal A/C machine-axis tool envelope screen",
        ("cam",),
        "Verification",
        motion.ac_machine_clearance,
        lambda: {
            "poses": [[0, 0, 10, 0, 0], [5, 0, 10, 20, 10]],
            "tool_length_mm": 10,
            "components": [{"start_mm": 2, "end_mm": 8, "radius_mm": 1}],
            "obstacles": [[[20, -2, 0], [22, 2, 12]]],
        },
    ),
    Operation(
        "cam.robot_path",
        "Continuous-screened joint-space robot RRT",
        ("cad", "cam"),
        "Manufacturing",
        motion.robot_path,
        lambda: {
            "dh": [
                {"a_mm": 10, "d_mm": 0, "alpha_deg": 0, "limits_deg": [-90, 90], "radius_mm": 0.5},
                {"a_mm": 10, "d_mm": 0, "alpha_deg": 0, "limits_deg": [-90, 90], "radius_mm": 0.5},
            ],
            "start_deg": [0, 0],
            "goal_deg": [30, 20],
            "obstacles": [[[30, 30, -2], [40, 40, 2]]],
        },
    ),
    Operation(
        "cam.blended_polyline",
        "Tangent circular corner blending and curvature speed caps",
        ("cam",),
        "Manufacturing",
        motion.blended_polyline,
        lambda: {
            "positions": [[0, 0, 0], [10, 0, 0], [10, 10, 0]],
            "corner_tolerance_mm": 0.1,
            "acceleration_mm_s2": 100,
            "requested_feed_mm_min": 500,
        },
    ),
    Operation(
        "cam.nc_trace_match",
        "Independent ordered NC modal trace reconciliation",
        ("cam",),
        "Verification",
        motion.nc_trace_match,
        lambda: _trace_example(),
    ),
    Operation(
        "science.nonlinear_truss_transient",
        "Geometrically nonlinear 3D truss transient Newton-Newmark",
        ("cad", "cam"),
        "Simulation",
        nl.nonlinear_truss_transient,
        lambda: {
            "nodes": [[0, 0, 0], [1, 0, 0]],
            "elements": [{"a": 0, "b": 1, "E_pa": 1000, "area_m2": 1}],
            "masses_kg": [1, 1],
            "fixed": [{"node": i, "component": j} for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2))],
            "loads": [],
            "dt": 0.001,
            "steps": 20,
            "initial_displacement": [[0, 0, 0], [0.01, 0, 0]],
        },
    ),
    Operation(
        "science.radiating_slab",
        "Nonlinear radiating transient slab with energy balance",
        ("cad", "cam"),
        "Advanced physics",
        nl.radiating_slab,
        lambda: {
            "length_m": 0.1,
            "cells": 10,
            "conductivity_w_mk": 1,
            "volumetric_capacity": 1e6,
            "initial_K": [400] * 10,
            "ambient_K": [300, 300],
            "film_w_m2k": [10, 10],
            "emissivity": [0.8, 0.8],
            "dt": 1,
            "steps": 20,
        },
    ),
    Operation(
        "science.gyroscopic_modes",
        "Damped gyroscopic quadratic eigenmode analysis",
        ("cad", "cam"),
        "Simulation",
        nl.gyroscopic_modes,
        lambda: {
            "mass": [[1, 0], [0, 1]],
            "stiffness": [[100, 0], [0, 100]],
            "damping": [[0, 0], [0, 0]],
            "gyroscopic": [[0, -1], [1, 0]],
            "spin_rad_s": 5,
        },
    ),
    Operation(
        "cad.linked_assembly",
        "Associative inter-part parameter DAG regeneration",
        ("cad", "cam"),
        "Geometry",
        ad.linked_assembly,
        lambda: {
            "parts": [
                {
                    "id": "master",
                    "document": {
                        "parameters": {"L": 10},
                        "features": [
                            {"op": "base", "shape": {"type": "box", "width": {"$expr": "L"}, "depth": 5, "height": 2}}
                        ],
                    },
                },
                {
                    "id": "slave",
                    "document": {
                        "parameters": {"L": 1},
                        "features": [
                            {"op": "base", "shape": {"type": "box", "width": {"$expr": "L"}, "depth": 5, "height": 2}}
                        ],
                    },
                },
            ],
            "links": [
                {
                    "source_part": "master",
                    "source_parameter": "L",
                    "target_part": "slave",
                    "target_parameter": "L",
                    "scale": 2,
                }
            ],
        },
    ),
    Operation(
        "cad.reference_pattern",
        "Associative source feature pattern with exclusions",
        ("cad", "cam"),
        "Geometry",
        evaluate,
        lambda: {
            "data": {
                "features": [
                    {"op": "base", "shape": {"type": "box", "width": 40, "depth": 20, "height": 5}},
                    {
                        "id": "hole",
                        "op": "cut",
                        "shape": {"type": "cylinder", "radius": 1, "height": 5, "at": [5, 10, 0]},
                    },
                    {
                        "op": "feature_pattern",
                        "source_feature": "hole",
                        "layout": "linear",
                        "count": 4,
                        "pitch": [8, 0, 0],
                        "exclude_indices": [2],
                    },
                ]
            }
        },
    ),
    Operation(
        "cad.polygon_loft",
        "Editable rational-kernel polygon section loft",
        ("cad", "cam"),
        "Geometry",
        evaluate,
        lambda: {
            "data": {
                "features": [
                    {
                        "op": "base",
                        "shape": {
                            "type": "polygon_loft",
                            "sections": [
                                {"z": 0, "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
                                {"z": 10, "points": [[0, 0], [8, 0], [8, 8], [0, 8]]},
                            ],
                            "ruled": True,
                        },
                    }
                ]
            }
        },
    ),
    Operation(
        "cad.auto_pipe_route",
        "Obstacle-aware orthogonal pipe routing and elbow sweep",
        ("cad", "cam"),
        "Geometry",
        ad.orthogonal_pipe_route,
        lambda: {
            "start": [0, 0, 0],
            "end": [40, 0, 0],
            "bounds": [[-20, -30, -20], [60, 30, 20]],
            "obstacles": [[[15, -3, -3], [25, 3, 3]]],
            "grid_mm": 10,
            "outer_diameter_mm": 2,
            "wall_mm": 0.2,
            "bend_radius_mm": 3,
        },
    ),
    Operation(
        "cad.surface_seam",
        "NURBS surface seam sampled G0/G1/G2",
        ("cad", "cam"),
        "Geometry",
        md.surface_seam,
        lambda: {"left": _plane_patch(0), "right": _plane_patch(10)},
    ),
    Operation(
        "cam.island_pocket",
        "Island-aware cutter-radius-clipped pocket raster",
        ("cam",),
        "Manufacturing",
        md.island_pocket_raster,
        lambda: {
            "outer": [[0, 0], [20, 0], [20, 20], [0, 20]],
            "holes": [[[8, 8], [12, 8], [12, 12], [8, 12]]],
            "tool_radius_mm": 1,
            "stepover_mm": 1,
        },
    ),
    Operation(
        "cam.engagement_feed",
        "Engagement-aware feed, force-power and axis timing screen",
        ("cam",),
        "Manufacturing",
        md.engagement_feed_schedule,
        lambda: {
            "positions": [[0, 0, 0], [20, 0, 0], [40, 0, 0]],
            "engagements": [{"radial_depth_mm": 1, "axial_depth_mm": 2}, {"radial_depth_mm": 5, "axial_depth_mm": 4}],
            "tool": {
                "diameter_mm": 10,
                "flutes": 4,
                "cutting_speed_m_min": 100,
                "chip_load_mm": 0.05,
                "specific_force_n_mm2": 1800,
            },
            "machine": {"rpm_max": 10000, "feed_max_mm_min": 3000, "cutting_power_kw": 2, "torque_nm": 5},
            "axis_velocity_mm_s": [30, 30, 30],
            "axis_acceleration_mm_s2": [100, 100, 100],
        },
    ),
    Operation(
        "cam.fixture_equilibrium",
        "Friction-cone fixture static equilibrium and capacity",
        ("cad", "cam"),
        "Verification",
        md.fixture_equilibrium,
        lambda: {
            "contacts": [
                {"id": "support", "point_mm": [0, 0, 0], "normal": [0, 0, 1], "friction": 0.5, "max_normal_n": 100}
            ],
            "force_n": [10, 0, -50],
            "moment_n_mm": [0, 0, 0],
        },
    ),
    Operation(
        "ai.sobol_sensitivity",
        "Opt-in global variance-based sensitivity",
        ("cad", "cam"),
        "Intelligence",
        su.sobol_sensitivity,
        lambda: {"formula": "x+2*y", "variables": ["x", "y"], "bounds": [[0, 1], [0, 1]], "consent": False},
    ),
    Operation(
        "ai.constrained_surrogate",
        "Opt-in exact boundary-constrained regression",
        ("cad", "cam"),
        "Intelligence",
        su.constrained_surrogate,
        lambda: {
            "inputs": [i / 10 for i in range(11)],
            "outputs": [i / 10 * (1 - i / 10) for i in range(11)],
            "queries": [0, 0.5, 1],
            "consent": False,
        },
    ),
    Operation(
        "ai.multifidelity_gp",
        "Opt-in two-level Gaussian-process correction with holdout",
        ("cad", "cam"),
        "Intelligence",
        su.multifidelity_gp,
        lambda: {
            "coarse_x": [i / 20 for i in range(21)],
            "coarse_y": [i / 20 for i in range(21)],
            "fine_x": [i / 10 for i in range(1, 10)],
            "fine_y": [2 * i / 10 + 0.2 * (i / 10) ** 2 for i in range(1, 10)],
            "queries": [0.25, 0.75],
            "validation_x": [0.05, 0.35, 0.65, 0.95],
            "validation_y": [2 * x + 0.2 * x * x for x in [0.05, 0.35, 0.65, 0.95]],
            "consent": False,
        },
    ),
    Operation(
        "science.linear_portfolio",
        "Direct, Krylov and least-squares linear solver portfolio",
        ("cad", "cam"),
        "Numerical methods",
        npf.linear_system,
        lambda: {"matrix": [[4, 1], [1, 3]], "rhs": [6, 7], "method": "cg"},
    ),
    Operation(
        "science.scalar_root",
        "Bracketed and open scalar root algorithms",
        ("cad", "cam"),
        "Numerical methods",
        npf.scalar_root,
        lambda: {"formula": "x*x-2", "method": "brentq", "interval": [1, 2]},
    ),
    Operation(
        "ai.local_optimization",
        "Opt-in local mathematical design optimization",
        ("cad", "cam"),
        "Numerical methods",
        npf.local_optimization,
        lambda: {
            "formula": "(x-2)**2+(y+1)**2",
            "variables": ["x", "y"],
            "initial": [0, 0],
            "method": "BFGS",
            "consent": False,
        },
    ),
    Operation(
        "cad.face_correspondence",
        "Revision face correspondence with ambiguity rejection",
        ("cad", "cam"),
        "Geometry",
        gx.face_correspondence,
        lambda: {"before": _box(), "after": _bored()},
    ),
    Operation(
        "cam.surface_ball_raster",
        "Rational spline ball-center machining proposal",
        ("cam",),
        "Manufacturing",
        gx.surface_ball_raster,
        lambda: {
            "surface": {
                "control_points": [[[0, 0, 0], [0, 10, 0]], [[10, 0, 0], [10, 10, 0]]],
                "weights": [[1, 1], [1, 1]],
                "u_knots": [0, 0, 1, 1],
                "v_knots": [0, 0, 1, 1],
                "u_degree": 1,
                "v_degree": 1,
            },
            "u_count": 5,
            "v_count": 5,
            "radius_mm": 1,
        },
    ),
    Operation(
        "cam.polygon_nesting",
        "Irregular polygon nesting with exact face screening",
        ("cam",),
        "Fabrication",
        gx.polygon_nesting,
        lambda: {
            "sheet_mm": [40, 40],
            "parts": [{"id": "L", "polygon": [[0, 0], [12, 0], [12, 4], [4, 4], [4, 12], [0, 12]], "quantity": 3}],
            "gap_mm": 1,
            "edge_mm": 1,
        },
    ),
    Operation(
        "science.periodic_transport",
        "Conservative implicit periodic convection–diffusion",
        ("cad", "cam"),
        "Advanced physics",
        px.periodic_transport,
        lambda: {
            "length": 1,
            "cells": 20,
            "steps": 10,
            "dt": 0.01,
            "velocity": 0.1,
            "diffusivity": 0.001,
            "initial": [1] + [0] * 19,
        },
    ),
    Operation(
        "science.heat_slab",
        "Transient Crank–Nicolson slab conduction",
        ("cad", "cam"),
        "Advanced physics",
        px.heat_slab,
        lambda: {
            "length": 1,
            "cells": 20,
            "steps": 10,
            "dt": 0.01,
            "diffusivity": 0.01,
            "initial": [300] * 19,
            "boundary": [350, 300],
        },
    ),
    Operation(
        "science.reaction_diffusion",
        "Implicit stiff reaction diffusion",
        ("cad", "cam"),
        "Advanced physics",
        px.reaction_diffusion,
        lambda: {"length": 1, "cells": 20, "final_time": 1, "diffusivity": 0.01, "rate": 2, "initial": [0.2] * 20},
    ),
    Operation(
        "science.elliptic_rectangle",
        "Sparse rectangular Poisson field",
        ("cad", "cam"),
        "Advanced physics",
        px.elliptic_rectangle,
        lambda: {"width": 1, "height": 1, "nx": 20, "ny": 20, "diffusivity": 1, "source": 1},
    ),
    Operation(
        "science.darcy_series",
        "Conservative layered porous flow",
        ("cad", "cam"),
        "Advanced physics",
        px.darcy_series,
        lambda: {
            "length": 1,
            "area": 0.1,
            "viscosity": 0.001,
            "permeabilities": [1e-10, 2e-10],
            "inlet_pressure": 2000,
            "outlet_pressure": 1000,
        },
    ),
    Operation(
        "science.spherical_diffusion",
        "Conservative spherical particle diffusion",
        ("cad", "cam"),
        "Advanced physics",
        px.spherical_diffusion,
        lambda: {
            "radius": 0.01,
            "cells": 20,
            "steps": 10,
            "dt": 0.01,
            "diffusivity": 1e-6,
            "initial": [1] * 20,
            "surface_flux": 0.01,
        },
    ),
    Operation(
        "science.cantilever_beam",
        "Sparse Hermite beam bending FEM",
        ("cad", "cam"),
        "Advanced physics",
        px.cantilever_beam,
        lambda: {"length": 1, "E": 200e9, "I": 1e-8, "elements": 10, "tip_force": 100},
    ),
    Operation(
        "science.acoustic_duct",
        "Closed duct acoustic eigenmode solver",
        ("cad", "cam"),
        "Advanced physics",
        px.acoustic_duct,
        lambda: {"length": 1, "sound_speed": 343, "density": 1.2, "cells": 100, "mode_count": 3},
    ),
    Operation(
        "cad.native_document",
        "Editable imported native-solid base",
        ("cad", "cam"),
        "Geometry",
        ig.native_document,
        _native_example,
    ),
    Operation(
        "cad.exchange_roundtrip",
        "Native solid roundtrip Boolean audit",
        ("cad", "cam"),
        "Geometry",
        ig.roundtrip,
        lambda: {"document": _bored(), "format": "BREP"},
    ),
    Operation(
        "cad.nurbs_surface",
        "Exact rational B-spline surface derivatives and curvature",
        ("cad", "cam"),
        "Geometry",
        ig.nurbs_surface,
        lambda: {
            "control_points": [[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]],
            "weights": [[1, 1], [1, 1]],
            "u_knots": [0, 0, 1, 1],
            "v_knots": [0, 0, 1, 1],
            "u_degree": 1,
            "v_degree": 1,
            "parameters": [[0.5, 0.5], [0.2, 0.8]],
        },
    ),
    Operation(
        "science.hex8",
        "Multi-material full-integration Hex8 elasticity and temperature loading",
        ("cad", "cam"),
        "Simulation",
        ss.hexahedral,
        _hex8,
    ),
    Operation(
        "cad.assembly_clearance",
        "Broad-phase B-rep assembly clearance",
        ("cad", "cam"),
        "Geometry",
        gm.assembly_clearance,
        lambda: {
            "parts": [
                {"id": "base", "document": _box()},
                {"id": "other", "document": _box(), "translation": [20.5, 0, 0]},
            ],
            "minimum_clearance_mm": 0.8,
        },
    ),
    Operation(
        "cad.bezier_join",
        "Geometric Bézier seam G0/G1/G2 diagnostic",
        ("cad",),
        "Geometry",
        gm.bezier_join,
        lambda: {
            "left": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
            "right": [[3, 0, 0], [4, 0, 0], [5, 0, 0], [6, 0, 0]],
        },
    ),
    Operation(
        "cad.four_bar",
        "Analytical planar four-bar mechanism",
        ("cad", "cam"),
        "Geometry",
        gm.four_bar,
        lambda: {
            "ground_mm": 100,
            "crank_mm": 30,
            "coupler_mm": 95,
            "rocker_mm": 80,
            "input_angles_deg": [0, 45, 90, 180],
        },
    ),
    Operation(
        "cad.plane_segments",
        "RANSAC scan segmentation",
        ("cad",),
        "Reverse engineering",
        gm.plane_segments,
        lambda: {
            "points": [[x, y, 0] for x in range(6) for y in range(5)]
            + [[10, y, z] for y in range(6) for z in range(1, 6)],
            "min_points": 20,
        },
    ),
    Operation(
        "cam.quintic_timing",
        "Synchronized jerk-bounded quintic axes",
        ("cam",),
        "Verification",
        mm.quintic_timing,
        lambda: {
            "positions": [[0, 0, 0], [10, 5, 0]],
            "axis_velocity": [10, 10, 10],
            "axis_acceleration": [20, 20, 20],
            "axis_jerk": [100, 100, 100],
        },
    ),
    Operation(
        "cam.continuous_ac",
        "Global A/C branch and TCP chord verification",
        ("cam",),
        "Manufacturing",
        mm.continuous_ac,
        lambda: {
            "points": [
                {"tcp": [0, 0, 0], "axis": [0, -0.5, 0.8660254]},
                {"tcp": [10, 0, 0], "axis": [0, -0.51, 0.8601744]},
            ],
            "tool_length_mm": 40,
            "limits": {"A": [-100, 100], "C": [-360, 360], "xyz": [[-200, -200, -200], [200, 200, 200]]},
            "axis_velocity": [50, 50, 50, 30, 30],
            "axis_acceleration": [100, 100, 100, 60, 60],
            "axis_jerk": [500, 500, 500, 300, 300],
        },
    ),
    Operation(
        "cam.robot_ik",
        "Bounded serial-chain robot inverse kinematics",
        ("cad", "cam"),
        "Manufacturing",
        mm.robot_ik,
        lambda: {
            "dh": [
                {"a_mm": 100, "d_mm": 0, "alpha_deg": 0, "limits_deg": [-180, 180]},
                {"a_mm": 100, "d_mm": 0, "alpha_deg": 0, "limits_deg": [-180, 180]},
            ],
            "targets": [{"position_mm": [100, 100, 0], "rotation_vector_deg": [0, 0, 90]}],
            "initial_deg": [10, 80],
        },
    ),
    Operation(
        "science.creep",
        "Secondary Norton–Arrhenius creep",
        ("cad", "cam"),
        "Sector physics",
        sp.creep_norton,
        lambda: {
            "stress_pa": 1e6,
            "temperature_k": 500,
            "duration_s": 100,
            "A_per_s_pa_n": 1e-15,
            "exponent": 1,
            "activation_j_mol": 10000,
        },
    ),
    Operation(
        "science.cstr",
        "Ideal first-order stirred reactor balance",
        ("cad", "cam"),
        "Sector physics",
        sp.cstr_species,
        lambda: {"volume_m3": 1, "flow_m3_s": 0.1, "inlet_mol_m3": 10, "first_order_rate_per_s": 0.2},
    ),
    Operation(
        "science.optical",
        "Paraxial optical transfer matrix",
        ("cad", "cam"),
        "Sector physics",
        sp.optical_paraxial,
        lambda: {
            "elements": [{"kind": "lens", "focal_length_mm": 100}, {"kind": "drift", "length_mm": 100}],
            "input_height_mm": 1,
            "input_angle_rad": 0,
        },
    ),
    Operation(
        "science.springback",
        "Ideal elastic-plastic bending recovery",
        ("cad", "cam"),
        "Sector physics",
        sp.springback_beam,
        lambda: {"E_pa": 200e9, "yield_pa": 250e6, "width_m": 0.02, "thickness_m": 0.002, "curvature_per_m": 5},
    ),
    Operation(
        "science.moisture",
        "Orthotropic free moisture expansion",
        ("cad", "cam"),
        "Sector physics",
        sp.moisture_strain,
        lambda: {
            "dimensions_m": [1, 0.1, 0.02],
            "coefficients_per_fraction": [0.01, 0.2, 0.3],
            "moisture_change": 0.05,
        },
    ),
    Operation(
        "science.laminate",
        "Classical laminate stiffness and ply stress",
        ("cad", "cam"),
        "Sector physics",
        sp.laminate,
        lambda: {"plies": [_ply(a) for a in (0, 90, 90, 0)], "loads": [1000, 0, 0, 0, 0, 0]},
    ),
    Operation(
        "science.plate_buckling",
        "Simply supported thin plate buckling",
        ("cad", "cam"),
        "Sector physics",
        sp.plate_buckling,
        lambda: {
            "E_pa": 200e9,
            "nu": 0.3,
            "thickness_m": 0.002,
            "length_m": 0.4,
            "width_m": 0.2,
            "compressive_stress_pa": 10e6,
        },
    ),
    Operation(
        "science.fatigue",
        "S-N interpolation and Miner damage",
        ("cad", "cam"),
        "Sector physics",
        sp.fatigue,
        lambda: {
            "blocks": [{"amplitude_pa": 100e6, "cycles": 10000}],
            "sn_curve": [[50e6, 1e7], [100e6, 1e6], [200e6, 1e5]],
        },
    ),
    Operation(
        "science.hertz",
        "Elastic sphere contact",
        ("cad", "cam"),
        "Sector physics",
        sp.contact_spheres,
        lambda: {
            "radius1_m": 0.05,
            "radius2_m": 0.05,
            "E1_pa": 200e9,
            "E2_pa": 200e9,
            "nu1": 0.3,
            "nu2": 0.3,
            "load_n": 100,
        },
    ),
    Operation(
        "science.heat_wall",
        "Multilayer thermal resistance",
        ("cad", "cam"),
        "Sector physics",
        sp.heat_wall,
        lambda: {
            "layers": [{"thickness_m": 0.01, "conductivity_w_mk": 10}],
            "area_m2": 1,
            "hot_k": 350,
            "cold_k": 300,
            "h_hot": 100,
            "h_cold": 100,
        },
    ),
    Operation(
        "science.pipe_flow",
        "Single-phase pipe pressure-loss analysis",
        ("cad", "cam"),
        "Sector physics",
        sp.pipe_flow,
        lambda: {
            "length_m": 10,
            "diameter_m": 0.05,
            "roughness_m": 0.00001,
            "density_kg_m3": 1000,
            "viscosity_pa_s": 0.001,
            "flow_m3_s": 0.001,
        },
    ),
    Operation(
        "science.thermal_expansion",
        "Uniaxial thermal restraint",
        ("cad", "cam"),
        "Sector physics",
        sp.thermal_expansion,
        lambda: {"length_m": 1, "alpha_per_k": 0.000012, "delta_k": 50, "E_pa": 200e9, "restraint_fraction": 0.5},
    ),
    Operation(
        "science.oscillator",
        "Harmonic vibration response",
        ("cad", "cam"),
        "Sector physics",
        sp.oscillator,
        lambda: {"mass_kg": 2, "stiffness_n_m": 2000, "damping_ns_m": 10, "force_n": 10, "frequencies_hz": [0, 5, 10]},
    ),
    Operation(
        "cad.topology_audit",
        "B-rep and tessellation incidence audit",
        ("cad", "cam"),
        "Geometry",
        ps.topology_audit,
        lambda: {"document": _bored()},
    ),
    Operation(
        "cam.turning_stock",
        "Stepped turning depth envelope",
        ("cam",),
        "Manufacturing",
        ps.turning_stock,
        lambda: {
            "stock_diameter_mm": 40,
            "profile": [
                {"z_start_mm": 0, "z_end_mm": 20, "diameter_mm": 30},
                {"z_start_mm": 20, "z_end_mm": 40, "diameter_mm": 25},
            ],
            "radial_pass_mm": 2,
            "allowance_mm": 0.2,
        },
    ),
    Operation(
        "cam.sheet_nesting",
        "Grain-aware rectangular sheet nesting",
        ("cam",),
        "Manufacturing",
        ps.sheet_nesting,
        lambda: {
            "sheet_mm": [100, 60],
            "parts": [{"id": "plate", "size_mm": [30, 20], "quantity": 4, "allow_rotate": True}],
            "gap_mm": 2,
            "edge_mm": 2,
        },
    ),
    Operation(
        "cad.harness",
        "Capacity-aware electrical cable channel routing",
        ("cad",),
        "Geometry",
        cad_engineering.harness_route,
        lambda: {
            "nodes": [
                {"id": "A", "xyz": [0, 0, 0]},
                {"id": "B", "xyz": [100, 0, 0]},
                {"id": "C", "xyz": [100, 100, 0]},
            ],
            "channels": [
                {"id": "AB", "a": "A", "b": "B", "usable_area_mm2": 10},
                {"id": "BC", "a": "B", "b": "C", "usable_area_mm2": 10},
            ],
            "circuits": [
                {"id": "W1", "from": "A", "to": "C", "outer_diameter_mm": 2, "conductor_area_mm2": 1, "current_a": 1}
            ],
        },
    ),
    Operation(
        "cam.operation_template",
        "Reusable parameterized machining operation template",
        ("cam",),
        "Manufacturing",
        cam_engineering.operation_template,
        lambda: {
            "template": {
                "id": "drill",
                "parameters": {"X": {"min": 5, "max": 15}},
                "operations": [{"strategy": "drill", "holes": [[{"$expr": "X"}, 10]], "depth": 0, "stepdown": 2}],
            },
            "parameters": {"X": 10},
            "job": _job(),
        },
    ),
    Operation(
        "cad.multi_bend",
        "Multi-bend sheet chain and flat allowances",
        ("cad", "cam"),
        "Geometry",
        cad_engineering.multi_bend_sheet,
        lambda: {
            "width_mm": 20,
            "thickness_mm": 2,
            "flanges_mm": [20, 30, 20],
            "bends": [{"angle_deg": 90, "inner_radius_mm": 5}, {"angle_deg": -90, "inner_radius_mm": 5}],
        },
    ),
    Operation(
        "cad.draft_screen",
        "Sampled mold draft angle inspection",
        ("cad",),
        "Quality",
        cad_engineering.housing_draft_screen,
        lambda: {"document": _box()},
    ),
    Operation(
        "cam.rotary_envelope",
        "Conservative simultaneous A/C swept envelope",
        ("cam",),
        "Verification",
        cam_engineering.rotary_envelope,
        lambda: {
            "poses": [[0, 0, 0, 0, 0], [10, 0, 0, 30, 40]],
            "components": [{"id": "head", "bounds": [[-2, -2, 0], [2, 2, 10]]}],
            "obstacles": [{"id": "fixture", "bounds": [[40, 0, 0], [45, 5, 5]]}],
        },
    ),
    Operation(
        "cam.wire_taper",
        "Synchronized tapered wire geometry",
        ("cam",),
        "Manufacturing",
        cam_engineering.tapered_wire_path,
        lambda: {
            "lower_profile": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "upper_profile": [[1, 1], [9, 1], [9, 9], [1, 9]],
            "lower_z": 0,
            "upper_z": 10,
            "max_wire_angle_deg": 10,
        },
    ),
    Operation(
        "cad.feature_patterns",
        "Associative parameter expressions and hole pattern regeneration",
        ("cad",),
        "Geometry",
        evaluate,
        lambda: {
            "data": {
                "features": [
                    {"op": "base", "shape": {"type": "box", "width": {"$expr": "L"}, "depth": 20, "height": 5}},
                    {
                        "op": "feature_pattern",
                        "shape": {"type": "cylinder", "radius": 1, "height": 5, "at": [5, 5, 0]},
                        "count": 3,
                        "pitch": [5, 0, 0],
                    },
                ],
                "parameters": {"pitch": 5, "L": {"$expr": "pitch*5"}},
            }
        },
    ),
    Operation(
        "cam.revision_reconcile",
        "CAD revision binding and proposed CAM regeneration",
        ("cam",),
        "Manufacturing",
        handoff.reconcile_handoff,
        lambda: {"before": _bored(), "after": _bored(), "job": handoff.create_handoff(_bored())["job"]},
    ),
    Operation(
        "cam.peck_drill",
        "Expanded peck drilling cycle",
        ("cam",),
        "Manufacturing",
        cam_engineering.peck_drill,
        lambda: {
            "holes": [[5, 5], [10, 10]],
            "top_z": 5,
            "bottom_z": 0,
            "safe_z": 10,
            "peck_mm": 2,
            "feed_mm_min": 100,
            "tool": 1,
            "rpm": 3000,
        },
    ),
    Operation(
        "cad.pipe_route",
        "Tangent-elbow hollow pipe route",
        ("cad", "cam"),
        "Geometry",
        cad_engineering.pipe_route,
        lambda: {
            "points": [[0, 0, 0], [100, 0, 0], [100, 100, 0]],
            "outer_diameter_mm": 10,
            "wall_mm": 1,
            "bend_radius_mm": 20,
        },
    ),
    Operation(
        "cad.model_difference",
        "Exact revision solid-change comparison",
        ("cad", "cam"),
        "Geometry",
        cad_engineering.model_difference,
        lambda: {"before": _box(), "after": _bored()},
    ),
    Operation(
        "cad.design_check",
        "Rule-based mechanical design checks",
        ("cad", "cam"),
        "Quality",
        cad_engineering.design_check,
        lambda: {"document": _box(), "rules": [{"id": "dim", "metric": "width_mm", "min": 19, "max": 21}]},
    ),
    Operation(
        "cad.assembly_bom",
        "Hierarchical assembly quantity and mass rollup",
        ("cad", "cam"),
        "Geometry",
        cad_engineering.assembly_bom,
        lambda: {
            "components": [
                {"id": "part", "document": _box()},
                {"id": "assembly", "children": [{"id": "part", "quantity": 3}]},
            ]
        },
    ),
    Operation(
        "cad.sphere_fit",
        "Reverse-engineered spherical feature",
        ("cad",),
        "Reverse engineering",
        cad_engineering.sphere_fit,
        lambda: {
            "points": [
                [1 + 5 * x, 2 + 5 * y, 3 + 5 * z]
                for x, y, z in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
            ]
        },
    ),
    Operation(
        "cad.scan_registration",
        "Trimmed rigid point-cloud registration",
        ("cad", "cam"),
        "Reverse engineering",
        cad_engineering.scan_registration,
        lambda: {
            "reference": [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4], [1, 2, 3], [4, 2, 1]],
            "observed": [[1, 2, 3], [3, 2, 3], [1, 5, 3], [1, 2, 7], [2, 4, 6], [5, 4, 4]],
        },
    ),
    Operation(
        "cam.cutting_conditions",
        "Chip thinning and power-limited feed estimates",
        ("cam",),
        "Manufacturing",
        cam_engineering.cutting_conditions,
        lambda: {
            "diameter_mm": 10,
            "flutes": 4,
            "cutting_speed_m_min": 100,
            "chip_load_mm": 0.05,
            "radial_depth_mm": 1,
            "axial_depth_mm": 5,
            "specific_force_n_mm2": 1800,
            "machine": {"rpm_max": 10000, "feed_max_mm_min": 3000, "cutting_power_kw": 2, "torque_nm": 5},
        },
    ),
    Operation(
        "cam.trajectory_timing",
        "Axis velocity and acceleration cycle estimate",
        ("cam",),
        "Verification",
        cam_engineering.trajectory_timing,
        lambda: {
            "positions": [[0, 0, 0], [10, 0, 0], [20, 0, 0], [20, 10, 0]],
            "requested_feed_mm_min": 600,
            "axis_velocity_mm_s": [20, 20, 10],
            "axis_acceleration_mm_s2": [100, 100, 50],
        },
    ),
    Operation(
        "cam.machine_envelope",
        "Continuous translating machine envelope verification",
        ("cam",),
        "Verification",
        cam_engineering.translation_machine_screen,
        lambda: {
            "positions": [[0, 0, 0], [20, 0, 0]],
            "components": [{"id": "head", "bounds": [[-2, -2, 0], [2, 2, 10]]}],
            "obstacles": [{"id": "fixture", "bounds": [[30, 0, 0], [35, 5, 5]]}],
            "axis_bounds": [[-10, -10, -10], [100, 100, 100]],
        },
    ),
    Operation(
        "cam.rest_raster",
        "Conservative rest stock raster strategy",
        ("cam",),
        "Manufacturing",
        cam_engineering.rest_raster,
        lambda: {
            "stock_height": [[5] * 10 for _ in range(10)],
            "target_height": [[2] * 10 for _ in range(10)],
            "cell_mm": 1,
            "tool_radius_mm": 1,
            "depth_mm": 3,
        },
    ),
    Operation(
        "cam.scallop",
        "Ball-end scallop-based stepover",
        ("cam",),
        "Manufacturing",
        cam_engineering.scallop_spacing,
        lambda: {"ball_radius_mm": 5, "scallop_mm": 0.01},
    ),
    Operation(
        "or.design_space",
        "Opt-in constrained Pareto design exploration",
        ("cad", "cam"),
        "Operations research",
        optimization.design_space,
        lambda: {
            "document": {
                "parameters": {"L": 10},
                "features": [
                    {"op": "base", "shape": {"type": "box", "width": {"$expr": "L*2"}, "depth": 10, "height": 5}}
                ],
            },
            "bounds": {"L": [8, 15]},
            "objectives": [{"metric": "mass_kg", "direction": "min"}, {"metric": "width_mm", "direction": "max"}],
            "constraints": [{"metric": "width_mm", "min": 18, "max": 28}],
            "samples": 8,
            "consent": False,
        },
    ),
    Operation(
        "cad.entity_sketch",
        "Constrained line, circle and arc sketch",
        ("cad",),
        "Geometry",
        sketch.solve,
        lambda: {
            "entities": [{"id": "c", "kind": "circle", "center": [1, 1], "radius": 2}],
            "constraints": [
                {"kind": "fix_point", "a": {"entity": "c", "point": "center"}, "value": [0, 0]},
                {"kind": "radius", "entity": "c", "value": 4},
            ],
        },
    ),
    Operation(
        "cad.sketch_extrusion",
        "Closed sketch profiles with inner voids",
        ("cad",),
        "Geometry",
        sketch.extrude_profile,
        lambda: {
            "entities": [
                {"id": "a", "kind": "circle", "center": [0, 0], "radius": 5},
                {"id": "b", "kind": "circle", "center": [0, 0], "radius": 2},
            ],
            "loops": [["a"], ["b"]],
            "height_mm": 10,
        },
    ),
    Operation(
        "cam.ball_gouge",
        "Continuous swept-ball model clearance screen",
        ("cam",),
        "Verification",
        gouge.ball_gouge,
        lambda: {"document": _box(), "centers": [[0, 5, 8], [20, 5, 8]], "tool_radius_mm": 2},
    ),
    Operation(
        "cad.orthographic",
        "Hidden-line orthographic model views",
        ("cad",),
        "Drafting",
        projection.project,
        lambda: {"document": _bored()},
    ),
    Operation(
        "cad.drawing_sheet",
        "Multi-view DXF drawing layout",
        ("cad",),
        "Drafting",
        projection.drawing_sheet,
        lambda: {"document": _bored()},
    ),
    Operation(
        "science.block_mesh",
        "Conforming rectangular tetrahedral mesh",
        ("cad", "cam"),
        "Simulation",
        meshing.block_mesh,
        lambda: {"document": _box(), "divisions": [2, 2, 2]},
    ),
    Operation(
        "science.block_analysis",
        "Geometry-to-FEA pressure load analysis",
        ("cad", "cam"),
        "Simulation",
        meshing.block_analysis,
        lambda: {
            "document": _box(),
            "divisions": [2, 2, 2],
            "E": 200e9,
            "nu": 0.3,
            "fixed_face": "xmin",
            "loaded_face": "xmax",
            "pressure_pa": 1e6,
        },
    ),
    Operation(
        "science.transient",
        "Consistent-mass transient solid dynamics",
        ("cad", "cam"),
        "Simulation",
        dynamics.transient,
        lambda: {
            **{k: v for k, v in _fea().items() if k != "loads"},
            "density": 7850,
            "loads": [{"node": 1, "component": 0, "history": [[0, 0], [0.001, 1000], [0.01, 1000]]}],
            "dt": 0.0001,
            "steps": 20,
        },
    ),
    Operation(
        "or.job_shop",
        "Finite-resource job shop optimization",
        ("cam",),
        "Operations research",
        planning.job_shop,
        lambda: {
            "jobs": [
                {"id": "A", "operations": [{"machine": "M1", "duration_h": 2}, {"machine": "M2", "duration_h": 1}]},
                {"id": "B", "operations": [{"machine": "M2", "duration_h": 2}, {"machine": "M1", "duration_h": 1}]},
            ]
        },
    ),
    Operation(
        "or.material_blend",
        "Constrained material cost minimization",
        ("cad", "cam"),
        "Operations research",
        planning.material_blend,
        lambda: {
            "materials": [
                {"id": "A", "cost_per_kg": 1, "fractions": {"X": 0.2}},
                {"id": "B", "cost_per_kg": 2, "fractions": {"X": 0.8}},
            ],
            "requirements": {"X": [0.5, 0.6]},
            "total_mass": 100,
        },
    ),
    Operation(
        "quality.plane",
        "Measured plane deviation and guard band",
        ("cad", "cam"),
        "Metrology",
        metrology.plane_fit,
        lambda: {
            "points": [[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0.001]],
            "tolerance_mm": 0.01,
            "expanded_uncertainty_mm": 0.001,
        },
    ),
    Operation(
        "quality.cylinder",
        "Least-squares cylinder and diameter screen",
        ("cad", "cam"),
        "Metrology",
        metrology.cylinder_fit,
        lambda: {
            "points": [
                [5 * math.cos(i * math.pi / 4), 5 * math.sin(i * math.pi / 4), z] for z in (0, 10, 20) for i in range(8)
            ],
            "nominal_diameter_mm": 10,
            "tolerance_mm": 0.01,
        },
    ),
    Operation(
        "quality.capability",
        "Overall process performance indices",
        ("cam",),
        "Metrology",
        metrology.capability,
        lambda: {"values": [10 + ((i % 7) - 3) * 0.001 for i in range(35)], "lower": 9.98, "upper": 10.02},
    ),
    Operation(
        "quality.tolerance_stack",
        "Correlated tolerance uncertainty propagation",
        ("cad", "cam"),
        "Metrology",
        metrology.tolerance_stack,
        lambda: {
            "terms": [
                {"nominal": 20, "sigma": 0.01, "bilateral_tolerance": 0.03},
                {"nominal": 5, "sigma": 0.01, "bilateral_tolerance": 0.03, "coefficient": -1},
            ],
            "nominal_min": 14.9,
            "nominal_max": 15.1,
        },
    ),
    Operation(
        "cad.assembly_mates",
        "Constrained 3D assembly",
        ("cad",),
        "Geometry",
        design.constrained_assembly,
        lambda: {
            "parts": [
                {"id": "base", "fixed": True, "document": _box()},
                {"id": "part", "translation": [25, 1, 0], "document": _box()},
            ],
            "mates": [{"a": "base", "b": "part", "kind": "coincident", "point_a": [25, 0, 0]}],
        },
    ),
    Operation(
        "cad.configurations",
        "Design configurations",
        ("cad",),
        "Geometry",
        design.configurations,
        lambda: {
            "document": {
                "parameters": {"L": 10},
                "features": [
                    {"op": "base", "shape": {"type": "box", "width": {"$expr": "L*2"}, "depth": 10, "height": 5}}
                ],
            },
            "variants": [{"name": "small", "parameters": {"L": 8}}, {"name": "large", "parameters": {"L": 15}}],
        },
    ),
    Operation(
        "cad.sheet_bend",
        "Sheet metal bend / flat pattern",
        ("cad",),
        "Geometry",
        design.single_bend,
        lambda: {"width": 20, "flange_a": 30, "flange_b": 40, "thickness": 2, "radius": 3},
    ),
    Operation(
        "cad.freeform",
        "Freeform surface fit",
        ("cad",),
        "Geometry",
        design.freeform,
        lambda: {"points": [[[x, y, 0.1 * x * y] for y in range(3)] for x in range(3)]},
    ),
    Operation(
        "cad.frame",
        "Structural frame cut list",
        ("cad",),
        "Geometry",
        design.frame_members,
        lambda: {
            "nodes": [[0, 0, 0], [0, 0, 100]],
            "members": [{"a": 0, "b": 1, "section": "rectangular", "width": 10, "height": 10, "wall": 1}],
        },
    ),
    Operation(
        "cad.faces",
        "Persistent face signatures",
        ("cad",),
        "Direct edit",
        direct.face_signatures,
        lambda: {"document": _box()},
    ),
    Operation(
        "cad.pushpull",
        "Planar face push/pull",
        ("cad",),
        "Direct edit",
        direct.move_planar_face,
        lambda: {
            "document": _box(),
            "signature": next(
                f["signature"]
                for f in direct.face_signatures(document=_box())["faces"]
                if f.get("normal") == [0.0, 0.0, 1.0]
            ),
            "offset_mm": 2,
        },
    ),
    Operation(
        "cam.holes",
        "Automatic cylindrical feature recognition",
        ("cad", "cam"),
        "Manufacturing",
        direct.recognize_holes,
        lambda: {"document": _bored()},
    ),
    Operation(
        "cam.hole_plan",
        "Feature-based drilling proposal",
        ("cam",),
        "Manufacturing",
        direct.hole_plan,
        lambda: {"document": _bored(), "tool_library": [{"id": 1, "kind": "drill", "diameter_mm": 4, "flute_mm": 8}]},
    ),
    Operation(
        "cam.multi_tool",
        "Multi-tool machining and emitted-code verification",
        ("cam",),
        "Manufacturing",
        manufacturing.multi_tool,
        _multijob,
    ),
    Operation(
        "cam.exact_stock",
        "Exact swept-solid stock comparison",
        ("cam",),
        "Manufacturing",
        manufacturing.exact_stock,
        _exact,
    ),
    Operation(
        "cam.kinematics",
        "A/C swivel-head inverse kinematics",
        ("cam",),
        "Manufacturing",
        manufacturing.indexed_kinematics,
        lambda: {
            "points": [{"tcp": [10, 20, 30], "axis": [0, 1, 0]}],
            "tool_length": 40,
            "limits": {"A": [-100, 100], "C": [-360, 360]},
        },
    ),
    Operation(
        "cam.nc_parse",
        "Independent NC interpretation",
        ("cam",),
        "Verification",
        nc.interpret,
        lambda: {"program": _nc()},
    ),
    Operation(
        "cam.nc_verify",
        "Posted NC axis and fixture screen",
        ("cam",),
        "Verification",
        nc.verify,
        lambda: {
            "program": _nc(),
            "machine": {"xyz": [[-20, -20, -20], [100, 100, 100]]},
            "tools": {"1": {"radius_mm": 1, "length_mm": 10}},
        },
    ),
    Operation(
        "cam.probing",
        "Offline work-coordinate alignment",
        ("cam",),
        "Verification",
        manufacturing.probing,
        lambda: {"nominal": [[0, 0, 0], [10, 0, 0], [0, 10, 0]], "observed": [[1, 2, 3], [11, 2, 3], [1, 12, 3]]},
    ),
    Operation(
        "cam.additive",
        "B-rep layer sections and infill",
        ("cam",),
        "Fabrication",
        fabrication.slice_model,
        lambda: {"document": _bored(), "layer_mm": 1, "line_spacing_mm": 0.5},
    ),
    Operation(
        "cam.sheet_profile",
        "Kerf-compensated sheet profile",
        ("cam",),
        "Fabrication",
        fabrication.sheet_profile,
        lambda: {"document": _bored(), "z_mm": 2, "kerf_mm": 0.15},
    ),
    Operation(
        "cam.access",
        "Sampled tool holder access",
        ("cam",),
        "Verification",
        fabrication.tool_access,
        lambda: {
            "points": [[0, 0, 0], [10, 0, 0]],
            "axes": [[0, 0, 1], [0, 0, 1]],
            "fixture_boxes": [[[20, 20, 0], [30, 30, 10]]],
            "tool_length_mm": 10,
            "holder_radius_mm": 2,
        },
    ),
    Operation(
        "science.thermal",
        "Steady/transient tetrahedral heat conduction",
        ("cad", "cam"),
        "Simulation",
        fea.thermal,
        _thermal,
    ),
    Operation(
        "science.linear", "3D static, thermoelastic and modal FEA", ("cad", "cam"), "Simulation", fea.linear, _fea
    ),
    Operation(
        "science.nonlinear",
        "3D nonlinear hyperelastic FEA",
        ("cad", "cam"),
        "Simulation",
        fea.nonlinear,
        lambda: {**_fea(), "steps": 2},
    ),
    Operation(
        "ai.predict",
        "Opt-in layer-specific ML regression/classification",
        ("cad", "cam"),
        "Intelligence",
        intelligence.predict,
        _ml,
    ),
    Operation(
        "ai.anomaly",
        "Opt-in anomaly screening",
        ("cad", "cam"),
        "Intelligence",
        intelligence.anomaly,
        lambda: {k: v for k, v in _ml().items() if k in ("layer", "observations", "queries", "provenance", "consent")},
    ),
]
from .gap_operations import ROWS as _GAP_ROWS
from .studio_operations import ROWS as _STUDIO_ROWS

from .cam_studio_flows import ROWS as _CAM_ROWS

OPS += [Operation(i, t, p, g, f, e) for i, t, p, g, f, e in (*_GAP_ROWS, *_STUDIO_ROWS, *_CAM_ROWS)]
BY_ID = {o.id: o for o in OPS}
if len(BY_ID) != len(OPS):
    raise RuntimeError("Duplicate workflow identifiers")


def catalogue(product):
    return [
        {"id": o.id, "title": o.title, "group": o.group, "parameters": list(inspect.signature(o.function).parameters)}
        for o in OPS
        if product in o.products
    ]


def example(product, operation):
    require(operation in BY_ID and product in BY_ID[operation].products, "Workflow unavailable")
    return clean(BY_ID[operation].example())


def execute(product, operation, params):
    require(operation in BY_ID and product in BY_ID[operation].products, "Workflow unavailable")
    require(type(params) is dict, "Workflow input must be JSON object")
    op = BY_ID[operation]
    try:
        inspect.signature(op.function).bind(**params)
    except TypeError as exc:
        raise InputError("Missing or unknown workflow parameters") from exc
    if (
        operation
        in {"ai.local_optimization", "ai.sobol_sensitivity", "ai.constrained_surrogate", "ai.multifidelity_gp"}
        and params.get("consent", False) is False
    ):
        return {"status": "conventional_default", "research_executed": False, "promoted": False, "qualified": False}
    require(_SLOTS.acquire(blocking=False), "Workflow capacity reached; retry after active jobs complete")
    started = time.monotonic()
    try:
        result = clean(op.function(**params))
        LOG.info(
            "workflow completed product=%s operation=%s duration_ms=%.2f",
            product,
            operation,
            (time.monotonic() - started) * 1000,
        )
        return result
    except InputError:
        LOG.info("workflow rejected product=%s operation=%s", product, operation)
        raise
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        LOG.info(
            "workflow input rejected product=%s operation=%s error_type=%s", product, operation, type(exc).__name__
        )
        raise InputError(f"Invalid workflow input: {str(exc)[:250]}") from exc
    finally:
        _SLOTS.release()
