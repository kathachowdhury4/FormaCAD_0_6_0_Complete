"""Structural gap-closure candidates, AI/ML intentionally deferred."""

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever
from kernels.structures.model_edit import subdivide_advanced, section_catalog_import
from kernels.structures.concrete_damage import concrete_cycle
from kernels.structures.isolation import isolated_building
from kernels.structures.load_specialized import polygon_tributary_load, crane_runway_load, diaphragm_eccentricity
from kernels.structures.ifc_axis import ifc_physical_axes
from kernels.structures.staged_creep import staged_creep_truss
from kernels.structures.section_advanced import channel_section, built_up_section
import math

m = cantilever()
_ifc = """ISO-10303-21;
HEADER;FILE_SCHEMA(('IFC4'));ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCCARTESIANPOINT((4.,0.,0.));
#3=IFCPOLYLINE((#1,#2));
#4=IFCSHAPEREPRESENTATION($,'Axis','Curve3D',(#3));
#5=IFCPRODUCTDEFINITIONSHAPE($,$,(#4));
#6=IFCBEAM('SyntheticBeam',$,'Demo',$,$,$,#5,$,.BEAM.);
ENDSEC;END-ISO-10303-21;"""
# A two-node horizontal cantilever is not a meaningful full diaphragm; use two
# nodes at equal elevation for demonstrating the torsion generator's load mapping.
OPS8 = {
    "subdivide_advanced": op(
        subdivide_advanced,
        "Advanced member subdivision preserving releases and loads",
        {"model": m, "member": "M1", "fractions": [0.2, 0.5, 0.8]},
    ),
    "nonprismatic_member": op(
        subdivide_advanced,
        "Nonprismatic member with interpolated section properties",
        {
            "model": m,
            "member": "M1",
            "fractions": [0.25, 0.5, 0.75],
            "section_stations": [
                {"t": 0, **{k: m["sections"][0][k] for k in ("A", "Iy", "Iz", "J", "cy", "cz")}},
                {"t": 1, **{k: m["sections"][0][k] * 0.7 for k in ("A", "Iy", "Iz", "J", "cy", "cz")}},
            ],
        },
    ),
    "section_catalog_import": op(
        section_catalog_import,
        "Import country-filtered section properties with provenance",
        {
            "csv_text": "id,country,A,Iy,Iz,J,cy,cz\nDEMO,IN,0.02,0.0001,0.00005,0.00003,0.1,0.15\n",
            "country": "IN",
            "source": "Synthetic SI data",
        },
    ),
    "concrete_cycle": op(
        concrete_cycle,
        "Unilateral concrete damage and crack-band softening",
        {
            "strains": [0, 0.0001, 0.0005, 0, -0.001, -0.002, -0.003, 0, 0.0002],
            "E": 30e9,
            "ft": 3e6,
            "fc": 30e6,
            "tensile_fracture_energy": 100,
            "characteristic_length": 0.1,
            "peak_compression_strain": 0.002,
            "ultimate_compression_strain": 0.0035,
        },
    ),
    "isolated_building": op(
        isolated_building,
        "Nonlinear base isolated shear building response",
        {
            "masses": [20000, 40000, 40000],
            "story_heights": [3, 3],
            "links": [
                {"stiffness": 1e7, "yield_force": 100000, "hardening": 2e5},
                {"stiffness": 1e8, "yield_force": 1000000, "hardening": 1e6},
                {"stiffness": 1e8, "yield_force": 1000000, "hardening": 1e6},
            ],
            "ground_acceleration": [2 * math.sin(i * 0.1) for i in range(100)],
            "dt": 0.02,
            "alpha": 0.1,
        },
    ),
    "polygon_tributary_load": op(
        polygon_tributary_load,
        "Nonconvex polygon consistent pressure loading",
        {"vertices": [[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3]], "pressure": 1000},
    ),
    "crane_runway_load": op(
        crane_runway_load,
        "Crane rail wheel loads and horizontal reactions",
        {
            "trolley_positions": [0, 2, 4, 6, 8],
            "bridge_span": 8,
            "bridge_weight": 20000,
            "trolley_weight": 5000,
            "lifted_weight": 50000,
            "wheels_per_rail": 2,
            "impact_factor": 1.2,
            "braking_fraction": 0.1,
            "side_fraction": 0.05,
        },
    ),
    "diaphragm_eccentricity": op(
        diaphragm_eccentricity,
        "Accidental diaphragm torsional case generation",
        {
            "model": m,
            "case": "TIP",
            "levels": [{"nodes": ["N1", "N2"], "master": "N2"}],
            "accidental_eccentricity": 0.05,
            "direction": "y",
        },
    ),
    "ifc_physical_axes": op(
        ifc_physical_axes,
        "Import supported IFC physical axis representation",
        {"ifc_text": _ifc, "scale_to_m": 1, "material": m["materials"][0], "section": m["sections"][0]},
    ),
    "staged_creep_truss": op(
        staged_creep_truss,
        "Staged construction creep and shrinkage",
        {
            "nodes": [
                {"id": "A", "xyz": [0, 0, 0], "fix": [True, True, True]},
                {"id": "B", "xyz": [3, 0, 0], "fix": [False, True, True]},
            ],
            "bars": [
                {
                    "id": "B1",
                    "i": "A",
                    "j": "B",
                    "A": 0.02,
                    "E": 30e9,
                    "kelvin_terms": [{"E": 20e9, "tau": 100}],
                }
            ],
            "stages": [
                {"time_s": 0, "activate": ["B1"], "load_increment": [{"node": "B", "f": [10000, 0, 0]}]},
                {"time_s": 100},
                {"time_s": 500, "shrinkage": {"B1": -0.0001}},
            ],
        },
    ),
    "channel_section": op(
        channel_section,
        "Open channel properties and sectorial warping",
        {"width": 0.1, "depth": 0.3, "web_thickness": 0.006, "flange_thickness": 0.01},
    ),
    "built_up_section": op(
        built_up_section,
        "Built-up section centroidal and principal inertias",
        {
            "rectangles": [
                {"width": 0.02, "depth": 0.2, "y": 0, "z": 0},
                {"width": 0.15, "depth": 0.01, "y": 0, "z": 0.105},
                {"width": 0.15, "depth": 0.01, "y": 0, "z": -0.105},
            ]
        },
    ),
}
