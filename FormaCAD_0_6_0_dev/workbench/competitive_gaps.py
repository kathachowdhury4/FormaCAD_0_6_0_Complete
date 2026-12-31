"""Capability-level engineering backlog, not a commercial certification matrix.

Competitor reference areas are drawn from public product feature descriptions.
The implementation field identifies local executable scope, not full parity.

Status values:
  software_complete  the missing functions are written and tested here; the last
                     column names the evidence or work that is still outside
  partial            part of the functions is missing
  external           cannot be finished by software alone: licence or physical proof
No status is a certification.
"""

from __future__ import annotations
from .core import require

# (ID, product, capability, implementation status, executable evidence, remaining depth)
GAPS = (
    (
        "C01",
        "cad",
        "Feature-level linear and circular patterns",
        "software_complete",
        "cad.persistent_names;cad.feature_patterns;cad.reference_pattern",
        "Independent check on real supplier models",
    ),
    (
        "C02",
        "cad",
        "Expression dependencies and feature suppression",
        "software_complete",
        "cad.dependency_graph;cad.feature_patterns;cad.linked_assembly",
        "Independent check on a large real assembly",
    ),
    (
        "C03",
        "cad",
        "Piping and tube routing",
        "software_complete",
        "cad.pipe_network;cad.pipe_route;cad.auto_pipe_route",
        "Pipe stress, support spans and branch reinforcement; obstacles are boxes; vendor fitting data must be supplied",
    ),
    (
        "C04",
        "cad",
        "Model-based validation",
        "software_complete",
        "cad.design_rules;cad.gdt_check;cad.design_check;cad.draft_screen",
        "Thickness, draft and undercut are measured at sampled points, so a feature between samples can be missed",
    ),
    (
        "C05",
        "cad",
        "Revision geometry comparison",
        "software_complete",
        "cad.resolve_references;cad.model_difference;cad.face_correspondence;cad.boolean_partition;cad.coincident_lineage",
        "Independent check on a set of real revisions; unclear faces stop for review",
    ),
    (
        "C06",
        "cad",
        "Assembly BOM and mass rollup",
        "software_complete",
        "cad.variant_bom;cad.bom_reconcile;cad.erp_export;cad.where_used;cad.assembly_bom",
        "Connection to the customer's ERP system",
    ),
    (
        "C07",
        "cad",
        "Scan reconstruction and registration",
        "software_complete",
        "cad.global_registration;cad.sphere_fit;cad.scan_registration;cad.point_plane_icp",
        "Tests with real scanner data and a scanner uncertainty budget",
    ),
    (
        "C08",
        "cad",
        "Sketch and parametric history",
        "software_complete",
        "cad.sketch_solver;cad.entity_sketch",
        "Further entity types on customer request",
    ),
    (
        "C09",
        "cad",
        "Complex surface continuity and styling",
        "software_complete",
        "cad.fill_region;cad.fair_surface;cad.surface_quality;cad.freeform;cad.bezier_join;cad.polygon_loft;cad.surface_seam;cad.trimmed_patch;cad.patch_intersection;cad.sew_patches",
        "Visual class-A approval by a surface designer",
    ),
    (
        "C10",
        "cad",
        "Sheet metal",
        "software_complete",
        "cad.sheet_network;cad.bend_sequence;cad.sheet_bend;cad.multi_bend",
        "Bend tests for K factors; real punch and die shapes",
    ),
    (
        "C11",
        "cad",
        "Frame and weldment design",
        "software_complete",
        "cad.frame_detailing;cad.section_library;cad.weld_size;cad.cut_stock;cad.frame_code_check;cad.frame",
        "Connection design review by a responsible engineer",
    ),
    (
        "C12",
        "cad",
        "Wire harness design",
        "software_complete",
        "cad.harness_engineering;cad.harness",
        "Vendor connector and wire data; thermal test of bundles",
    ),
    (
        "C13",
        "cad",
        "Model-based definition",
        "software_complete",
        "cad.semantic_pmi;cad.gdt_check;cad.orthographic",
        "Read test in other CAD systems; tolerances beyond the implemented kinds",
    ),
    (
        "C14",
        "cad",
        "Exchange with other CAD systems",
        "software_complete",
        "cad.step_assembly;cad.step_assembly_read;cad.format_matrix",
        "STEP AP242 is the agreed exchange format; native CATIA, NX, SolidWorks, Creo, Parasolid, ACIS and JT files are refused",
    ),
    (
        "C15",
        "cad",
        "Full assembly motion and mechanisms",
        "software_complete",
        "cad.contact_dynamics;cad.multibody_dynamics;cad.gear_pair;cad.assembly_mates;cad.assembly_clearance;cad.four_bar;cad.joint_motion",
        "Contact bodies are convex hulls and joints have no friction; comparison with a measured mechanism",
    ),
    (
        "C17",
        "cad",
        "Industrial freeform reverse-engineering pipeline",
        "software_complete",
        "cad.fill_region;cad.mesh_charts;cad.chart_surfaces;cad.plane_segments;cad.reconstruct_uv_surface;cad.scan_chart;cad.harmonic_disk_uv",
        "Seams match in position and tangent, not in curvature; class-A approval; tests with real scans",
    ),
    (
        "C16",
        "cad",
        "Enterprise design collaboration",
        "software_complete",
        "cad.three_way_merge",
        "Security review, load test and connection to a commercial PLM system",
    ),
    (
        "M01",
        "cam",
        "Rest-stock machining",
        "software_complete",
        "cam.rest_machining;cam.rest_raster;cam.adaptive_stock;cam.slot_trochoid",
        "Three-axis height maps only; undercut stock needs the older octree tool",
    ),
    (
        "M02",
        "cam",
        "Feed optimization",
        "software_complete",
        "cam.force_calibration;cam.feed_schedule;cam.cutting_conditions;cam.engagement_feed;cam.regenerative_lobes;cam.multimode_chatter;cam.helical_milling_forces;cam.taylor_tool_life;cam.cutting_heat_slabs",
        "Force measurements on the customer's machine, tool and material",
    ),
    (
        "M03",
        "cam",
        "NC acceleration and cycle timing",
        "software_complete",
        "cam.trajectory_planner;cam.trajectory_timing;cam.quintic_timing;cam.blended_polyline",
        "Comparison with the motion of a real controller",
    ),
    (
        "M04",
        "cam",
        "Machine digital twin collision verification",
        "software_complete",
        "cam.machine_twin;cam.mesh_to_bodies;cam.machine_envelope;cam.rotary_envelope;cam.tool_assembly_clearance;cam.ac_machine_clearance",
        "Measured machine geometry and calibration; seeded collision trial on the machine",
    ),
    (
        "M05",
        "cam",
        "Scallop-controlled finishing",
        "software_complete",
        "cam.iso_scallop;cam.five_axis_surface;cam.scallop;cam.surface_ball_raster",
        "Measured surface of a test cut",
    ),
    (
        "M06",
        "cam",
        "Associative CAD/CAM update",
        "software_complete",
        "cam.feature_binding;cam.associative_update;cam.revision_reconcile",
        "Independent check on a set of real revisions",
    ),
    (
        "M07",
        "cam",
        "Expanded drilling cycles",
        "software_complete",
        "cam.controller_post;cam.spindle_transfer;cam.peck_drill",
        "Confirmation of every cycle on the real controller",
    ),
    (
        "M08",
        "cam",
        "4/5-axis machining",
        "software_complete",
        "cam.five_axis_surface;cam.kinematics;cam.continuous_ac;cam.ac_machine_clearance;cam.collision_aware_ac",
        "Test cut with measured axis errors; collision with the machine needs its real geometry",
    ),
    (
        "M09",
        "cam",
        "Advanced roughing",
        "software_complete",
        "cam.adaptive_levels;cam.adaptive_clearing;cam.exact_stock;cam.island_pocket;cam.adaptive_stock;cam.slot_trochoid",
        "Climb-only mode makes many lifts near walls; cutting trial",
    ),
    (
        "M10",
        "cam",
        "Turning and mill-turn",
        "software_complete",
        "cam.bore_profile;cam.turning_post;cam.turn_profile;cam.thread_program;cam.spindle_transfer;cam.turning_stock;cam.channel_sync;cam.radial_groove;cam.thread_helix",
        "Tilted-spindle turning; confirmation on the real lathe control; cutting trial",
    ),
    (
        "M11",
        "cam",
        "EDM and wire EDM",
        "software_complete",
        "cam.kerf_calibration;cam.cutting_program;cam.wire_taper",
        "Test cuts on the machine: kerf and lag come only from those",
    ),
    (
        "M12",
        "cam",
        "Robot and hybrid manufacturing",
        "software_complete",
        "cam.robot_program;cam.robot_calibration;cam.deposition_plan;cam.robot_ik;cam.robot_path",
        "Robot vendor data, measured calibration poses and a welding trial",
    ),
    (
        "M13",
        "cam",
        "Additive manufacturing",
        "software_complete",
        "cam.build_orientation;cam.support_plan;cam.scan_vectors;cam.powder_window;cam.layer_distortion;cam.additive",
        "Density cubes and printed calibration parts for every powder and machine",
    ),
    (
        "M14",
        "cam",
        "Nesting and sheet cutting",
        "software_complete",
        "cam.true_shape_nesting;cam.cutting_program;cam.sheet_profile;cam.sheet_nesting;cam.polygon_nesting",
        "Best nesting is proved only when the sheet count equals the area bound",
    ),
    (
        "M15",
        "cam",
        "Probing and inspection",
        "software_complete",
        "cam.probing_cycle;cam.probing_result;cam.datum_alignment;cam.deviation_map;quality.position_tolerance;cam.probing;quality.cylinder;cam.affine_calibration",
        "Probe and machine calibration with traceable artefacts",
    ),
    (
        "M16",
        "cam",
        "Postprocessor library",
        "software_complete",
        "cam.controller_post;cam.controller_decode;cam.nc_parse;cam.nc_verify;cam.nc_trace_match;cam.verified_linear_post",
        "Every post kit must be confirmed on its real controller; no controller has checked the output",
    ),
    (
        "M17",
        "cam",
        "Tool and workholding libraries",
        "software_complete",
        "cam.tool_library;cam.tool_assembly;cam.setup_robustness;cam.multi_tool;cam.fixture_equilibrium",
        "Vendor tool data must be imported; clamping test",
    ),
    (
        "M18",
        "cam",
        "Process automation and templates",
        "software_complete",
        "cam.workflow_template;cam.machine_observations;cam.operation_template",
        "Connection to the customer's MES and machines",
    ),
    (
        "S01",
        "both",
        "Independent engineering qualification",
        "external",
        "quality.verification_plan;quality.test_cut_plan;quality.trial_result",
        "Physical tests, independent software comparison and signed review by outside parties",
    ),
    (
        "S02",
        "both",
        "Country-code automatic verification",
        "partial",
        "quality.country_applicability;quality.country_basis;cad.frame_code_check;cad.steel_member_code_check;cad.concrete_beam_code_check;quality.iso_fit_limits",
        "Steel equations run for 26 of 26 countries and concrete beams for 25; 3 steel and 10 concrete sets are unconfirmed; Israeli concrete, machine safety and all signed reviews are missing",
    ),
    (
        "S03",
        "both",
        "AI advisory and optimization",
        "software_complete",
        "ai.model_selector;cam.plan_selector;ai.governed_model;ai.drift_check;ai.predict;or.design_space;ai.sobol_sensitivity;ai.constrained_surrogate;ai.multifidelity_gp",
        "Real industry data sets and an independent evaluation",
    ),
)


def catalogue(product):
    require(product in ("cad", "cam"), "Invalid product")
    return [
        {"id": key, "product": p, "capability": name, "status": status, "workflow": evidence, "remaining": remaining}
        for key, p, name, status, evidence, remaining in GAPS
        if p in (product, "both")
    ]
