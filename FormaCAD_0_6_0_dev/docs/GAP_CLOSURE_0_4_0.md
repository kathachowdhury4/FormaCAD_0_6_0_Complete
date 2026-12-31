# Gap closure, release 0.4.0-dev (22 December 2026)

Source: CAD/CAM Detailed Gap Closure Report, 22 December 2026, 38 capability groups.

- **Software complete**: the missing functions are written and pass the tests in this package. The last column names what software cannot prove.
- **Partly complete**: part of the functions is missing.
- **Outside work needed**: a licence or a physical test is required.

No entry is a certification. No program from this package has been run on a real machine or controller.

Totals: 36 software complete, 1 partly complete, 1 needs outside work.

| ID | Capability | Status | New workflows | Still outside or limited |
|---|---|---|---|---|
| C01 | Feature-level linear and circular patterns | Software complete | cad.persistent_names | Independent check on real supplier models |
| C02 | Expression dependencies and feature suppression | Software complete | cad.dependency_graph | Independent check on a large real assembly |
| C03 | Piping and tube routing | Software complete | cad.pipe_network | Pipe stress, support spans and branch reinforcement; obstacles are boxes; vendor fitting data must be supplied |
| C04 | Model-based validation | Software complete | cad.design_rules, cad.gdt_check | Thickness, draft and undercut are measured at sampled points, so a feature between samples can be missed |
| C05 | Revision geometry comparison | Software complete | cad.resolve_references | Independent check on a set of real revisions; unclear faces stop for review |
| C06 | Assembly BOM and mass rollup | Software complete | cad.variant_bom, cad.bom_reconcile, cad.erp_export, cad.where_used | Connection to the customer's ERP system |
| C07 | Scan reconstruction and registration | Software complete | cad.global_registration | Tests with real scanner data and a scanner uncertainty budget |
| C08 | Sketch and parametric history | Software complete | cad.sketch_solver | Further entity types on customer request |
| C09 | Complex surface continuity and styling | Software complete | cad.fill_region, cad.fair_surface, cad.surface_quality | Visual class-A approval by a surface designer |
| C10 | Sheet metal | Software complete | cad.sheet_network, cad.bend_sequence | Bend tests for K factors; real punch and die shapes |
| C11 | Frame and weldment design | Software complete | cad.frame_detailing, cad.section_library, cad.weld_size, cad.cut_stock, cad.frame_code_check | Connection design review by a responsible engineer |
| C12 | Wire harness design | Software complete | cad.harness_engineering | Vendor connector and wire data; thermal test of bundles |
| C13 | Model-based definition | Software complete | cad.semantic_pmi, cad.gdt_check | Read test in other CAD systems; tolerances beyond the implemented kinds |
| C14 | Exchange with other CAD systems | Software complete | cad.step_assembly, cad.step_assembly_read, cad.format_matrix | STEP AP242 is the agreed exchange format; native CATIA, NX, SolidWorks, Creo, Parasolid, ACIS and JT files are refused |
| C15 | Full assembly motion and mechanisms | Software complete | cad.contact_dynamics, cad.multibody_dynamics, cad.gear_pair | Contact bodies are convex hulls and joints have no friction; comparison with a measured mechanism |
| C17 | Industrial freeform reverse-engineering pipeline | Software complete | cad.fill_region, cad.mesh_charts, cad.chart_surfaces | Seams match in position and tangent, not in curvature; class-A approval; tests with real scans |
| C16 | Enterprise design collaboration | Software complete | cad.three_way_merge | Security review, load test and connection to a commercial PLM system |
| M01 | Rest-stock machining | Software complete | cam.rest_machining | Three-axis height maps only; undercut stock needs the older octree tool |
| M02 | Feed optimization | Software complete | cam.force_calibration, cam.feed_schedule | Force measurements on the customer's machine, tool and material |
| M03 | NC acceleration and cycle timing | Software complete | cam.trajectory_planner | Comparison with the motion of a real controller |
| M04 | Machine digital twin collision verification | Software complete | cam.machine_twin, cam.mesh_to_bodies | Measured machine geometry and calibration; seeded collision trial on the machine |
| M05 | Scallop-controlled finishing | Software complete | cam.iso_scallop, cam.five_axis_surface | Measured surface of a test cut |
| M06 | Associative CAD/CAM update | Software complete | cam.feature_binding, cam.associative_update | Independent check on a set of real revisions |
| M07 | Expanded drilling cycles | Software complete | cam.controller_post, cam.spindle_transfer | Confirmation of every cycle on the real controller |
| M08 | 4/5-axis machining | Software complete | cam.five_axis_surface | Test cut with measured axis errors; collision with the machine needs its real geometry |
| M09 | Advanced roughing | Software complete | cam.adaptive_levels, cam.adaptive_clearing | Climb-only mode makes many lifts near walls; cutting trial |
| M10 | Turning and mill-turn | Software complete | cam.bore_profile, cam.turning_post, cam.turn_profile, cam.thread_program, cam.spindle_transfer | Tilted-spindle turning; confirmation on the real lathe control; cutting trial |
| M11 | EDM and wire EDM | Software complete | cam.kerf_calibration, cam.cutting_program | Test cuts on the machine: kerf and lag come only from those |
| M12 | Robot and hybrid manufacturing | Software complete | cam.robot_program, cam.robot_calibration, cam.deposition_plan | Robot vendor data, measured calibration poses and a welding trial |
| M13 | Additive manufacturing | Software complete | cam.build_orientation, cam.support_plan, cam.scan_vectors, cam.powder_window, cam.layer_distortion | Density cubes and printed calibration parts for every powder and machine |
| M14 | Nesting and sheet cutting | Software complete | cam.true_shape_nesting, cam.cutting_program | Best nesting is proved only when the sheet count equals the area bound |
| M15 | Probing and inspection | Software complete | cam.probing_cycle, cam.probing_result, cam.datum_alignment, cam.deviation_map, quality.position_tolerance | Probe and machine calibration with traceable artefacts |
| M16 | Postprocessor library | Software complete | cam.controller_post, cam.controller_decode | Every post kit must be confirmed on its real controller; no controller has checked the output |
| M17 | Tool and workholding libraries | Software complete | cam.tool_library, cam.tool_assembly, cam.setup_robustness | Vendor tool data must be imported; clamping test |
| M18 | Process automation and templates | Software complete | cam.workflow_template, cam.machine_observations | Connection to the customer's MES and machines |
| S01 | Independent engineering qualification | Outside work needed | quality.verification_plan, quality.test_cut_plan, quality.trial_result | Physical tests, independent software comparison and signed review by outside parties |
| S02 | Country-code automatic verification | Partly complete | quality.country_applicability, quality.country_basis, cad.frame_code_check, cad.steel_member_code_check, cad.concrete_beam_code_check, quality.iso_fit_limits | Steel equations run for 26 of 26 countries and concrete beams for 25; 3 steel and 10 concrete sets are unconfirmed; Israeli concrete, machine safety and all signed reviews are missing |
| S03 | AI advisory and optimization | Software complete | ai.governed_model, ai.drift_check | Real industry data sets and an independent evaluation |

## Solvers and integration

- All model code is part of this product, in the package `kernels`. Nothing else has to be installed beside the libraries in `requirements.txt`. `tests/test_independence.py` proves it on each run.
- 427 fixed structural, exchange and AI routes, including coupled contact, fracture, plasticity and national member checks.
- Nine native flow and flow-structure cases run through the same routes.
- `workbench/scalable_solvers.py`: algebraic multigrid, checkpoint and restart, worker threads, optional PyTorch device. The CUDA route is written but was not run, because no GPU was available.
- `workbench/coupled_physics.py`: transient heat with contact pressure and thermal stress; large-motion dynamics with energy balance.

## Run the tests

`python -m pytest -q tests` from the package folder.

## Steel and concrete equations by country

- **national**: equations of the country's own code, already in the solver.
- **adopted**: a source that was read says the country adopts this code.
- **same_form**: a source that was read gives the same equations under a national number.
- **written**: equations were read in published sources and written here.
- **unconfirmed**: written or chosen from general engineering knowledge; no source was read.

| Country | Steel standard | Equation set | Support | Concrete standard | Equation set | Support | Confirm with a local engineer |
|---|---|---|---|---|---|---|---|
| US | AISC 360 | AISC360 | national | ACI 318 | ACI318 | national | Steel: state amendments. Concrete: state amendments. |
| IN | IS 800:2007 | IS800 | national | IS 456:2000 | IS456 | national | Steel: amendments. Concrete: amendments. |
| UK | BS EN 1993-1-1 | EC3 | national | BS EN 1992-1-1 | EC2 | national | Steel: national annex values. Concrete: national annex values. |
| DE | DIN EN 1993-1-1 | EC3 | national | DIN EN 1992-1-1 | EC2 | national | Steel: national annex values. Concrete: national annex values. |
| FR | NF EN 1993-1-1 | EC3 | national | NF EN 1992-1-1 | EC2 | national | Steel: national annex values. Concrete: national annex values. |
| IT | UNI EN 1993-1-1 | EC3 | national | UNI EN 1992-1-1 | EC2 | national | Steel: national annex values. Concrete: national annex values. |
| ES | UNE EN 1993-1-1 | EC3 | national | UNE EN 1992-1-1 | EC2 | national | Steel: national annex values. Concrete: national annex values. |
| PT | NP EN 1993-1-1 | EC3 | national | NP EN 1992-1-1 | EC2 | national | Steel: national annex values. Concrete: national annex values. |
| SG | SS EN 1993-1-1 | EC3 | national | SS EN 1992-1-1 | EC2 | national | Steel: national annex values. Concrete: national annex values. |
| CA | CSA S16 | CSAS16 | national | CSA A23.3 | CSAA23 | national | Steel: provincial amendments. Concrete: provincial amendments. |
| AU | AS 4100 | AS4100 | national | AS 3600 | AS3600 | national | Steel: amendments. Concrete: amendments. |
| CN | GB 50017 | GB50017 | national | GB 50010 | GB50010 | national | Steel: local regulations. Concrete: local regulations. |
| MY | MS EN 1993-1-1 | EC3 | adopted | MS EN 1992-1-1 | EC2 | adopted | Steel: national annex values. Concrete: national annex values. |
| ID | SNI 1729:2020 | AISC360 | adopted | SNI 2847:2019 | ACI318 | unconfirmed | Steel: seismic rules in SNI 7860. Concrete: relation to the ACI 318 edition. |
| PK | Building Code of Pakistan 2021 | AISC360 | adopted | Building Code of Pakistan 2021 | ACI318 | adopted | Steel: edition named by the code. Concrete: edition named by the code. |
| AE | Dubai Building Code | AISC360 | adopted | Dubai Building Code | ACI318 | adopted | Steel: rules of the other emirates. Concrete: rules of the other emirates. |
| NZ | NZS 3404 | AS4100 | same_form | NZS 3101 | NZS3101 | unconfirmed | Steel: current NZS 3404 revision and member categories. Concrete: all clauses. |
| ZA | SANS 10162-1 | CSAS16 | same_form | SANS 10100-1 | BS8110 | unconfirmed | Steel: edition differences from CSA S16. Concrete: differences from BS 8110. |
| IR | INBC Part 10 | AISC360 | same_form | INBC Part 9 | ACI318 | unconfirmed | Steel: current edition and tension-field rules. Concrete: strength-factor format of the edition. |
| BR | ABNT NBR 8800 | NBR8800 | written | ABNT NBR 6118 | NBR6118 | unconfirmed | Steel: local-buckling rule of the 2024 edition. Concrete: all clauses. |
| TW | Steel structure limit-state design specification | TWLRFD | written | Concrete structure design code | ACI318 | unconfirmed | Steel: bending limits and welded box columns. Concrete: edition and relation to ACI 318. |
| RU | SP 16.13330 | SP16 | written | SP 63.13330 | SP63 | unconfirmed | Steel: lateral-buckling factor, eccentric compression tables, 2017 edition. Concrete: all clauses. |
| JP | AIJ allowable-stress steel standard | AIJ2005 | written | AIJ allowable-stress concrete standard | AIJRC | unconfirmed | Steel: Building Standard Law notifications and seismic route. Concrete: all clauses. |
| KR | KDS 14 31 | AISC360 | unconfirmed | KDS 14 20 | ACI318 | unconfirmed | Steel: all clauses. Concrete: strength-factor format of the edition. |
| MX | NTC Acero, Mexico City | NTCMX | unconfirmed | NTC Concreto, Mexico City | NTCCMX | unconfirmed | Steel: all clauses and the state rules. Concrete: all clauses and the state rules. |
| IL | SI 1225 part 1.1 | EC3 | unconfirmed | SI 466 | none | missing | Steel: adoption of EN 1993-1-1. Concrete: no equations are written; SI 466 has its own strength values. |

Japan uses allowable stresses. Load combinations for Japan need `limit_state: allowable` and `duration: long` or `short`.

## Upgrade, pipeline and selector

- **Core first.** The core model always runs, is always returned and is the default.
- **Selector** (`ai.model_selector`, `cam.plan_selector`): with permission it runs the registered upgraders and selects one only if its error or time is lower by a minimum gain (5 % unless changed), no other measure gets worse, and it passes the engineering check. Without independent evidence the core stays.
- **Pipeline** (`/api/upgrade/run`): the stricter path for release. It also needs signed limits, the review of all 26 countries and the approval of the customer.
- Registered upgraders: regression, ordinary differential equations, block analysis, stored engineering and flow models, machining plans. All other workflows run the core only.

## Models of the product

| Discipline | Models that run | Methods | Where the code is |
|---|---|---|---|
| Engineering | 23,896 | 89 | `kernels/engineering` |
| Biology | 23,351 | 320 | `kernels/biology` |
| Mathematics, statistics, operations research | 3,740 | 374 | `kernels/quantitative` |
| Fields on a grid | 969 | 221 | `kernels/engineering/field_models` |

A model is one method with one set of stored inputs. The number of methods is the honest measure of breadth. 38 further field models are descriptions without a solver and are refused with the reason.
3,500 of the engineering models are titled use cases that share 16 equation kernels; the title does not make them separate methods.

- `models.search`, `models.describe`, `models.run`: find a model, read its equation and tested range, run it. The core runs first. The upgrade is chosen only if it is closer to a measured value or has a smaller residual.
- `models.principles`: names the mechanics, heat, mathematics, statistics, operations research, biology or learning step that a task needs, and the steps it does not need.
- Biology models are for research and process design. They are not for medical decisions.

## Structure and resilience

- One route table, one gateway, one worker process for each heavy calculation. Limits: 45 s (110 s for six long routes), 3.5 GB (16 GB of address space for neural networks), 750 kB in, 12 MB out.
- A failed process start is retried up to three times. A numerical result is never repeated in silence.
- After three failures in a row, a route is paused for 15 s. All other routes go on. Wrong input does not count as a failure.
- Typed errors: the user gets 422 with the reason, a busy or failed solver gives 503 with a retry time, an unexpected fault gives 500 with a number and no details.
- New disciplines, routes and upgraders are added by registration. The engine is not changed.
- Optional parts (PyTorch, XGBoost, LightGBM, CatBoost, Transformers, MPI) are listed in `requirements-optional.txt`. Without them the route is refused with the name of the missing part.

## Corrections in 0.3.1 and 0.4.0

- Seven stored engineering methods used a lower value when two inputs did not fit together, for example more arrivals than a queue can serve. The result then belonged to other inputs. Such requests are now refused with the reason, and stored models show the inputs that are really used.
- The crack growth model mixed Pa and MPa. Its life was far too small.
- `reportlab` and `openpyxl` were missing in `requirements.txt`; PDF reports need them.

- `engineering.tolerance_stack` and `engineering.mrp` could not be used through the service, because lists and text keys were not converted. Both work now.
- Negative probe radius and negative limits are refused.

- Compression strength for AU, CA, CN and BS 5950 now ignores the part of a thin web beyond the code limit. Release 0.3.0 used the full area, which was too favourable for sections such as IPE 600.
- Fillet, chamfer and shell on named edges or faces are now built the same way by every workflow. In 0.3.0 some workflows ignored the names and used the default edges instead.
- **Roughing by levels and powder-bed supports on long parts.** Sections were cut with a plane whose width and length were swapped. In 0.3.0 the ends of a part longer than twice its width plus 10 mm were ignored, so a roughing path could cut into them. Do not use 0.3.0 roughing paths for such parts.
- The machine collision check now reports the real smallest distance. In 0.3.0 the required clearance had already been subtracted. The pass or fail decision was correct.
- Second-order amplification of the weak-axis moment now uses the weak-axis buckling load. Release 0.3.0 used the strong-axis load for both, which was too favourable for slender members with weak-axis bending.
