# Changes in 0.6.0

## Design (CAD)
- Assemblies: insert parts, five kinds of mates by clicking, drag inside the free motion, contact check, pull apart, parts list, STEP
- Drawings: hidden lines, sections, dimensions that follow the part, ISO 286 fits, datums and tolerance frames, hole table, title block, PDF and DXF at true scale
- Sheet metal: flanges, K factor or DIN 6935, relief notches, cut-outs, flat pattern, bend table, DXF
- Strength and heat on the real part shape: own mesher, quadratic elements, colours, probe, animation, second finer mesh with the error that is left, design search
- Part from a description in plain words; turned, swept and lofted bodies; row, grid, circle and mirror patterns
- Learned helpers: quick estimate of stress and movement, feature recognition, similar parts, proposals for mates

## Machining (CAM)
- Plan of a whole part from its shape: setups, tools, operations, and an exact proof against the part
- Feed, speed and tool with force, power, chatter, tool life and cost; ranked roughing choices; the shop's own values from its stored jobs
- Turning: facing, roughing, finishing, grooving, threading, drilling, boring, parting, exact section check, lathe programs
- Indexed setups from a clicked face, guided five-axis finishing, reachable directions
- Machine with axes, travel, contacts, acceleration and jerk; controller editor with live preview and read-back of the program
- Machine twin: readings by push, by one MTConnect document or by file, laid on the plan, with warnings; read only

## Rules that did not change
- The core model is the default. An upgrade is used only when it is measurably better.
- Maths, statistics, operations research and pure physics are never upgraded.
- Every workflow passes the seven steps, and the selector states its reason.
- A learned model is advice; the solver or a person decides.

## Known limits
- Design: no sub-assemblies, no hardware library, one drawing sheet per project, strength is linear and one part at a time.
- Machining: no driven tools on the lathe, no machine library, no macros in the programs.
- The machine twin has never been connected to a real machine.
