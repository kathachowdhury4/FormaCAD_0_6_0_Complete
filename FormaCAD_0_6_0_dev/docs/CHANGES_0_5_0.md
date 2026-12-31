# Changes in 0.5.0-dev (23 December 2026)

## New
- Interactive 3D screen: selection of faces and edges by name, drag arrows, sketches on faces, section, measuring, undo and redo.
- Service `POST /api/scene`: triangles, edges and sketch planes with lasting names.
- Steps `push_pull`, sketches with several outlines (`profile`), and sketch planes at any angle or tied to a face.
- Programs with several tools: `POST /api/program`, `/api/program/verify` and `/api/program/propose`.
- Material check that is separate from the path planner: gouges, rest, holder contact, cutting length and rapid moves through material.
- Surface finishing with exact contact of ball and flat tools on triangles, edges and corners.
- Comparison with independent open programs (`tests/test_independent_programs.py`).
- One start file that installs, starts and opens the screen.

## Corrected
- Solids built with names now have the same volume check as other solids.
- Five-axis programs with a feed such as 266.667 mm/min were held back by mistake, because the read-back check was too strict for the feed.
- Five-axis planning on open faces is much faster.

## Code
- One version number for the whole product; the solver library showed an older internal number.
- All Python files have one readable format. The syntax trees before and after were equal. Unused code was removed.

## Still open
- No program has run on a real machine. No outside review and no certificate.
- The interactive screen was tested in Chrome on Linux with software drawing.
