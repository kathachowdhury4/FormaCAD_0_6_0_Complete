# Design screen: changes after version 0.5.1

* **Assembly page.** Parts from this project, files or saved projects; mates by clicking faces or edges; dragging inside the
  remaining freedom; contact check while moving and exact check at rest; pulled-apart view; parts list; STEP file. Equal
  parts are drawn as instances. Modules `mates`, `collision`, `assembly_studio`, `part_store`.
* **Drawing page.** Views with hidden lines, sections with hatching, automatic and own dimensions that hold on to edges,
  ISO 286 fits, datums, tolerance frames, hole table, title block, parts list, PDF and DXF at true scale. Modules
  `drawing_views`, `drawing_marks`, `drawing_studio`, `drawing_export`, `hole_list`.
* **Sheet-metal page.** Flanges, bends with K factor or DIN 6935, relief notches, cut-outs, flat pattern, bend table, DXF.
  Module `sheet_metal`.
* **Strength and heat page.** Tetrahedral mesh of any part, quadratic elements, supports, loads, heat, colours, probe,
  animation, mesh check, size search. Modules `part_mesh`, `quadratic_solid`, `part_strength`, `part_search`.
* **Part from words** by fixed rules. Module `part_words`.
* **Turned, swept and lofted sketches; circular and mirrored patterns.** Module `surface_shapes`.
* **Learned helpers** with a core model beside each one and errors on unseen parts. Modules `quick_estimate`,
  `learned_shapes`, `face_numbers`, `forest`; training with `python -m workbench.train_shapes`.
* **Helper process with a time limit** for heavy work. Module `heavy`.
