# Version 0.5.1-dev

* **Upgrades only for flow, engineering and biology models.** Models of mathematics, statistics, operations
  research and pure physics always run as the core model. 210 examples of mathematics and statistics and 5,815
  records of the engineering library had an upgrade before; they are locked now. The rule is in
  `kernels/fixed_models.py`. Two general routes left the upgrade pipeline: the equation solver and the regression.
* **One pipeline for every calculation.** Each workflow passes seven steps: input, core, rule for exact models,
  upgrade, evidence, selector, release state. The screen shows the steps. Where no upgrade exists, the pipeline
  says so. Module `workbench/model_pipeline.py`, service `/api/pipeline`.
* **Upgrades of the flow solvers.** They were missing in 0.5.0. Of 517 flow solvers, 403 have one now: an added
  physical effect (218) or the limit of a finer grid (185). For 114 closed laws and numerical parts none exists.
* **Model choice on the 3D screen.** The button "Models" compares the core with the upgrade of a stored model and
  names the reason for the choice. On the machining screen it also compares the program with faster programs.
  The core stays the default. Another program is used only with permission, inside the depth limit, after the same
  material check, and if it saves at least 5 % of the time.
