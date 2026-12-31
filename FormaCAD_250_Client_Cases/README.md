# FormaCAD: 250 client cases

- `index.csv`: one line for each case.
- `cases/`: one JSON file for each case with brief, workflow runs, checks, changes and results.
- `scripts/`: the programs that made the cases. To run them again: `FORMA_ROOT=<folder of FormaCAD> python run_cases.py cad result.jsonl 1 250`.

249 of 250 briefs were met. 1,007 of 1,008 checks passed.

**All clients are invented.** The cases test the design workflows of version 0.6.0-dev. They are not proof for a real part or machine.
