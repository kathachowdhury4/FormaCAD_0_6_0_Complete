# Changes in FormaCAM, round 6

- Plan of a whole part: recognition, setups, tools, order and cutting data, with an exact proof over all setups.
- Feed, speed and tool from force, power, bending, chatter and tool life, with a learned search beside the table values.
- Turning screen with facing, roughing, finishing, grooves, threads, drilling and parting.
- Setups by a clicked face, rotary axes and guided five-axis finishing.
- Machines with three, four and five axes: travel, contacts, and time with acceleration and jerk.
- Controller settings with live text, and programs that are read back and compared with the plan.
- Learned helpers with their error on unseen data. See the guide.
- Digital twin that reads values from JSON, MTConnect or CSV.
- New package: `manifold3d` (Apache 2.0) for exact solids.

Corrected:
- Faces of a turned part kept a wrong outward direction in rare cases (`identity.py`).
- A shared cache could mix two parts in adaptive clearing. It was removed.
