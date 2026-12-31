# FormaCAD: first steps

## Start
Install Python 3.11 or newer. Then run `start.bat` (Windows) or `sh start.sh` (Linux, macOS). The first start installs the libraries and takes a few minutes. The screen opens in your browser. Everything runs on your computer.

## Look around
| Action | How |
|---|---|
| Turn | drag with the left button |
| Shift | drag with the right button |
| Zoom | wheel, towards the pointer |
| Show everything | F |
| Standard views | 0 to 6, or click the cube |
| Cut the model open | Section, in the bar at the top left |

## Build a part in five minutes
1. **Sketch** (S), then drag a rectangle. Type the exact width and height on the right. Press **Finish sketch**.
2. Click the top face and drag the orange arrow to change the height. Hold Alt for free steps.
3. Press **Hole** (H) and click a face. Type the diameter under **Change sketch**.
4. Click an edge, hold Shift for more edges, and press **Round**.
5. Press **Measure** (M) and click two faces.
6. Press **Save**, or **Export** for STEP, STL, IGES or a picture.

## Change a part
- Every step is in the list on the left. Click it to change its values, or switch it off with the eye.
- A sketch on a face follows that face when the part changes.
- A field can hold a formula: add a name under **Values**, then type for example `=width/2`.
- Ctrl+Z goes back, Ctrl+Y goes forward.
- When a value does not work, the message names the step. The last good model stays on the screen.

## Describe a part in words
Press **Describe** and type, for example: *plate 100 x 60 x 8 with four 6 mm holes 10 mm from the edges and 3 mm rounded corners*. Fixed rules turn the words into steps with named values. The panel lists what was understood and, in red, what was not.

## Turned, swept and joined bodies
In a sketch, choose under **Make a body**: pull straight, turn about a line, follow a path, or join outlines. **Pattern** repeats a step in a row, a grid, a circle or as a mirror image.

## Assembly
1. Open the page **Assembly**. Place this part, a file or a saved project. The first part is fixed.
2. Press **Mate** (M), click a face of one part and a face of the other, and choose how they fit. Or press **Propose mates**.
3. Drag a part. It moves only as its mates allow. Parts that run into each other turn red. **Stop at contact** holds the part in front of the contact.
4. **Pull apart** shows the parts beside each other. **List** counts and weighs them.

## Drawing
Open the page **Drawing**. Front, top, side and 3D view, overall sizes and holes are there at once. Press **Dimension** (D), click one or two edges, and click where the text goes. The dimension follows the part. Add sections, datums, tolerances and notes. **PDF** and **DXF** have the true scale.

## Sheet metal
Open the page **Sheet metal** and press **New sheet**. Click an edge and press **Flange**. The flat pattern below shows the cutting length, the bend lines and the bend table.

## Strength and heat
1. Open the page **Strength and heat**. Click a face, then choose **Fixed**, **Force**, **Temperature** or another entry.
2. Press **Run**. The colours show stress, movement, safety factor or temperature. Move the pointer over the part to read values.
3. Read *How exact is it?* A second, finer mesh shows the error that is left.
4. **Improve** searches for better sizes. **Estimate** learns from solver runs and answers at once while you move a slider; the solver decides on Run.

## Learned helpers
**Find**, **Propose mates**, **Estimate** and **Improve** use small models. They learned only from parts and runs made by this program. Each panel shows its error on parts it has not seen, beside the error of a simple rule. A learned model is used only where it is clearly better. Its answers are proposals.

## Good to know
- The other pages (**Advanced workflows**, **Scientific solvers**, **Model upgrader**) use forms.
- The program supports an engineer and does not replace one. It holds no certificate.
