/* Sheet-metal page: pure functions, then real mouse work in a browser against the running service. */
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import * as S from "./src/studio/sheet.js";
import {session,near} from "./testkit.mjs";
test("sheet functions: names, flanges, cut-outs",()=>{
  assert.equal(S.panelOf("Sheet1/Flange1-top"),"Flange1");assert.equal(S.panelOf("Sheet1/base-bend-inside"),"base");assert.equal(S.panelOf("Sheet1/hole"),null);
  let q=S.addFlange(S.START,{on:"base",edge:1},20);q=S.addFlange(q.shape,{on:q.id,edge:2},10);let c=S.addCutout(q.shape,{id:"Flange2",outline:[[0,0],[40,0],[40,20],[0,20]]},true);assert.deepEqual(c.shape.cutouts[0].center,[20,10]);
  const left=S.removeFlange(c.shape,"Flange1");assert.deepEqual([left.flanges,left.cutouts],[[],[]]);assert.deepEqual(S.boxOf(S.box(5,6,10,4)),{x:5,y:6,w:10,h:4});
});
test("sheet metal on the screen: base, flanges, cut-out, flat length, file",{timeout:200000},()=>session("cad",8854,async s=>{
  const {p}=s,calm=async()=>{await p.waitForTimeout(250);await p.waitForFunction(()=>!/Folding/.test(document.querySelector(".hint-bar").textContent)&&window.formaStage.model,null,{timeout:60000});await p.waitForTimeout(200)},flat=()=>p.evaluate(()=>[...document.querySelectorAll(".right dt")].find(d=>d.textContent==="Flat size").nextElementSibling.textContent.replace(/,/g,""));
  await p.getByRole("tab",{name:"Sheet metal"}).click();await p.locator(".right").getByRole("button",{name:"New sheet"}).click();await calm();assert.match(await flat(),/^120 × 80 mm/);
  // click the right edge of the base and fold a flange
  await s.click([120,40,1]);await s.button("Fold a flange");await calm();await s.field("Length",35);await calm();await s.shot("sheet_flange");await p.keyboard.press("Escape");const one=Math.PI/2*(2+.44*2);near(parseFloat(await flat()),120+35+one,1e-4);
  // a second one on the free end of the first, then change it with the arrow
  await s.click([124,40,39]);await s.button("Fold a flange");await calm();const tip=await s.arrow("height"),a=await s.at([124,40,39]),b=await s.at([114,40,39]);await p.mouse.move(...tip);await p.mouse.down();for(let k=1;k<=6;k++)await p.mouse.move(tip[0]+(b[0]-a[0])*k/6,tip[1]+(b[1]-a[1])*k/6);await p.mouse.up();await calm();const len=parseFloat(await p.locator(".right").getByLabel("Length").inputValue());assert.ok(len>25&&len<35,`length ${len}`);
  await p.keyboard.press("Escape");near(parseFloat(await flat()),120+35+len+2*one,1e-4);
  // left flange downwards with free ends, and a cut-out in the base
  await p.keyboard.press("0");await p.waitForTimeout(500);await s.click([60,0,1]);await s.button("Fold a flange");await calm();await p.locator(".right").getByRole("button",{name:"Down"}).click();await calm();await s.field("Free at start",15);await calm();await s.field("Free at end",15);await calm();
  await p.keyboard.press("Escape");await s.click([60,60,2]);await s.button("Round cut-out");await calm();await s.field("Diameter",24);await calm();await s.shot("sheet_tray");
  await p.keyboard.press("Escape");await p.getByRole("tab",{name:"Bend table"}).click();assert.equal(await p.locator(".bends tbody tr").count(),3);await s.shot("sheet_table");const [dxf]=await Promise.all([p.waitForEvent("download"),s.button("Flat DXF")]);assert.match(readFileSync(await dxf.path(),"utf8"),/BEND_DOWN/);
  // the folded part is an ordinary part on the other pages
  await p.getByRole("tab",{name:"Part",exact:true}).click();await p.waitForFunction(()=>window.formaStage?.model);await s.calm();assert.ok(await s.volume()>120*80*2);
}));
