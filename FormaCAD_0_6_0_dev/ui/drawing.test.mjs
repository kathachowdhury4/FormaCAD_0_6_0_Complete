/* Drawing page: pure functions, then real mouse work in a browser against the running service. */
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import * as D from "./src/studio/drawing.js";
import {session,near} from "./testkit.mjs";
test("drawing functions: nearest anchor, direction, removing",()=>{
  const v={id:"top",at:[10,10],box:[0,0,20,20],anchors:[{kind:"line",a:[0,0],b:[20,0],ref:1},{kind:"point",p:[20,0],ref:2},{kind:"circle",p:[10,10],r:5,ref:3}]};
  assert.equal(D.anchorAt([v],[19.5,.2],1).anchor.ref,2);assert.equal(D.anchorAt([v],[10,.4],1).anchor.ref,1);assert.equal(D.anchorAt([v],[10,15.3],1).anchor.ref,3);assert.equal(D.anchorAt([v],[10,8],1),null);
  assert.equal(D.wayFor([0,0],[30,20],[15,40]),"h");assert.equal(D.wayFor([0,0],[30,20],[50,10]),"v");assert.equal(D.wayFor([0,0],[30,20],[15,9]),"along");
  let d=D.dimension({views:[]},[{view:v,anchor:v.anchors[0]}],[12,-8]);assert.deepEqual(d.dimensions[0],{id:"1",view:"top",on:[1],place:[2,-18],half:[10,10]});d=D.removeMark(D.removeMark(d,"dim:1"),"auto:width");assert.deepEqual([d.dimensions.length,d.without],[0,["auto:width"]]);
});
test("drawing on the screen: views, section, dimensions by clicking, tolerance, files",{timeout:200000},()=>session("cad",8853,async s=>{
  const {p}=s,calm=async()=>{await p.waitForTimeout(250);await p.waitForFunction(()=>!/Drawing the/.test(document.querySelector(".hint-bar").textContent),null,{timeout:90000});await p.waitForTimeout(150)};
  await p.getByLabel("Example").selectOption("2");await p.waitForTimeout(500);await s.calm();await p.getByRole("tab",{name:"Drawing"}).click();await p.waitForSelector(".sheet-paper");await calm();await p.waitForSelector("[data-mark]",{timeout:60000});await s.shot("drawing");
  const paper=async q=>p.evaluate(q=>{const m=document.querySelector(".paper svg g").getScreenCTM(),r=new DOMPoint(...q).matrixTransform(m);return [r.x,r.y]},q),click=async q=>{await p.mouse.move(...await paper(q));await p.waitForTimeout(40);await p.mouse.click(...await paper(q));await p.waitForTimeout(80)};
  const views=()=>p.evaluate(()=>window.formaDrawing.views),values=()=>p.evaluate(()=>window.formaDrawing.values);
  const value=async id=>{await p.waitForFunction(k=>window.formaDrawing.values.some(v=>v.id===k),id,{timeout:20000}).catch(async()=>{await s.shot("drawing_missing");throw new Error(`${id} is missing`)});await calm();return (await values()).find(v=>v.id===id)};
  // diameter of a hole: click the circle, then the place of the text
  let top=(await views()).find(v=>v.id==="top");const c=top.anchors.find(a=>a.kind==="circle"&&a.full);assert.ok(c);await p.keyboard.press("d");await click([c.p[0]-c.r*Math.SQRT1_2,c.p[1]-c.r*Math.SQRT1_2]);await click([c.p[0]-c.r-12,top.box[1]-14]);await calm();let dim=await value("dim:1");near(dim.value,2*c.r/top.scale,1e-3);assert.match(dim.text,/^Ø/);
  await p.locator(".right").getByLabel("Tolerance").selectOption("plus_minus");await calm();assert.match((await values()).find(v=>v.id==="dim:1").text,/±0.1$/);
  // distance between two corners of the front view
  await p.keyboard.press("d");const front=(await views()).find(v=>v.id==="front"),[x0,y0,x1,y1]=front.box;await click([x0,y0]);await click([x1,y1]);await click([(x0+x1)/2,y1+12]);await calm();dim=await value("dim:2");near(dim.value,(x1-x0)/front.scale,1e-3);await s.shot("drawing_dimension");
  // section view, then drag it
  await p.keyboard.press("Escape");await p.getByLabel("Add a view").selectOption("section");await calm();const cut=(await views()).find(v=>v.kind==="section");assert.ok(cut);await s.shot("drawing_section");
  const from=await paper([(cut.box[0]+cut.box[2])/2,(cut.box[1]+cut.box[3])/2]),to=[from[0]+30,from[1]+20];await p.mouse.move(...from);await p.mouse.down();await p.mouse.move(from[0]+10,from[1]+8);await p.mouse.move(...to);await p.mouse.up();await calm();const moved=(await views()).find(v=>v.kind==="section");assert.ok(moved.at[0]>cut.at[0]&&moved.at[1]<cut.at[1]);
  // datum and tolerance frame
  const f=(await views()).find(v=>v.id==="front").box;await s.button("Datum");await click([(f[0]+f[2])/2+8,f[1]]);await click([(f[0]+f[2])/2+18,f[1]-20]);await calm();await s.button("Tolerance");await p.locator(".right").getByLabel("Datums").fill("A");await p.locator(".right").getByLabel("Datums").press("Enter");top=(await views()).find(v=>v.id==="top");const h=top.anchors.find(a=>a.kind==="circle"&&a.full);await click([h.p[0]+h.r,h.p[1]]);await click([top.box[2]+16,top.box[1]-8]);await calm();await s.shot("drawing_tolerance");assert.equal(await p.locator(".fault").count(),0,await p.locator(".fault").textContent({timeout:500}).catch(()=>""));
  await p.keyboard.press("Escape");await p.getByRole("tab",{name:"Title block"}).click();await p.getByLabel("Number").fill("F-0042");await p.getByLabel("Number").press("Enter");await calm();assert.match(await p.locator(".paper svg").textContent(),/F-0042/);
  const [pdf]=await Promise.all([p.waitForEvent("download"),s.button("PDF")]);assert.match(readFileSync(await pdf.path(),"latin1").slice(0,8),/%PDF/);assert.equal(pdf.suggestedFilename(),"F-0042.pdf");const [dxf]=await Promise.all([p.waitForEvent("download"),s.button("DXF")]);assert.match(readFileSync(await dxf.path(),"utf8"),/DIMENSION/);
  await p.getByLabel("Hole table").check();await calm();await s.shot("drawing_table");assert.equal(await p.locator(".pipeline li").count(),7);
}));
