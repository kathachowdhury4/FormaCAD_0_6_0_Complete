/* Strength page: pure functions, then real mouse work in a browser with the real solver. */
import test from "node:test";
import assert from "node:assert/strict";
import * as R from "./src/studio/result.js";
import {session,near} from "./testkit.mjs";
test("strength functions: case, colours, sizes",()=>{
  let q=R.add(R.EMPTY,"force",["B/x+"]);assert.equal(q.id,"Force 1");assert.equal(R.missing(q.study),"Add a support.");q=R.add(q.study,"fixed",["B/x-"]);assert.equal(R.missing(q.study),"");
  const c=R.caseOf({features:[]},R.change(q.study,"Force 1",{force_n:[0,3,4]}));assert.deepEqual(c.loads,[{kind:"force",faces:["B/x+"],force_n:[0,3,4]}]);assert.equal(R.words(R.change(q.study,"Force 1",{force_n:[0,3,4]}).loads[0]),"5 N");
  assert.deepEqual(R.SCALES.safety(.9),[190,30,45]);assert.deepEqual(R.SCALES.safety(.2),[80,165,125]);assert.deepEqual(R.sizesOf({parameters:{h:4},features:[{id:"B",shape:{width:9,depth:{$expr:"h"}}}]}).map(s=>[s.path,s.value]),[["parameters.h",4],["features.0.shape.width",9]]);
});
const BEAM={name:"Beam",features:[{id:"B",op:"base",shape:{type:"box",width:100,depth:20,height:10}},{id:"H",op:"cut",shape:{type:"cylinder",radius:4,height:10,at:[50,10,0]}}]};
test("strength on the screen: pick faces, run, colours, probe, animation, heat",{timeout:280000},()=>session("cad",8855,async s=>{
  const {p}=s,load=async d=>{await p.getByRole("tab",{name:"Part",exact:true}).click();await p.getByRole("tab",{name:"Text"}).click();await p.getByLabel("Project text").fill(JSON.stringify(d));await s.button("Use this text");await s.calm()},pick=async(face,o)=>{const c=await p.evaluate(n=>{const f=window.formaStage.model.data.faces.find(q=>q.name===n);return f.center},face);await s.click(c,o)},idle=()=>p.waitForFunction(()=>!/Meshing/.test(document.querySelector(".hint-bar").textContent),null,{timeout:200000});
  await load(BEAM);await p.getByRole("tab",{name:"Strength and heat"}).click();await p.waitForFunction(()=>window.formaStage?.model&&window.formaStage.setResult);await p.waitForTimeout(400);
  await p.keyboard.press("5");await p.waitForTimeout(500);await pick("B/x-");await s.button("Fixed");await p.keyboard.press("0");await p.waitForTimeout(500);await pick("B/x+");await s.button("Force");await s.field("Force Z",-500);await p.waitForTimeout(300);await s.shot("strength_setup");
  await s.button("Run");await idle();assert.equal(await p.locator(".stage .fault").count(),0);await p.waitForSelector(".field-bar");
  // hand calculation: bending of the end, 4 F l^3 / (E b h^3) plus a little for the hole
  const down=4*500*100**3/(210000*20*10**3),fact=k=>p.evaluate(n=>parseFloat([...document.querySelectorAll(".right dt")].find(d=>d.textContent===n).nextElementSibling.textContent.replace(/,/g,"")),k),move=await fact("Largest movement");assert.ok(move>down&&move<down*1.07,`${move} against ${down}`);
  await p.waitForTimeout(400);await s.shot("strength_stress");assert.ok(await p.evaluate(()=>!window.formaStage.root.visible&&window.formaStage.result.factor>1));
  const spot=await s.at([15,10,10.5]);await p.mouse.move(...spot);await p.waitForTimeout(150);assert.match(await p.locator(".stage-note").last().textContent(),/MPa$/);
  await p.getByRole("toolbar",{name:"Result"}).getByRole("button",{name:"Safety factor"}).click();await p.waitForTimeout(300);await s.shot("strength_safety");await p.getByRole("toolbar",{name:"Result"}).getByRole("button",{name:"Movement",exact:true}).click();await s.button("Animate",{exact:false});await p.waitForTimeout(500);const a=await p.evaluate(()=>window.formaStage.result.factor);await p.waitForTimeout(400);assert.notEqual(await p.evaluate(()=>window.formaStage.result.factor),a);await p.getByRole("button",{name:"Stop"}).click();await s.shot("strength_movement");
  assert.equal(await p.locator(".pipeline li").count(),7);assert.equal(await p.locator(".mesh tbody tr").count(),3);
  // heat: warm end, air on the top
  await p.getByRole("button",{name:/^Force 1/}).click();await s.button("Remove");await p.getByRole("button",{name:/^Fixed 1/}).click();await s.button("Remove");await p.keyboard.press("5");await p.waitForTimeout(500);await pick("B/x-");await s.button("Temperature");await p.keyboard.press("0");await p.waitForTimeout(500);await pick("B/z+");await p.keyboard.press("Escape");await s.click([20,10,10]);await s.button("Cooling by air");await s.field("Heat transfer",400);await s.button("Run");await idle();await p.waitForTimeout(500);assert.equal(await fact("Highest temperature"),80);assert.ok(await fact("Lowest temperature")>20);await s.shot("strength_heat");
}));
test("search for better sizes on the strength page",{timeout:280000},()=>session("cad",8856,async s=>{
  const {p}=s;await p.getByRole("tab",{name:"Text"}).click();await p.getByLabel("Project text").fill(JSON.stringify({name:"Bar",features:[{id:"B",op:"base",shape:{type:"box",width:60,depth:15,height:12}}],study:{material:"steel_s235",supports:[{id:"Fixed 1",kind:"fixed",faces:["B/x-"]}],loads:[{id:"Force 1",kind:"force",faces:["B/x+"],force_n:[0,0,-600]}],heat:[],mesh:"coarse",check:false}}));await s.button("Use this text");await s.calm();
  await p.getByRole("tab",{name:"Strength and heat"}).click();await p.waitForFunction(()=>window.formaStage?.model&&window.formaStage.setResult);await s.button("Improve");await p.locator(".right").getByLabel("Size").selectOption("features.0.shape.height");await s.field("Highest stress allowed",150);await s.field("Number of calculations",9);await s.button("Search");await p.locator(".right .verdict").waitFor({timeout:200000});await s.shot("strength_search");
  assert.match(await p.locator(".right .verdict").textContent(),/Better design found/);await s.button("Use this design");await p.waitForTimeout(400);const h=await p.evaluate(()=>window.formaStage.model.data.properties.dimensions_mm[2]);assert.ok(h<12&&h>8,`height ${h}`);// by hand: 6 F l / (b h^2) = 150 MPa at h = 9.8 mm
}));
