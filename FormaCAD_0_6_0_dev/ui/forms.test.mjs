/* Part from words, turned, swept and lofted sketches, patterns: pure functions and real work on the screen. */
import test from "node:test";
import assert from "node:assert/strict";
import * as F from "./src/studio/forms.js";
import {session,near} from "./testkit.mjs";
const box={points:[[10,0],[20,0],[20,5],[10,5]]};
test("form functions: shapes go to the project and back",()=>{
  const k={loops:[box],mode:"add",ref:{face:"B/z+"},...F.start("turn",{loops:[box]})};assert.deepEqual(F.shapeOf(k).axis,{at:[10,0],way:[0,1]});assert.equal(F.lacks({...k,turn:{...k.turn,at:12}}),"The line must not cross the shape.");
  for(const mode of ["add","cut"])for(const form of ["turn","path","loft"]){const q={loops:[box],mode,ref:{},...F.start(form,{loops:[box]})},s=F.shapeOf(q),b={...q,...F.formOf(s,mode)};if(form==="loft")assert.deepEqual(F.shapeOf(b).sections[0].height,s.sections[0].height);else assert.deepEqual(F.shapeOf(b),s)}
  assert.deepEqual(F.sectionLoop(box,{kind:"scaled",scale:.5,dx:1,dy:0}).points[0],[13.5,1.25]);assert.equal(F.layoutOf({count:3,pitch:[1,0,0]},"circular",[60,40,20]).pitch,undefined);
});
test("words, turned and lofted bodies and patterns on the screen",{timeout:200000},()=>session("cad",8857,async s=>{
  const {p}=s;await s.button("Describe");await p.getByRole("textbox",{name:"Description"}).fill("plate 100 x 60 x 8 with four 6 mm holes 10 mm from the edges, 3 mm rounded corners and a hologram");await s.button("Make the steps");await p.locator(".said li").nth(2).waitFor();await s.calm();
  near(await s.volume(),48000-4*Math.PI*9*8-(4-Math.PI)*9*8,1e-6);assert.match(await p.locator(".right .warn").textContent(),/hologram/);assert.equal(await p.locator(".steps li").count(),3);await s.shot("words");
  // a named value changes the whole part
  await p.getByRole("tab",{name:"Values"}).click();await p.locator(".left").getByRole("textbox",{name:"width"}).fill("130");await p.locator(".left").getByRole("textbox",{name:"width"}).press("Enter");await s.calm();assert.equal(await p.evaluate(()=>window.formaStage.model.data.properties.dimensions_mm[0]),130);await p.getByRole("tab",{name:"Steps"}).click();
  // loft on the top face: circle that becomes narrower
  await s.button("Close description");await s.click([65,30,8]);await s.button("Sketch here");await p.waitForTimeout(700);await p.getByRole("toolbar",{name:"Sketch tools"}).getByRole("button",{name:"Circle"}).click();await s.drag([65,30,8],[80,30,8]);await s.field("Diameter",30);const full=await s.volume();
  await p.locator(".right").getByRole("button",{name:"Add material"}).click();await p.locator(".right").getByLabel("Make a body").selectOption("loft");await p.locator(".right").getByLabel("Height").first().fill("20");await p.locator(".right").getByLabel("Height").first().press("Enter");await p.waitForTimeout(200);await s.shot("loft_sketch");await s.button("Finish sketch");await s.calm();near(await s.volume(),full+Math.PI*20/3*(225+56.25+112.5),1e-5);await s.shot("loft");
  // change it to a turned groove? no: open it again and see the same settings
  await s.button("Change sketch");await p.waitForTimeout(700);assert.equal(await p.locator(".right").getByLabel("Make a body").inputValue(),"loft");await p.locator(".right").getByRole("button",{name:"Cancel"}).click();await s.calm();
}));
test("turned body, pipe and circular pattern on the screen",{timeout:200000},()=>session("cad",8858,async s=>{
  const {p}=s,text=async d=>{await p.getByRole("tab",{name:"Text"}).click();await p.getByLabel("Project text").fill(JSON.stringify(d));await s.button("Use this text");await p.getByRole("tab",{name:"Steps"}).click()};
  await text({name:"Empty",features:[]});await p.waitForTimeout(300);await s.button("Sketch");await p.waitForTimeout(700);await s.drag([20,0,0],[50,30,0]);await s.field("Width",10);await p.locator(".right .pair").getByLabel("Height").fill("25");await p.locator(".right .pair").getByLabel("Height").press("Enter");const b=await p.evaluate(()=>Object.fromEntries([...document.querySelectorAll(".right .pair label")].map(l=>[l.querySelector("span").textContent,Number(l.querySelector("input")?.value)])));
  await p.locator(".right").getByLabel("Make a body").selectOption("turn");await s.field("Place of the line",0);await p.waitForTimeout(200);await s.shot("turn_sketch");await s.button("Finish sketch");await s.calm();near(await s.volume(),250*2*Math.PI*(b.Left+5),1e-5);await s.shot("turn");
  // flange with a circle of holes: pattern of one hole about the axis
  await text({name:"Flange",features:[{id:"Disc",op:"base",shape:{type:"cylinder",radius:50,height:10}},{id:"Hole1",op:"cut",shape:{type:"cylinder",radius:4,height:10,at:[38,0,0]}},{id:"Pipe1",op:"add",shape:{type:"swept",plane:{face:"Disc/z+"},loops:[{center:[0,0],radius:15},{center:[0,0],radius:11}],path:[[0,0,0],[0,0,40],[40,0,90]],smooth:true}}]});await s.calm();
  assert.equal(await p.locator(".stage .fault").count(),0,await p.locator(".stage .fault").textContent({timeout:300}).catch(()=>""));const v=await s.volume();await s.button(/^Hole1/);await s.button("Pattern");await s.calm();await p.locator(".right").getByLabel("Layout").selectOption("circular");await p.waitForTimeout(150);await p.locator(".right").getByLabel("Centre X").fill("0");await p.locator(".right").getByLabel("Centre X").press("Enter");await p.locator(".right").getByLabel("Centre Y").fill("0");await p.locator(".right").getByLabel("Centre Y").press("Enter");await s.field("Count",8);await s.calm();near(await s.volume(),v-7*Math.PI*16*10,1e-5);await s.shot("pattern");
}));
