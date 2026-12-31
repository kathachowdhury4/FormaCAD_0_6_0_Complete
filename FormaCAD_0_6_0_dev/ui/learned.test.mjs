/* Learned helpers on the screen: quick estimate, features, similar parts, proposed mates. */
import test from "node:test";
import assert from "node:assert/strict";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {writeFileSync} from "node:fs";
import {session,near} from "./testkit.mjs";
const text=async(s,d)=>{const {p}=s;await p.getByRole("tab",{name:"Text"}).click();await p.getByLabel("Project text").fill(JSON.stringify(d));await s.button("Use this text");await p.getByRole("tab",{name:"Steps"}).click();await s.calm()};
test("quick estimate follows the slider and warns outside of its runs",{timeout:280000},()=>session("cad",8859,async s=>{
  const {p}=s;await text(s,{name:"Bar",parameters:{h:12},features:[{id:"B",op:"base",shape:{type:"box",width:60,depth:15,height:{$expr:"h"}}}],study:{material:"steel_s235",supports:[{id:"Fixed 1",kind:"fixed",faces:["B/x-"]}],loads:[{id:"Force 1",kind:"force",faces:["B/x+"],force_n:[0,0,-600]}],heat:[],mesh:"coarse",check:false}});
  await p.getByRole("tab",{name:"Strength and heat"}).click();await p.waitForFunction(()=>window.formaStage?.model&&window.formaStage.setResult);await s.button("Estimate");await s.field("Number of runs",12);await s.button("Learn");await p.locator(".guess").first().waitFor({timeout:200000});
  const move=()=>p.evaluate(()=>parseFloat([...document.querySelectorAll(".guess")][1].querySelector("b").textContent)),slide=async v=>{await p.locator(".size input").evaluate((e,v)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(e,v);e.dispatchEvent(new Event("input",{bubbles:true}))},v);await p.waitForTimeout(500)};
  await slide(10);near(await move(),4*600*60**3/(210000*15*1000),.06);await s.shot("estimate");assert.equal(await p.locator(".right .warn").count(),0,await p.locator(".right .warn").first().textContent({timeout:300}).catch(()=>""));await slide(21);assert.match(await p.locator(".right .warn").textContent(),/outside of the learned sizes/);
  await slide(10);await s.button("Use these sizes");await p.waitForTimeout(500);near(await p.evaluate(()=>window.formaStage.model.data.properties.dimensions_mm[2]),10,.01);
}));
test("features, similar parts and proposed mates",{timeout:280000},()=>session("cad",8860,async s=>{
  const {p}=s,plate={name:"Cover plate",features:[{id:"X1",op:"base",shape:{type:"box",width:90,depth:60,height:12}},{id:"X2",op:"cut",shape:{type:"cylinder",radius:5,height:12,at:[20,30,0]}},{id:"X3",op:"cut",shape:{type:"box",width:25,depth:30,height:5,at:[45,15,7]}}]},pin={name:"Bolt pin",features:[{id:"X1",op:"base",shape:{type:"cylinder",radius:5,height:18}},{id:"X2",op:"add",shape:{type:"cylinder",radius:8.5,height:5,at:[0,0,18]}}]};
  await text(s,{...pin,name:"Stored pin"});await s.button("Save");await p.waitForFunction(()=>/Saved as revision 1/.test(document.body.textContent));await text(s,plate);await s.button("Find");await p.locator(".found button",{hasText:"Hole 1"}).waitFor({timeout:60000});assert.match(await p.locator(".found").first().textContent(),/Hole 1, Ø10 mm/);assert.match(await p.locator(".found").first().textContent(),/Pocket 1/);
  await p.locator(".found button",{hasText:"Pocket 1"}).click();await p.waitForTimeout(200);assert.ok(await p.evaluate(()=>window.formaStage.marks.children.length)>=5);await s.button("Search saved projects");await p.locator(".bar").first().waitFor({timeout:60000});await p.locator(".basis summary").first().click();await s.shot("find");
  await p.getByRole("tab",{name:"Assembly"}).click();for(const [n,d] of [["Cover plate.json",plate],["Bolt pin.json",pin]]){const path=join(tmpdir(),n);writeFileSync(path,JSON.stringify(d));const k=await p.evaluate(()=>window.formaStage.items?.size||0),[c]=await Promise.all([p.waitForEvent("filechooser"),s.button("File")]);await c.setFiles(path);await p.waitForFunction(k=>window.formaStage.items?.size===k,k+1)}
  await p.waitForSelector(".state");await s.button("Mate");await s.button("Propose mates");await p.locator(".found button").first().waitFor({timeout:60000});await s.shot("propose");await p.locator(".found button",{hasText:"Same axis"}).first().click();await p.waitForFunction(()=>{const m=window.formaStage.matrix("Bolt pin-1").elements;return Math.abs(m[12]-20)<1e-3&&Math.abs(m[13]-30)<1e-3},null,{timeout:20000});
}));
