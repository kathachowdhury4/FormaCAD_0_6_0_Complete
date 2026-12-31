/* Assembly page: pure functions, then real mouse work in a browser against the running service. */
import test from "node:test";
import assert from "node:assert/strict";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {writeFileSync,readFileSync} from "node:fs";
import * as A from "./src/studio/assembly.js";
import {session,near} from "./testkit.mjs";

const flat=(component,name)=>({component,kind:"face",item:{name,type:"PLANE"}}),round=(component,name)=>({component,kind:"face",item:{name,type:"CYLINDER"}});
test("assembly functions: insert, relate, remove",()=>{
  let {asm}=A.insert(A.EMPTY,{key:"a",name:"Plate",document:{}},[0,0,0]);asm=A.insert(asm,{key:"a",name:"Plate"},[5,0,0]).asm;
  assert.deepEqual(asm.components.map(c=>[c.id,!!c.fixed]),[["Plate-1",true],["Plate-2",false]]);
  assert.deepEqual(A.matesFor(round("a","x"),round("b","y"))[0],"concentric");assert.deepEqual(A.matesFor(flat("a","x"),flat("a","y")),[]);
  asm=A.addMate(asm,"distance",flat("Plate-1","B/z+"),flat("Plate-2","B/z-"),4);assert.equal(asm.mates[0].value,4);
  assert.equal(A.remove(asm,["Plate-2"]).mates.length,0);
  assert.match(A.partsCsv({rows:[{position:1,name:'A "x"',quantity:2,volume_mm3:1000,density_kg_m3:null,mass_kg:null,total_mass_kg:null}]}),/1,"A ""x""",2,1000,,,/);
});
const PIN={name:"Pin",density:7850,features:[{id:"Shank",op:"base",shape:{type:"cylinder",radius:6,height:30}},{id:"Head",op:"add",shape:{type:"cylinder",radius:11,height:6,at:[0,0,30]}}]};
const PLATE={name:"Plate",density:2700,features:[{id:"Base",op:"base",shape:{type:"box",width:100,depth:60,height:15}},{id:"Hole",op:"cut",shape:{type:"cylinder",radius:6,height:15,at:[30,30,0]}},{id:"Hole2",op:"cut",shape:{type:"cylinder",radius:6,height:15,at:[75,30,0]}}]};

test("assembly on the screen: insert, mate by clicking, drag, contact, pull apart, parts list",{timeout:200000},()=>session("cad",8851,async s=>{
  const {p}=s,file=async(name,d)=>{const path=join(tmpdir(),name);writeFileSync(path,JSON.stringify(d));const n=await p.evaluate(()=>window.formaStage.items?.size||0),[c]=await Promise.all([p.waitForEvent("filechooser"),s.button("File")]);await c.setFiles(path);await p.waitForFunction(k=>window.formaStage.items?.size===k,n+1);await calm()};
  const calm=async()=>{await p.waitForTimeout(300);await p.waitForFunction(()=>!/Solving/.test(document.querySelector(".hint-bar").textContent)&&document.querySelector(".state"),null,{timeout:60000});await p.waitForTimeout(200)};
  const at=(id,q)=>p.evaluate(([id,q])=>{const s=window.formaStage;return s.controls.target.clone().set(...q).applyMatrix4(s.matrix(id)).toArray()},[id,q]),click=async(id,q)=>s.click(await at(id,q));
  await p.getByRole("tab",{name:"Assembly"}).click();await file("Plate.json",PLATE);await file("Pin.json",PIN);await s.shot("asm_inserted");
  assert.match(await p.locator(".right").textContent(),/in every direction/);await p.keyboard.press("Escape");await p.keyboard.press("0");await p.waitForTimeout(400);
  // two mates by clicking faces: the round shank into the hole, the head on the plate
  await s.button("Mate");await p.keyboard.press("0");await p.waitForTimeout(400);
  const wall=await p.evaluate(()=>{const s=window.formaStage;for(let a=0;a<6.28;a+=.1){const q=s.controls.target.clone().set(30+6*Math.cos(a),30+6*Math.sin(a),13).applyMatrix4(s.matrix("Plate-1")).toArray(),[x,y]=s.screen(q),h=s.pick(x,y);if(h?.item.name==="Hole/cylinder")return q}return null});assert.ok(wall);
  await s.click(wall);const shank=await p.evaluate(()=>{const s=window.formaStage;for(let a=0;a<6.28;a+=.1){const q=s.controls.target.clone().set(6*Math.cos(a),6*Math.sin(a),12).applyMatrix4(s.matrix("Pin-1")).toArray(),[x,y]=s.screen(q),h=s.pick(x,y);if(h?.item.name==="Shank/cylinder")return q}return null});assert.ok(shank);await s.click(shank);await s.shot("asm_mate");
  await s.button("Same axis");await calm();let c=await at("Pin-1",[0,0,0]);near(c[0],30,1e-5);near(c[1],30,1e-5);
  // the pin now slides along its axis only
  await s.button("Finish");await p.keyboard.press("2");await p.waitForTimeout(500);const top=await at("Pin-1",[0,-11,33]),a=await s.at(top),b=await s.at([top[0]+40,top[1],60]);await p.mouse.move(...a);await p.mouse.down();for(let k=1;k<=10;k++){await p.mouse.move(a[0]+(b[0]-a[0])*k/10,a[1]+(b[1]-a[1])*k/10);await p.waitForTimeout(40)}await p.mouse.up();await calm();
  c=await at("Pin-1",[0,0,0]);near(c[0],30,1e-5);near(c[1],30,1e-5);assert.ok(c[2]>20&&c[2]<34,`height ${c[2]}`);
  await p.keyboard.press("Escape");await p.keyboard.press("0");await p.waitForTimeout(500);await s.button("Mate");await click("Plate-1",[90,8,15]);await p.evaluate(()=>window.formaStage.fit([.6,-1,-.5],false));await p.waitForTimeout(300);
  await click("Pin-1",[0,-9,30]);await s.button("Touch");await calm();await s.button("Finish");await p.keyboard.press("0");await p.waitForTimeout(500);c=await at("Pin-1",[0,0,30]);near(c[2],15,1e-5);assert.equal(await p.locator(".state").textContent(),"No collision");await s.shot("asm_solved");
  // hand calculation of the mass: plate minus two holes, pin with head
  const plate=(100*60*15-2*Math.PI*36*15)*2700e-9,pin=(Math.PI*36*30+Math.PI*121*6)*7850e-9;near(await p.evaluate(()=>parseFloat([...document.querySelectorAll(".right dt")].find(d=>d.textContent==="Mass").nextElementSibling.textContent)),plate+pin,1e-3);assert.equal(await p.locator(".pipeline li").count(),7);
  // a second pin that stands in the plate is a collision
  await p.getByRole("button",{name:"Pin-1",exact:true}).click();await p.locator(".right").getByLabel("Count").fill("2");await p.locator(".right").getByLabel("Count").press("Enter");await p.locator(".right section>button",{hasText:"Repeat"}).click();await calm();assert.match(await p.locator(".state").textContent(),/1 collision/);await p.keyboard.press("Escape");await s.shot("asm_collision");
  assert.match(await p.locator(".finding").first().textContent(),/share/);await p.keyboard.press("Control+z");await calm();assert.equal(await p.locator(".state").textContent(),"No collision");
  // pull apart and list
  await p.getByLabel("Pull apart").fill("1");await p.waitForTimeout(300);c=await at("Pin-1",[0,0,0]);assert.ok(c[2]>15);await s.shot("asm_explode");await p.getByLabel("Pull apart").fill("0");
  await p.getByRole("tab",{name:"List"}).click();assert.equal(await p.locator(".bom tbody tr").count(),2);const [csv]=await Promise.all([p.waitForEvent("download"),s.button("Parts list")]);assert.match(readFileSync(await csv.path(),"utf8"),/1,"Plate",1/);
  const [step]=await Promise.all([p.waitForEvent("download",{timeout:15000}).catch(async e=>{throw new Error(await p.locator(".studio-host").textContent())}),s.button("STEP")]);assert.match(readFileSync(await step.path(),"latin1"),/NEXT_ASSEMBLY_USAGE_OCCURRENCE/);
  // the part page still works, and the assembly comes back
  await p.getByRole("tab",{name:"Part",exact:true}).click();await p.waitForFunction(()=>window.formaStage?.model);await p.getByRole("tab",{name:"Assembly"}).click();await calm();assert.equal(await p.evaluate(()=>window.formaStage.items.size),2);
}));

test("a thousand parts stay fluent",{timeout:200000},()=>session("cad",8852,async s=>{
  const {p}=s;await p.getByRole("tab",{name:"Assembly"}).click();const path=join(tmpdir(),"Plate.json");writeFileSync(path,JSON.stringify(PLATE));const [c]=await Promise.all([p.waitForEvent("filechooser"),s.button("File")]);await c.setFiles(path);await p.waitForFunction(()=>window.formaStage.items?.size===1);await p.waitForSelector(".state");
  const field=async(n,v)=>{const f=p.locator(".right").locator("label.num",{has:p.locator("span",{hasText:new RegExp(`^${n}$`)})}).locator("input");await f.fill(String(v));await f.press("Enter")};
  await p.locator(".right").getByLabel("Layout").selectOption("grid");await field("Count",40);await field("Rows",30);await field("Step X",110);await field("Row step Y",70);await p.locator(".right section>button",{hasText:"Repeat"}).click();
  await p.waitForFunction(()=>window.formaStage.items?.size===1200,null,{timeout:60000});await p.waitForFunction(()=>!/Solving/.test(document.querySelector(".hint-bar").textContent),null,{timeout:60000});await p.keyboard.press("0");await p.waitForTimeout(600);await s.shot("asm_thousand");
  const r=await p.evaluate(()=>{const s=window.formaStage,t0=performance.now();for(let k=0;k<10;k++){s.camera.position.x+=1;s.paint();s.renderer.getContext().finish()}const paint=(performance.now()-t0)/10,t1=performance.now();for(let k=0;k<10;k++)s.pick(s.w/2+k,s.h/2);return {paint,pick:(performance.now()-t1)/10,calls:s.renderer.info.render.calls,triangles:s.renderer.info.render.triangles}});console.log("1200 parts:",JSON.stringify(r));assert.ok(r.calls<30&&r.pick<40,JSON.stringify(r));
}));
