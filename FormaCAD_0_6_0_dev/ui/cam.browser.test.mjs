/* The machining screens with real mouse and keyboard: plan and proof, turning, machine and axes, controller, twin. */
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {session} from "./cam_session.mjs";

const part=name=>JSON.parse(readFileSync(new URL(`./test_parts/${name}.json`,import.meta.url)));
const fact=(p,where,name)=>p.evaluate(([w,n])=>[...document.querySelectorAll(`${w} dt`)].find(d=>d.textContent===n)?.nextElementSibling.textContent,[where,name]);
const number=t=>Number(t.replace(/[^\d.-]/g,""));
const scrub=async(p,share)=>{await p.locator(".player").getByLabel("Time").evaluate((e,v)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(e,e.max*v);e.dispatchEvent(new Event("input",{bubbles:true}))},share);await p.waitForTimeout(300)};
const planned=async s=>{await s.open(part("housing"));await s.button("Plan part");await s.p.locator(".plan-options .primary").click();await s.calm();assert.equal(await s.p.locator(".stage .fault").count(),0)};
const seconds=t=>{const [m,s]=t.trim().split(":").map(Number);return 60*m+s};

test("whole part: plan, proof, learned opinion, feed and speed",{timeout:400000},()=>session(async s=>{
  const {p}=s;await planned(s);
  assert.equal(await p.locator(".setup-tabs button").count(),3);await s.shot("plan");
  await s.button("Prove the plan");await s.calm();assert.equal(number(await fact(p,".proof","Cut too much")),0);assert.ok(number(await fact(p,".proof","Material that stays"))<2000);await s.shot("proof");
  await p.getByRole("tab",{name:"Pipeline"}).click();assert.equal(await p.locator(".plan-sheet .pipeline li").count(),7);
  await p.getByRole("tab",{name:"Features"}).click();await s.button("Ask the learned model");await s.calm();assert.match(await p.locator(".opinion").textContent(),/never seen in training/);await p.locator(".opinion").scrollIntoViewIfNeeded();await s.shot("opinion");
  // stock of the first setup is carried into the second
  await p.getByRole("button",{name:/^Setup 2/}).first().click();await s.calm();await s.shot("setup2");await p.getByRole("button",{name:/^Setup 1/}).first().click();await s.calm();await s.button("Close plan");
  await p.locator(".steps .name",{hasText:"Rough the part"}).click();await s.button("Feed and speed…");await p.getByText("Search for cheaper values").click();await s.button("Calculate");await s.calm();
  const cost=await p.evaluate(()=>[...document.querySelectorAll(".values-table tr")].map(r=>[...r.children].map(c=>c.textContent)).find(r=>/ost/.test(r[0])));assert.ok(!cost[2]||number(cost[2])<=number(cost[1]),cost.join(" "));await s.shot("cutting");
  await s.button("Rank and plan the best");await s.calm();const row=await p.locator(".compare.values-table").last().locator("tbody tr.on td").allTextContents();assert.ok(number(row[3])>0,row.join(" "));await p.locator(".right").evaluate(e=>e.scrollTop=e.scrollHeight);await s.shot("ranking");
  await s.button("Read my stored jobs");await s.calm();assert.match(await p.locator(".cutting .verdict").last().textContent(),/Table values stay/);
}));

test("rest roughing, controller settings and a changed line in the program",{timeout:400000},()=>session(async s=>{
  const {p}=s;await planned(s);await s.button("Close plan");
  await s.button("Rest");await s.calm();const rest=p.locator(".steps li",{hasText:"Rough the rest"});assert.equal(await rest.count(),1);assert.ok(!/error/.test(await rest.textContent()));
  await s.button("Controller");await p.getByLabel("Own first lines").fill("(JOB 4711)");await p.getByLabel("Line number step").fill("10");await p.getByLabel("Line number step").press("Enter");await s.calm();
  assert.match(await p.locator(".code").textContent(),/JOB 4711/);await s.button("Compare with the plan");await s.calm();assert.equal(await p.getByRole("button",{name:"Show this place"}).count(),0);
  const box=p.getByLabel("Program to compare"),lines=(await box.inputValue()).split("\n"),k=lines.findIndex((q,i)=>i>300&&/ G1 X/.test(q));lines[k]=lines[k].replace(/X-?[\d.]+/,"X50.000");
  await box.evaluate((e,v)=>{e.value=v;e.dispatchEvent(new Event("input",{bubbles:true}))},lines.join("\n"));await s.button("Compare with the plan");await s.calm();await s.button("Show this place");await s.shot("readback");
}));

test("turning: outline, thread, playback and program",{timeout:300000},()=>session(async s=>{
  const {p}=s;await s.open(part("shaft"));await s.button("Turning");await p.waitForSelector(".studio.turn");await s.calm();
  await s.button("Switch on Thread M20");await s.calm();await scrub(p,.6);await s.shot("turning");await s.button("To the end");
  await p.getByRole("tab",{name:/^Check/}).click();assert.equal(number(await fact(p,".findings","Cut too much")),0);assert.equal(await p.locator(".finding").count(),0);
  await p.getByRole("tab",{name:"Program"}).click();
  // the text follows the job, so the thread lines may come one moment later
  await p.waitForFunction(()=>/G3[23] X[\d.]+ Z-19.500 F2.5000/.test(document.querySelector(".code")?.textContent||""),null,{timeout:60000});
  assert.match(await p.locator(".code").textContent(),/G96/);
  // a chamfer typed into the outline is planned again
  await p.getByRole("tab",{name:"Outline"}).click();await p.getByLabel("Corner of point 2").fill("-0.5");await p.getByLabel("Corner of point 2").press("Enter");await s.button("Plan again from this outline");await s.calm();assert.equal(await p.locator(".stage .fault").count(),0);await p.getByRole("tab",{name:/^Check/}).click();assert.equal(number(await fact(p,".findings","Cut too much")),0);await s.shot("turning_corner");
}));

test("turned axes by a clicked face, machine with its travel, and five-axis finishing",{timeout:400000},()=>session(async s=>{
  const {p}=s;await s.open(part("wedge"));await s.button("Machine");await p.getByLabel("Kind").selectOption("table_ac");await s.button("Close machine");
  const c=await p.evaluate(()=>window.formaStage.model.data.faces.find(f=>f.name==="Bev/z-").center);await s.button("To the start");await s.click([c[0]+3,c[1]-15,c[2]-3]);await s.button("Turn the rotary axes");await s.calm();
  assert.equal(await p.locator(".setup-tabs button").count(),2);await s.button("Machine");await s.button("Run on this machine");await s.calm();assert.match(await p.locator(".machine .verdict").first().textContent(),/No contact, inside the travel/);
  const real=seconds(await fact(p,".machine","Time on this machine")),plain=seconds(await fact(p,".machine","Without acceleration"));assert.ok(real>=plain);await s.button("To the end");await s.shot("indexed");
  // a travel that is too short is found and marked in time
  await p.locator(".machine summary",{hasText:"Travel of the axes"}).click();await p.getByLabel("Z to").fill("150");await p.getByLabel("Z to").press("Enter");await s.calm();await s.button("Run on this machine");await s.calm();assert.match(await p.locator(".machine .verdict").first().textContent(),/warning/);assert.ok(await p.locator(".marks i").count()>0);await s.shot("travel");
  await s.button("Close machine");await s.open(part("dome"));await s.button("Machine");await s.button("Run on this machine");await s.calm();await scrub(p,.7);await s.shot("five_axis");assert.equal(await p.locator(".stage .fault").count(),0);
}));

test("digital twin: simulated machine, a file, and pushed values after a login",{timeout:400000},()=>session(async s=>{
  const {p}=s;await planned(s);await s.button("Twin");await p.getByLabel("Wrong position").check();await s.button("Run the simulated machine");await s.calm();
  const sheet=p.locator(".twin-sheet");await sheet.waitFor();assert.match(await sheet.textContent(),/Simulated data\. No real machine/);
  const near=number(await fact(p,".twin","Largest position error"));assert.ok(Math.abs(near-1.4)<.05,`position error ${near}`);assert.equal(await sheet.locator(".finding").count(),2);
  await sheet.locator(".finding").first().click();await p.waitForTimeout(600);await s.shot("twin");
  const from=await sheet.locator("output").textContent();await s.button("Play the machine");await p.waitForTimeout(1200);await s.button("Pause the machine");assert.notEqual(await sheet.locator("output").textContent(),from);
  // a file without a mark is not called simulated
  const base=new URL(p.url()).origin;
  await p.getByLabel("Readings from").selectOption("csv");const pose=(await sheet.locator("code").textContent()).trim().split(/\s+/),at=k=>pose[pose.indexOf(k)+1],csv=`time,X,Y,Z,load,state\n0,${at("X")},${at("Y")},${at("Z")},12,running\n1,${at("X")},${at("Y")},${at("Z")},13,running\n`;
  const [chooser]=await Promise.all([p.waitForEvent("filechooser"),s.button("Choose a file")]);await chooser.setFiles({name:"log.csv",mimeType:"text/csv",buffer:Buffer.from(csv)});await s.calm();assert.match(await p.locator(".twin .verdict").first().textContent(),/2 readings/);assert.ok(!/Simulated data/.test(await sheet.textContent()));
  // pushed values: login first, then the screen follows the last reading
  const send=async(path,body,token)=>{const r=await fetch(base+path,{method:"POST",headers:{"Content-Type":"application/json",...(token?{Authorization:`Bearer ${token}`}:{})},body:JSON.stringify(body)});return [r.status,await r.json()]};
  const user={user:"tester",password:`test-${Math.random().toString(36).slice(2)}-Aa1`},[made]=await send("/api/team/bootstrap",user);assert.equal(made,200);
  const reading=(time,x)=>({time,axes:{X:number(at("X"))+x,Y:number(at("Y")),Z:number(at("Z"))},load:20});
  assert.notEqual((await send("/api/twin/push",{machine:"Mill 1",samples:[reading(0,0)]}))[0],200);
  await p.getByLabel("Readings from").selectOption("push");await p.locator(".twin form input").nth(0).fill(user.user);await p.locator(".twin form input").nth(1).fill(user.password);await s.button("Log in");await s.calm();await s.button("Read every 3 seconds");await p.getByText("Reading Mill 1…").waitFor();await p.waitForTimeout(500);
  const token=(await send("/api/team/login",user))[1].token;assert.equal((await send("/api/twin/push",{machine:"Mill 1",samples:[reading(10,0),reading(11,0),reading(12,0)]},token))[0],200);
  await p.waitForFunction(()=>/3 readings/.test(document.querySelector(".twin .verdict")?.textContent||""),null,{timeout:60000});await s.shot("twin_live");await s.button("Stop reading");
}));
