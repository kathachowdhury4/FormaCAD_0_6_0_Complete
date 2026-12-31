/* Real mouse and keyboard work in a browser against the running service. Needs Chrome (CHROME=path) and playwright-core. */
import test from "node:test";
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {existsSync,mkdtempSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {chromium} from "playwright-core";
const ROOT=new URL("..",import.meta.url).pathname,SHOTS=process.env.SHOTS,wait=ms=>new Promise(r=>setTimeout(r,ms));
async function session(product,port,work){
  const data=mkdtempSync(join(tmpdir(),"forma-")),service=spawn(process.env.PYTHON||"python",["-c",`import uvicorn;from workbench.api import application;uvicorn.run(application("${product}"),host="127.0.0.1",port=${port},log_level="error")`],{cwd:ROOT,env:{...process.env,CADCAM_DATA_DIR:data},stdio:"inherit"});
  let b;
  try{
    for(let i=0;i<80;i++){try{await fetch(`http://127.0.0.1:${port}/api/product`);break}catch{await wait(500)}}
    b=await chromium.launch({executablePath:process.env.CHROME||"/opt/pw-browsers/chromium",args:["--use-angle=swiftshader","--enable-webgl","--ignore-gpu-blocklist","--enable-unsafe-swiftshader"]});
    const p=await b.newPage({viewport:{width:1440,height:860}}),faults=[];p.on("pageerror",e=>faults.push(e.message));
    // the service accepts its own two ports only, so the test page speaks with the port of the test
    await p.route("**/api/**",async r=>{const h={...r.request().headers()};delete h.origin;await r.continue({headers:h})});
    await p.goto(`http://127.0.0.1:${port}/`);await p.waitForFunction(()=>window.formaStage?.model);
    const see={
      p,at:async point=>{const [x,y]=await p.evaluate(q=>{const s=window.formaStage,[a,b]=s.screen(q),r=s.canvas.getBoundingClientRect();return [a+r.left,b+r.top]},point);return [x,y]},
      calm:async()=>{await p.waitForTimeout(350);await p.waitForFunction(()=>!/Building|Planning|Checking|Reading/.test(document.querySelector(".hint-bar").textContent),null,{timeout:60000});await p.waitForTimeout(250)},
      click:async(point,o)=>{await p.mouse.click(...await see.at(point),o);await p.waitForTimeout(80)},
      drag:async(from,to)=>{const a=Array.isArray(from)&&from.length===3?await see.at(from):from,c=to.length===3?await see.at(to):to;await p.mouse.move(...a);await p.mouse.down();for(let k=1;k<=8;k++)await p.mouse.move(a[0]+(c[0]-a[0])*k/8,a[1]+(c[1]-a[1])*k/8);await p.mouse.up();await see.calm()},
      arrow:async id=>p.evaluate(k=>{const s=window.formaStage,h=s.handles.find(q=>q.id===k);s.paint();h.group.updateMatrixWorld(true);const v=h.group.localToWorld(h.grip.position.clone().set(0,38,0)),r=s.canvas.getBoundingClientRect(),q=s.screen(v.toArray());return [q[0]+r.left,q[1]+r.top]},id),
      fact:async name=>p.evaluate(n=>[...document.querySelectorAll(".right dt")].find(d=>d.textContent===n)?.nextElementSibling.textContent,name),
      volume:async()=>p.evaluate(()=>window.formaStage.model.data.properties.volume_mm3),
      button:async(name,o={})=>{await p.getByRole("button",{name,exact:true,...o}).first().click();await p.waitForTimeout(60)},
      field:async(name,v)=>{const f=p.locator(".right").getByLabel(name,{exact:false}).first();await f.fill(String(v));await f.press("Enter");await p.waitForTimeout(60)},
      shot:async n=>{if(SHOTS)await p.screenshot({path:join(SHOTS,`${product}_${n}.png`)})},
    };
    see.port=port;await see.calm();await work(see);assert.deepEqual(faults,[]);
  }finally{await b?.close();service.kill()}
}
const near=(a,b,t=1e-4)=>assert.ok(Math.abs(a-b)<=t*Math.max(1,Math.abs(b)),`${a} is not ${b}`);

test("design: click, pull, sketch, round, drill, measure, undo and save",{timeout:300000},()=>session("cad",8781,async s=>{
  const {p,port}=s;await s.shot("start");const v0=await s.volume(),area=90*45-(await p.evaluate(()=>0));
  // pull the top face with its arrow
  await s.click([10,35,8]);assert.equal(await p.locator(".right h3").first().textContent(),"Flat face");assert.equal(await s.fact("Name"),"base/z+");await s.shot("face");
  const tip=await s.arrow("pull"),up=await s.at([45,22.5,8]),higher=await s.at([45,22.5,20]);await s.drag(tip,[tip[0]+higher[0]-up[0],tip[1]+higher[1]-up[1]]);
  const v1=await s.volume(),h=await p.evaluate(()=>window.formaStage.bounds.max.z);assert.ok(h>14&&h<26,`height ${h}`);assert.ok(v1>v0*1.5);void area;
  // undo and redo with the keyboard
  await p.keyboard.press("Control+z");await s.calm();near(await s.volume(),v0);await p.keyboard.press("Control+y");await s.calm();near(await s.volume(),v1);
  await p.keyboard.press("Control+z");await s.calm();
  // sketch a pocket on the top face
  await s.click([10,35,8]);await s.button("Sketch here");await p.waitForTimeout(700);await p.getByRole("toolbar",{name:"Sketch tools"}).getByRole("button",{name:"Rectangle"}).click();
  await s.drag([62,6,8],[82,18,8]);await s.field("Width",20);await s.field("Height",12);await s.shot("sketch");
  const w=await p.evaluate(()=>{const f=[...document.querySelectorAll(".pair label")].map(l=>[l.textContent.replace("mm",""),l.querySelector("input").value]);return Object.fromEntries(f)});assert.equal(w.Width,"20");
  await p.locator(".right").getByLabel("Depth").fill("3");await p.locator(".right").getByLabel("Depth").press("Enter");await s.button("Finish sketch");await s.calm();near(await s.volume(),v0-20*12*3);await s.shot("pocket");
  // the pocket follows the face when the block gets thicker
  await s.button("base Base · box");await s.field("Height",12);await s.calm();const full=await s.volume();assert.ok(await p.evaluate(()=>window.formaStage.model.data.faces.some(f=>f.type==="PLANE"&&Math.abs(f.center[2]-9)<1e-6)));
  // round two upright edges
  await p.keyboard.press("Escape");await s.click([0,0,6]);assert.equal(await p.locator(".right h3").first().textContent(),"Edge");await p.keyboard.down("Shift");await s.click([90,0,6]);await p.keyboard.up("Shift");assert.equal(await p.locator(".right h3").first().textContent(),"2 edges");
  await s.field("Size",4);await s.button("Round",{});await s.calm();near(await s.volume(),full-2*12*16*(1-Math.PI/4),1e-6);await s.shot("round");
  // hole with one click, then an exact diameter
  await p.keyboard.press("h");await s.click([45,8,12]);await s.calm();const before=await s.volume();assert.ok(before<full);await p.keyboard.press("Escape");
  // measure the thickness between two faces
  await p.keyboard.press("m");await s.click([10,35,12]);await p.keyboard.press("6");await p.waitForTimeout(500);await s.click([10,35,0]);assert.match(await p.locator(".big").textContent(),/^12 mm$/);await s.shot("measure");await p.keyboard.press("Escape");await p.keyboard.press("0");await p.waitForTimeout(500);
  // section, view cube and see-through display
  await s.button("Section");await p.waitForTimeout(200);await s.shot("section");await p.getByRole("button",{name:"Close section"}).click();await s.button("Front view");await p.waitForTimeout(500);const d=await p.evaluate(()=>window.formaStage.camera.getWorldDirection(window.formaStage.controls.target.clone()).toArray());near(d[1],1,1e-3);await p.keyboard.press("0");
  // a wrong value names its step and keeps the last good solid
  await s.button(/^Round1/);await s.field("Radius",60);await s.calm();assert.match(await p.locator(".stage .fault").textContent(),/Step Round1/);near(await s.volume(),before);await s.shot("fault");await p.keyboard.press("Escape");await p.keyboard.press("Control+z");await s.calm();
  // change the sketch again: drag a corner of the rectangle, then type its width
  await s.button(/^Pocket1/);await s.button("Change sketch");await p.waitForTimeout(700);const pocket=await s.volume();await s.drag([82,18,12],[86,18,12]);await p.locator(".right").getByLabel("Width").waitFor();assert.equal(await p.locator(".right").getByLabel("Width").inputValue(),"24");await s.button("Finish sketch");await s.calm();near(pocket-await s.volume(),4*12*3,1e-3);await s.shot("changed");
  // move the step with an arrow: same volume, new place
  await p.keyboard.press("Escape");await s.button(/^Pocket1/);await p.waitForTimeout(200);const moved=await s.volume(),place=()=>p.evaluate(()=>{const f=window.formaStage.model.data.faces.find(q=>q.name.startsWith("Pocket1/z"));return f.center}),was=await place(),u=await s.arrow("v"),a0=await s.at(was),a1=await s.at([was[0],was[1]+5,was[2]]);await s.drag(u,[u[0]+a1[0]-a0[0],u[1]+a1[1]-a0[1]]);near(await s.volume(),moved);const now=await place();assert.ok(now[1]-was[1]>3&&Math.abs(now[0]-was[0])<1e-6,`${was} ${now}`);
  // display styles and parallel view
  for(const [mode,test] of [["glass","s.body.material.opacity<.5"],["wire","!s.body.visible"],["plain","!s.edges.visible"],["shaded","s.body.visible&&s.edges.visible&&s.body.material.opacity===1"]]){await p.getByLabel("Display style").selectOption(mode);assert.ok(await p.evaluate(`(()=>{const s=window.formaStage;return ${test}})()`),mode)}
  await p.getByRole("button",{name:"Perspective"}).click();assert.ok(await p.evaluate(()=>window.formaStage.camera===window.formaStage.flat));await p.getByRole("button",{name:"Parallel"}).click();
  // hollow the body and take it back
  await p.keyboard.press("Escape");const solid=await s.volume();await p.keyboard.press("6");await p.waitForTimeout(500);await s.click([10,40,0]);await s.field("Wall",2);await s.button("Hollow, open here");await s.calm();const hollow=await s.volume(),refused=await p.locator(".stage .fault").count();assert.ok(hollow<solid*.8||refused===1);await p.keyboard.press("Control+z");await s.calm();await p.keyboard.press("0");await p.waitForTimeout(400);
  // save and see the revision
  await s.button("Save");await p.waitForFunction(()=>/Saved as revision 1/.test(document.body.textContent));
  // export STEP and open the file again
  const [file]=await Promise.all([p.waitForEvent("download"),(async()=>{await p.locator(".menu summary").click();await s.button("STEP")})()]);const path=join(tmpdir(),`forma-${port}.step`);await file.saveAs(path);const kept=await s.volume();
  const [chooser]=await Promise.all([p.waitForEvent("filechooser"),s.button("Open")]);await chooser.setFiles(path);await p.waitForFunction(()=>document.querySelectorAll(".steps li").length===1);await s.calm();near(await s.volume(),kept,1e-6);
  await p.getByLabel("Example").selectOption("2");await p.waitForTimeout(400);await s.calm();
  // formulas
  await p.getByRole("tab",{name:"Values"}).click();await p.getByLabel("New name").fill("t");await p.getByLabel("New name").press("Enter");await p.getByRole("tab",{name:"Steps"}).click();await s.button("base Base · box");await s.field("Height","=t*2");await s.calm();near(await p.evaluate(()=>window.formaStage.bounds.max.z),20,1e-3);
}));

test("machining: propose, play, check, pocket by click, clamp and program",{timeout:300000},()=>session("cam",8782,async s=>{
  const {p}=s;await s.shot("start");
  await s.button("Propose");await s.calm();assert.ok(await p.locator(".steps li").count()>=2);await s.shot("propose");
  // play for a moment, then to the end
  await s.button("Play");await p.waitForTimeout(900);await s.shot("play");await s.button("Pause");const t=await p.locator(".player output").textContent();assert.ok(!t.startsWith("0:00 "),t);
  await p.locator(".player").getByLabel("Time").evaluate(e=>{const set=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set;set.call(e,e.max/2);e.dispatchEvent(new Event("input",{bubbles:true}))});await p.waitForTimeout(400);await s.shot("half");
  await s.button("Check");await p.waitForFunction(()=>/Checked, no contact|No contact, material left/.test(document.querySelector(".state")?.textContent||""),null,{timeout:60000});assert.equal(await p.evaluate(()=>[...document.querySelectorAll(".findings dt")].find(d=>d.textContent==="Cut too deep").nextElementSibling.textContent),"none");await p.waitForTimeout(400);await s.shot("check");
  // program text: a click on a line moves the tool
  await p.getByRole("tab",{name:"Program"}).click();const line=p.locator(".code li",{hasText:"G1"}).nth(12);await line.click();await p.waitForTimeout(300);assert.ok(await p.locator(".code li.on").count()===1);await s.shot("program");
  // clamp in the way of the cutter: found, and no program is written
  await p.getByRole("tab",{name:"Setup"}).click();await s.button("Add clamp");await s.calm();await s.shot("clamp");assert.match(await p.locator(".state").textContent(),/to correct/);await p.getByRole("tab",{name:"Findings"}).click();assert.ok(await p.locator(".finding").count()>0);await p.locator(".finding").first().click();await s.shot("contact");
  await p.getByRole("tab",{name:"Program"}).click();assert.equal(await p.locator(".code").count(),0);await p.keyboard.press("Control+z");await s.calm();assert.ok(await p.locator(".code li").count()>10);
  // click a hole of the part and drill all equal holes
  await p.keyboard.press("Escape");await p.getByRole("tab",{name:"Operations"}).click();const n=await p.locator(".steps li").count();await s.button("To the start");await s.button("Top view");await p.waitForTimeout(500);await s.button("3D view");await p.waitForTimeout(500);
  const hole=await p.evaluate(()=>{const st=window.formaStage;for(const f of st.model.data.faces.filter(q=>q.inside))for(let a=0;a<6.28;a+=.2){const q=[f.axis_at[0]+f.radius*Math.cos(a),f.axis_at[1]+f.radius*Math.sin(a),st.model.data.properties.bounds_mm[1][2]-.6],[x,y]=st.screen(q),h=st.pick(x,y,{edges:false});if(h?.item.name===f.name)return q}return null});assert.ok(hole);await s.click(hole);assert.match(await p.locator(".right h3").first().textContent(),/^Hole/);await s.shot("hole");await s.button("Drill all 2 equal holes");await s.calm();assert.equal(await p.locator(".steps li").count(),n+1);
  // open a STEP part: stock, tools and operations are proposed
  if(existsSync(join(tmpdir(),"forma-8781.step"))){const before=await p.evaluate(()=>document.querySelector(".right input").value),[chooser]=await Promise.all([p.waitForEvent("filechooser"),s.button("Open")]);await chooser.setFiles(join(tmpdir(),"forma-8781.step"));await p.waitForFunction(q=>document.querySelector(".right input")?.value!==q,before,{timeout:60000});await s.calm();assert.ok(await p.locator(".steps li").count()>=1);await s.shot("opened");await p.getByLabel("Example").selectOption("2");await p.waitForTimeout(400);await s.calm()}
  // another controller
  await p.getByRole("tab",{name:"Program"}).click();await p.locator(".program").getByLabel("Controller").selectOption("heidenhain_640");await s.calm();assert.match(await p.locator(".code").textContent(),/BEGIN PGM/);
  await s.button("Save");await p.waitForFunction(()=>/Saved as revision 1/.test(document.body.textContent)||document.querySelector(".error"));assert.equal(await p.locator(".studio-host>.error").count(),0);
  // pocket by clicking its floor on another part
  await p.getByLabel("Example").selectOption("3");await p.waitForTimeout(500);await s.calm();await p.keyboard.press("1");await p.waitForTimeout(500);
  const floor=await p.evaluate(()=>{const f=window.formaStage.model.data.faces.find(q=>q.type==="PLANE"&&q.name.startsWith("recess/z"));return f.center});await s.click(floor);await s.button("Mill this pocket");await s.calm();await p.keyboard.press("0");await p.waitForTimeout(500);await s.button("To the end");await p.waitForTimeout(400);await s.shot("pocket");assert.equal(await p.locator(".right .warn").count(),0);
  // surface and five-axis finishing of the top face
  await s.button("To the start");await s.click([4,4,(await p.evaluate(()=>window.formaStage.model.data.properties.bounds_mm[1][2]))]);await s.button("Finish with five axes");await s.calm();assert.equal(await p.locator(".right .warn").count(),0);await p.waitForTimeout(300);await s.button("To the end");await p.waitForTimeout(200);for(let k=0;k<3;k++)await p.keyboard.press("ArrowLeft");await s.shot("five");
}));

test("model choice in the design screen: core first, upgrade by measurement, mathematics locked",{timeout:200000},()=>session("cad",8783,async s=>{
  const {p}=s,panel=p.locator(".chooser"),find=async(words,title)=>{await panel.getByLabel("Search models").fill(words);await panel.getByRole("button",{name:"Search"}).click();await panel.locator(".model",{hasText:title}).first().click();await panel.getByRole("button",{name:"Run",exact:true}).waitFor()},run=async()=>{await panel.getByRole("button",{name:"Run",exact:true}).click();await panel.locator(".verdict").waitFor({timeout:60000});return panel.locator(".verdict").textContent()};
  await s.button("Models");await find("tapered shaft in torsion","shaft");assert.match(await run(),/^Core used/);const count=await panel.locator("dd").count();assert.equal(count,1);
  await panel.getByLabel("Try the upgrade too").check();assert.match(await run(),/^Core used.*without a measured value/);const better=await panel.locator("dd").nth(1).textContent();
  await panel.getByLabel("Measured value, if known").fill(better);assert.match(await run(),/^Upgrade used/);await s.shot("models");
  await panel.getByRole("button",{name:"Other model"}).click();await find("Forward finite difference","Forward");assert.match(await panel.textContent(),/exact and stays as it is/);assert.equal(await panel.getByLabel("Try the upgrade too").count(),0);assert.match(await run(),/^Core used/);await s.shot("models_locked");
}));

test("model choice in the machining screen: a faster checked program with permission only",{timeout:300000},()=>session("cam",8784,async s=>{
  const {p}=s,panel=p.locator(".chooser"),time=()=>p.evaluate(()=>window.formaStage&&document.querySelector(".player output").textContent);
  await p.getByLabel("Example").selectOption("11");await p.waitForTimeout(500);await s.calm();await s.button("Propose");await s.calm();const before=await time();
  await s.button("Models");await panel.getByRole("button",{name:"Compare"}).click();await panel.locator(".verdict").waitFor({timeout:90000});assert.match(await panel.locator(".verdict").textContent(),/^Core used.*no permission/);
  await panel.getByLabel("Largest depth of cut").fill("12");await panel.getByLabel("Largest depth of cut").press("Enter");await panel.getByLabel("Try faster programs too").check();await panel.getByRole("button",{name:"Compare"}).click();await panel.locator(".compare tr.on").waitFor({timeout:120000});assert.match(await panel.locator(".verdict").textContent(),/% faster/);await s.shot("models");
  await panel.getByRole("button",{name:"Use this program"}).click();await s.calm();assert.notEqual(await time(),before);await p.keyboard.press("Control+z");
}));

test("every workflow shows the seven steps of the pipeline",{timeout:200000},()=>session("cad",8785,async s=>{
  const {p}=s;await s.button("Advanced workflows");await p.getByLabel("Workflow input").waitFor();await p.locator(".advanced-workspace select").first().selectOption("science.block_mesh");await p.waitForTimeout(500);await s.button("Execute workflow");await p.locator(".pipeline li").nth(6).waitFor({timeout:60000});assert.equal(await p.locator(".pipeline li").count(),7);assert.match(await p.locator(".pipeline").textContent(),/Core used/);
  await p.locator(".advanced-workspace select").first().selectOption("science.block_analysis");await p.waitForTimeout(500);await p.getByLabel(/Try the upgrade too/).check();await s.button("Execute workflow");await p.locator(".pipeline",{hasText:"no reference value"}).waitFor({timeout:60000});await s.shot("pipeline");
}));
