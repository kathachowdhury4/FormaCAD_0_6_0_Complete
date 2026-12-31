/* Browser and service for the page tests: starts the product on its own port with an empty data folder. */
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {mkdtempSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {chromium} from "playwright-core";
const ROOT=new URL("..",import.meta.url).pathname,SHOTS=process.env.SHOTS;export const wait=ms=>new Promise(r=>setTimeout(r,ms));
export async function session(product,port,work){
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
export const near=(a,b,t=1e-4)=>assert.ok(Math.abs(a-b)<=t*Math.max(1,Math.abs(b)),`${a} is not ${b}`);
