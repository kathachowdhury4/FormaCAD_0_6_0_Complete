/* A running service with a browser page, for the tests of the machining screens. */
import {spawn} from "node:child_process";
import {mkdtempSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {chromium} from "playwright-core";
const ROOT=new URL("..",import.meta.url).pathname,SHOTS=process.env.SHOTS,wait=ms=>new Promise(r=>setTimeout(r,ms));
export async function session(work,{port=8852,width=1440,height=900}={}){
  const data=mkdtempSync(join(tmpdir(),"cam-")),service=spawn(process.env.PYTHON||"python3",["-c",`import uvicorn;from workbench.api import application;uvicorn.run(application("cam"),host="127.0.0.1",port=${port},log_level="error")`],{cwd:ROOT,env:{...process.env,CADCAM_DATA_DIR:data,OPENBLAS_NUM_THREADS:"1"},stdio:"inherit"});
  let b;
  try{
    for(let i=0;i<120;i++){try{await fetch(`http://127.0.0.1:${port}/api/product`);break}catch{await wait(500)}}
    b=await chromium.launch({executablePath:process.env.CHROME||"/opt/pw-browsers/chromium",args:["--use-angle=swiftshader","--enable-webgl","--ignore-gpu-blocklist","--enable-unsafe-swiftshader"]});
    const p=await b.newPage({viewport:{width,height}}),faults=[];p.setDefaultTimeout(60000);p.on("pageerror",e=>{faults.push(e.message);if(process.env.DEBUG)console.log(e.stack.slice(0,900))});
    // the service accepts its own two ports only, so the test page speaks with the port of the test
    await p.route("**/api/**",async r=>{const h={...r.request().headers()};delete h.origin;await r.continue({headers:h})});
    await p.goto(`http://127.0.0.1:${port}/`);await p.waitForFunction(()=>window.formaStage?.model);
    const see={
      p,faults,
      calm:async(limit=100000)=>{await p.waitForTimeout(400);await p.waitForFunction(()=>!/…/.test(document.querySelector(".hint-bar")?.textContent||""),null,{timeout:limit});await p.waitForTimeout(300)},
      at:async point=>p.evaluate(q=>{const s=window.formaStage,[a,b]=s.screen(q),r=s.canvas.getBoundingClientRect();return [a+r.left,b+r.top]},point),
      click:async point=>{await p.mouse.click(...await see.at(point));await p.waitForTimeout(100)},
      button:async(name,o={})=>{await p.getByRole("button",{name,exact:true,...o}).first().click();await p.waitForTimeout(80)},
      open:async doc=>{const [c]=await Promise.all([p.waitForEvent("filechooser"),see.button("Open")]);await c.setFiles({name:`${doc.name||"part"}.json`,mimeType:"application/json",buffer:Buffer.from(JSON.stringify(doc))});await p.waitForTimeout(600);await see.calm()},
      shot:async n=>{if(SHOTS)await p.screenshot({path:join(SHOTS,`${n}.png`)})},
    };
    await see.calm();await work(see);if(faults.length)throw new Error(faults.join("; "));
  }finally{await b?.close();const gone=new Promise(r=>service.once("exit",r));service.kill();await gone}
}
