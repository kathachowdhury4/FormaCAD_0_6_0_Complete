import {JSDOM} from "jsdom";
import {readFile} from "node:fs/promises";
import assert from "node:assert/strict";
const source=await readFile(new URL("../web/app.js",import.meta.url),"utf8");
const delay=()=>new Promise(r=>setTimeout(r,250));
for(const product of ["cad","cam"]){
 const dom=new JSDOM("<!doctype html><div id='root'></div>",{url:"http://127.0.0.1:8765",runScripts:"outside-only",pretendToBeVisual:true});
 const w=dom.window;
 let requests=[];
 w.fetch=async(path,opts={})=>{
   requests.push({path,body:opts.body?JSON.parse(opts.body):null});
   let result;
   switch(path){
     case "/api/product":result={product,source_routes:["bio.catalogue"]};break;
     case "/api/industries":result=[{id:1,industry:"Aerospace"}];break;
     case "/api/example/1":result={profile:{asset:"Fixture",geometry:"Box"},project:{name:"Fixture",features:[],operations:[]}};break;
     case "/api/scene":case "/api/program":result={faces:[],edges:[],moves:[],operations:[],issues:[],properties:{dimensions_mm:[1,1,1],bounds_mm:[[0,0,0],[1,1,1]],volume_mm3:1,area_mm2:6,faces:6,edges:12,solids:1},start:[0,0,0]};break;
     case "/api/upgrade/catalogue":result={operations:[{operation:"science.ode",title:"ODE",upgrade_available:true}]};break;
     case "/api/upgrade/industry":result=[{industry:1,name:"Aerospace",obligations:[{id:"I01",category:"physics",requirement:"Fatigue screen"}]}];break;
     case "/api/machine-qualification":result={all_evidence_accepted:false,machine_release_authorized:false};break;
     case "/api/solver-depth/catalogue":result=[{id:"root",example:{expression:"x*x-2",interval:["1","2"]}}];break;
     case "/api/solver-depth/jobs":result={id:"depth-session",version:0,status:"ready",next_level:0,latest:null,qualified:false};break;
     case "/api/solver-depth/jobs/depth-session":result={id:"depth-session",version:0,status:"ready",next_level:0,latest:null,qualified:false};break;
     case "/api/solver-depth/jobs/depth-session/advance":result={id:"depth-session",version:1,status:"converged_estimate",next_level:3,latest:{values:["1.414213562373095"]},qualified:false};break;
     case "/api/solver-depth/jobs/depth-session/history?limit=50":result=[];break;
     case "/api/benchmark/1":result={all_cases_pass:false,certified:false};break;
     case "/api/clause-screen/1":result={all_rule_screens_pass:false,adoption_allowed:false};break;
     case "/api/upgrade/run":result={decision:"core_retained",retained:"core",adoption_allowed:false,candidates:[]};break;
     case "/api/competitive-gaps":result=[{id:"S01",capability:"Independent qualification",status:"open",remaining:"External tests"},{id:"S03",capability:"AI advisory",status:"software_complete",remaining:"Training data",workflow:"ai.predict"}];break;
     case "/api/workflows":result=[{id:"ai.predict",title:"Advisory ML",group:"Intelligence"},{id:"science.laminate",title:"Laminate",group:"Sector physics"}];break;
     case "/api/sector-execution/1":result={industry:1,name:"Aerospace",routes:[{id:"science.laminate"}],remaining_specialist_scope:"Composite failure"};break;
     case "/api/workflows/science.laminate/example":result={loads:[0,0,0,0,0,0]};break;
     case "/api/sector-execution/1/science.laminate":result={result:{release_authorized:false}};break;
     case "/api/workflows/cad.sketch_solver/example":result={entities:[{id:"a",kind:"line",start:[0,0],end:[10,0]}],constraints:[{kind:"horizontal",entity:"a"}]};break;
     case "/api/workflows/cad.sketch_solver":result={status:"underconstrained",committed:true,degrees_of_freedom:3,movable_entities:["a"],entities:[{id:"a",kind:"line",start:[0,0],end:[10,0]}]};break;
     case "/api/workflows/cad.dependency_graph/example":result={parts:[{id:"p",dimensions:{w:{value:5,unit:"mm"}},features:[]}]};break;
     case "/api/workflows/ai.predict/example":result={consent:true,layer:"manufacturing"};break;
     case "/api/pipeline":result=[{id:"ai.predict",upgrade:"none registered",reason:""}];break;
     case "/api/pipeline/ai.predict":result={result:{used_ml:JSON.parse(opts.body).params.consent,promoted:false},steps:[{step:"core",state:"done",text:"x"}],selected:"core",reason:"no upgrade"};break;
     case "/api/workflows/ai.predict":result={used_ml:JSON.parse(opts.body).consent,promoted:false};break;
     case "/api/pdm/revision":result={id:"artifact-id",kind:product,revision:1,state:"draft",dependencies:[]};break;
     case "/api/pdm/audit":result={valid:true,events:1};break;
     default:result=[];
   }
   return {ok:true,json:async()=>result}
 };
 w.HTMLCanvasElement.prototype.getContext=()=>({scale(){},fillRect(){},fillText(){}});
 w.eval(source);
 await delay();
 const buttons=()=>[...w.document.querySelectorAll("button")];
 function click(label){const b=buttons().find(x=>x.textContent.trim()===label);assert.ok(b,"Missing button "+label);b.click()}
 assert.ok(w.document.body.textContent.includes(product==="cad"?"Forma CAD":"Forma CAM"));
 // without WebGL the picture is replaced by a message, and names, lists and values stay usable
 assert.ok([...w.document.querySelectorAll(".right input")].some(x=>x.value==="Fixture"));
 assert.ok(w.document.body.textContent.includes("This browser cannot show 3D."));
 click("Advanced workflows");await delay();
 click("Execute workflow");await delay();
 assert.equal(requests.findLast(x=>x.path==="/api/pipeline/ai.predict").body.params.consent,false);
 const check=w.document.querySelector(".consent input");assert.ok(check);check.click();
 await delay();click("Execute workflow");await delay();
 assert.equal(requests.findLast(x=>x.path==="/api/pipeline/ai.predict").body.params.consent,true);
 click("Show selected industry workflows");await delay();
 assert.ok(w.document.body.textContent.includes("Composite failure"));
 click("Execute workflow");await delay();
 assert.ok(requests.some(x=>x.path==="/api/sector-execution/1/science.laminate"));
 click("Show all workflows");await delay();
 click("Load solver families");await delay();
 click("Create refinement session");await delay();
 assert.equal(requests.findLast(x=>x.path==="/api/solver-depth/jobs").body.family,"root");
 click("Refine next stages");await delay();
 assert.equal(requests.findLast(x=>x.path==="/api/solver-depth/jobs/depth-session/advance").body.expected_version,0);
 assert.ok(w.document.body.textContent.includes("converged_estimate"));
 click("Run benchmark pack");await delay();
 assert.deepEqual(requests.findLast(x=>x.path==="/api/benchmark/1").body,{envelope:{}});
 assert.ok(w.document.body.textContent.includes('"certified": false'));
 if(product==="cam"){
  click("Screen machine qualification evidence");await delay();
  assert.equal(requests.findLast(x=>x.path==="/api/machine-qualification").body.measurements,null);
  assert.ok(w.document.body.textContent.includes('"machine_release_authorized": false'));
 }
 click("Show competitive gap backlog");await delay();
 assert.ok(w.document.body.textContent.includes("Independent qualification"));
 click("Open ai.predict");await delay();
 assert.ok(w.document.querySelector(".consent input"));
 click("Model upgrader");await delay();
 click("Run core model");await delay();
 assert.equal(requests.findLast(x=>x.path==="/api/upgrade/run").body.opt_in,false);
 assert.ok(w.document.body.textContent.includes("Core retained"));
 const upgradeConsent=w.document.querySelector(".consent input");assert.ok(upgradeConsent);upgradeConsent.click();await delay();
 click("Evaluate candidate upgrades");await delay();
 assert.equal(requests.findLast(x=>x.path==="/api/upgrade/run").body.opt_in,true);
 const bindingLabel=[...w.document.querySelectorAll("label")].find(x=>x.textContent==="Candidate binding SHA-256");
 assert.ok(bindingLabel);const binding=bindingLabel.nextElementSibling;
 Object.getOwnPropertyDescriptor(w.HTMLInputElement.prototype,"value").set.call(binding,"a".repeat(64));
 binding.dispatchEvent(new w.Event("input",{bubbles:true}));await delay();
 click("Evaluate clause screens");await delay();
 assert.equal(requests.findLast(x=>x.path==="/api/clause-screen/1").body.candidate_binding,"a".repeat(64));
 assert.ok(w.document.body.textContent.includes("Rule screens incomplete or failed"));
 click("Lifecycle");await delay();
 click("Create artifact from active model");await delay();
 assert.equal(requests.findLast(x=>x.path==="/api/pdm/revision").body.kind,product);
 click("Verify audit chain");await delay();
 assert.ok(w.document.body.textContent.includes('"valid": true'));
 dom.window.close();
 console.log("React "+product.toUpperCase()+" startup, workflow consent, and lifecycle interaction passed");
}
