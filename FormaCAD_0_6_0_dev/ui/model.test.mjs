import test from "node:test";
import assert from "node:assert/strict";
import * as m from "./src/studio/model.js";
import {Stock,Playback,moveAt} from "./src/studio/stock.js";
const box={id:"B",op:"base",shape:{type:"box",width:60,depth:40,height:20}};
const face=(name,normal,extra={})=>({name,pieces:1,type:"PLANE",plane:{origin:[0,0,0],normal,x:[1,0,0]},...extra});
test("pulling a side of a box changes its size and keeps the other side in place",()=>{
  let r=m.pushPull({features:[box]},face("B/x+",[1,0,0]),5);assert.equal(r.doc.features[0].shape.width,65);
  r=m.pushPull({features:[box]},face("B/x-",[-1,0,0]),5);assert.deepEqual([r.doc.features[0].shape.width,r.doc.features[0].shape.at],[65,[-5,0,0]]);
  r=m.pushPull({features:[box]},face("B/z+",[0,0,1]),-25);assert.ok(r.error);
});
test("the floor of a pocket moves with the solid side of the face",()=>{
  const cut={id:"P",op:"cut",shape:{type:"box",width:10,depth:10,height:5,at:[5,5,15]}};
  // the floor is the lower side of the tool, but the solid looks upwards there
  const r=m.pushPull({features:[box,cut]},face("P/z-",[0,0,1]),2);assert.deepEqual([r.doc.features[1].shape.height,r.doc.features[1].shape.at],[3,[5,5,17]]);
});
test("other faces get an own step",()=>{
  const r=m.pushPull({features:[box,{id:"T",op:"translate",delta:[1,0,0]}]},face("B/x+",[1,0,0]),5);
  assert.deepEqual(r.doc.features[2],{id:"Move1",op:"push_pull",face:"B/x+",distance:5});
});
test("plane coordinates go both ways",()=>{
  for(const p of Object.values(m.WORLD))assert.deepEqual(m.toPlane(p,m.fromPlane(p,[3,4],7)).map(v=>m.round(v)),[3,4]);
});
test("formulas and numbers",()=>{assert.deepEqual(m.readValue("=w/2"),{$expr:"w/2"});assert.equal(m.readValue("3.5"),3.5);assert.equal(m.readValue("3,,"),undefined);assert.equal(m.readValue(""),undefined)});
test("rectangles are recognised, other shapes are not",()=>{
  assert.deepEqual(m.asRectangle(m.rectangle([5,8],[1,2])),{x:1,y:2,w:4,h:6});assert.equal(m.asRectangle({points:[[0,0],[4,0],[5,4],[0,4]]}),null);
});
test("dependent steps are found",()=>{assert.deepEqual(m.usersOf({features:[box,{id:"F",op:"fillet",edges:[["B/x+","B/z+"]]},{id:"B2",op:"add"}]},"B"),["F"])});
test("a flat slot removes its exact volume",()=>{
  const s=new Stock([0,0,0],[60,40,20],240000),v=s.cut([15,20,12],[45,20,12],5);
  assert.ok(Math.abs(v-(30*10+Math.PI*25)*8)<.01*v,String(v));
});
test("a ball slot removes its exact volume",()=>{
  const s=new Stock([0,0,0],[60,40,20],240000),v=s.cut([-10,20,15],[70,20,15],5,true);
  assert.ok(Math.abs(v-60*Math.PI*25/2)<.01*v,String(v));
});
test("jumping back gives the same material as playing forward",()=>{
  const moves=Array.from({length:900},(_,i)=>({kind:"cut",end:[(i*7)%60,(i*11)%40,20-i/90],feed:600,tool:1})),plan={start:[0,0,30],moves},tools={1:{diameter_mm:6,kind:"flat_end"}};
  const a=new Playback(plan,tools,new Stock([0,0,0],[60,40,20],10000)),b=new Playback(plan,tools,new Stock([0,0,0],[60,40,20],10000));
  a.seek(a.length);a.seek(a.length*.41);b.seek(b.length*.41);assert.deepEqual(a.stock.z,b.stock.z);
  assert.deepEqual(moveAt([0,1,3],2),{index:1,share:.5});
});
