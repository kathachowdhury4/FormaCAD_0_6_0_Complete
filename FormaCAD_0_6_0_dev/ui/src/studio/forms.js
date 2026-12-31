/* Pure functions for sketches that are turned, swept or lofted, and for patterns. */
import {round,loopPoints,asRectangle,rectangle} from "./model.js";
export const DRAWN=["profile","turned","swept","lofted"];
export const FORMS=[["pull","Pull straight"],["turn","Turn about a line"],["path","Follow a path"],["loft","Join outlines"]];
export function boxOf(loops){const p=loops.flatMap(l=>loopPoints(l));if(!p.length)return {x0:0,y0:0,x1:0,y1:0,c:[0,0]};const xs=p.map(q=>q[0]),ys=p.map(q=>q[1]),[x0,x1,y0,y1]=[Math.min(...xs),Math.max(...xs),Math.min(...ys),Math.max(...ys)];return {x0,y0,x1,y1,c:[round((x0+x1)/2),round((y0+y1)/2)]}}
/** First settings of a form for the shapes that are drawn. */
export function start(form,k){
  const b=boxOf(k.loops),size=Math.max(b.x1-b.x0,b.y1-b.y0,1);
  return {form,turn:k.turn||{side:"v",at:round(b.x0),angle:360},path:k.path||[[0,0,round(size*2,1)],[round(size,1),0,round(size*3.5,1)]],smooth:k.smooth??true,sections:k.sections||[{height:round(size*1.5,1),kind:"scaled",scale:.5,dx:0,dy:0}]};
}
/** Outline of a further loft section. */
export function sectionLoop(first,s){
  const {c}=boxOf([first]),at=[c[0]+s.dx,c[1]+s.dy].map(v=>round(v));
  if(s.kind==="circle")return {center:at,radius:s.radius};
  if(s.kind==="rect")return rectangle([at[0]-s.w/2,at[1]-s.h/2],[at[0]+s.w/2,at[1]+s.h/2]);
  if(s.kind==="own")return s.loop;
  return first.points?{points:first.points.map(p=>p.map((v,i)=>round(at[i]+(v-c[i])*s.scale)))}:{center:at,radius:round(first.radius*s.scale)};
}
const sign=k=>k.mode==="cut"?-1:1;
export const axisOf=t=>t.side==="v"?{at:[t.at,0],way:[0,1]}:{at:[0,t.at],way:[1,0]};
/** Path in the coordinates of the sketch: the start is the middle of the outlines. */
export function fullPath(k){const {c}=boxOf(k.loops);return [[...c,0],...k.path.map(p=>[round(c[0]+p[0]),round(c[1]+p[1]),round(sign(k)*p[2])])]}
/** Shape row of a finished sketch. */
export function shapeOf(k){
  if(k.form==="turn")return {type:"turned",loops:k.loops,axis:axisOf(k.turn),angle:k.turn.angle,plane:k.ref};
  if(k.form==="path")return {type:"swept",loops:k.loops,path:fullPath(k),smooth:k.smooth,plane:k.ref};
  return {type:"lofted",loops:k.loops.slice(0,1),sections:k.sections.map(s=>({height:round(sign(k)*s.height),loop:sectionLoop(k.loops[0],s)})),plane:k.ref};
}
/** Settings of the sketch from a stored shape. */
export function formOf(shape,mode){
  const m=mode==="cut"?-1:1;
  if(shape.type==="turned"){const v=Math.abs(shape.axis.way[1])>.5;return {form:"turn",turn:{side:v?"v":"h",at:shape.axis.at[v?0:1],angle:shape.angle}}}
  if(shape.type==="swept"){const [o,...rest]=shape.path;return {form:"path",smooth:shape.smooth!==false,path:rest.map(p=>[round(p[0]-o[0]),round(p[1]-o[1]),round(m*p[2])])}}
  if(shape.type==="lofted"){const {c}=boxOf(shape.loops);return {form:"loft",sections:shape.sections.map(s=>{const b=boxOf([s.loop]),r=asRectangle(s.loop),at={height:round(m*s.height),dx:round(b.c[0]-c[0]),dy:round(b.c[1]-c[1])};return s.loop.radius?{...at,kind:"circle",radius:s.loop.radius}:r?{...at,kind:"rect",w:r.w,h:r.h}:{...at,kind:"own",loop:s.loop}})}}
  return {form:"pull"};
}
/** What is missing before the sketch can be finished. */
export function lacks(k){
  if(!k.loops.length)return "Draw at least one closed shape.";
  if(k.form==="turn"){const b=boxOf(k.loops),[lo,hi]=k.turn.side==="v"?[b.x0,b.x1]:[b.y0,b.y1];if(k.turn.at>lo+1e-6&&k.turn.at<hi-1e-6)return "The line must not cross the shape."}
  if(k.form==="loft"&&k.loops.length>1)return "A loft starts from one shape. Remove the others.";
  return "";
}
/** Lines that show the axis, the path or the further outlines. Points are [u, v, height]. */
export function guides(k){
  const b=boxOf(k.loops),long=Math.max(b.x1-b.x0,b.y1-b.y0,10);
  if(!k.loops.length)return [];
  if(k.form==="turn")return [k.turn.side==="v"?[[k.turn.at,b.y0-long*.4,0],[k.turn.at,b.y1+long*.4,0]]:[[b.x0-long*.4,k.turn.at,0],[b.x1+long*.4,k.turn.at,0]]];
  if(k.form==="path")return [fullPath(k)];
  if(k.form==="loft")return k.sections.map(s=>{const p=loopPoints(sectionLoop(k.loops[0],s),48);return [...p,p[0]].map(q=>[...q,sign(k)*s.height])});
  return [];
}
/** Values of a pattern when its layout changes. */
export function layoutOf(f,layout,size){
  const {pitch,pitch2,count2,axis,origin,step_deg,plane,at,exclude_indices,...rest}=f,step=round(size[0]/5,1)||10;
  if(layout==="linear")return {...rest,layout,count:f.count||3,pitch:pitch||[step,0,0]};
  if(layout==="rectangular")return {...rest,layout,count:f.count||3,pitch:pitch||[step,0,0],count2:count2||2,pitch2:pitch2||[0,step,0]};
  if(layout==="circular")return {...rest,layout,count:f.count||6,origin:origin||[round(size[0]/2),round(size[1]/2),0],axis:axis||[0,0,1]};
  const {count,...plain}=rest;return {...plain,layout:"mirror",plane:plane||"YZ",at:at??round(size[0]/2)};
}
