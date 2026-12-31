/* Several setups in one job: change between them without losing a line. No drawing here. */
const KEYS=["stock","safe_z","machine","fixtures","operations"],TURN="Setup turn";
const pick=o=>Object.fromEntries(KEYS.filter(k=>k in o).map(k=>[k,o[k]]));
/** All setups with the present lines of the open one. */
export const allSetups=job=>(job.setups||[]).map(s=>s.id===job.setup?{...s,...pick(job)}:s);
export const basePart=part=>part&&{...part,features:part.features.filter(f=>f.id!==TURN)};
/** Part placed as it lies in a setup. */
export const partIn=(part,setup)=>{const p=basePart(part);return setup?.turn?{...p,features:[...p.features,setup.turn]}:p};
/** Open another setup; the lines of the present one are stored. */
export function openSetup(job,id){
  const setups=allSetups(job),next=setups.find(s=>s.id===id);if(!next)return job;
  return {...job,setups,setup:id,part:partIn(job.part,next),...pick(next)};
}
/** Change one line of any setup. */
export function setLine(job,id,index,values){
  const change=ops=>ops.map((o,i)=>i===index?{...o,...values}:o);
  if(id===job.setup||!job.setups)return {...job,operations:change(job.operations)};
  return {...job,setups:job.setups.map(s=>s.id===id?{...s,operations:change(s.operations)}:s)};
}
export function editLines(job,id,fn){
  if(id===job.setup||!job.setups)return {...job,operations:fn(job.operations)};
  return {...job,setups:job.setups.map(s=>s.id===id?{...s,operations:fn(s.operations)}:s)};
}
export const moveLine=(rows,i,d)=>{const r=[...rows],j=i+d;if(j<0||j>=r.length)return rows;[r[i],r[j]]=[r[j],r[i]];return r};
/** Rotation matrix (rows) of the turn of a setup, from part to setup. */
export function turnMatrix(turn){
  if(!turn)return [[1,0,0],[0,1,0],[0,0,1]];
  const n=Math.hypot(...turn.axis),[x,y,z]=turn.axis.map(v=>v/n),a=turn.angle*Math.PI/180,c=Math.cos(a),s=Math.sin(a),t=1-c;
  return [[t*x*x+c,t*x*y-s*z,t*x*z+s*y],[t*x*y+s*z,t*y*y+c,t*y*z-s*x],[t*x*z-s*y,t*y*z+s*x,t*z*z+c]];
}
const FLOATS=t=>{const s=atob(t),b=new Uint8Array(s.length);for(let i=0;i<s.length;i++)b[i]=s.charCodeAt(i);return b.buffer};
export const startStock=start=>start&&{grid:start.grid,top:new Float32Array(FLOATS(start.top)),bottom:new Float32Array(FLOATS(start.bottom))};
export const meshData=m=>({points:new Float32Array(FLOATS(m.vertices)),index:new Uint32Array(FLOATS(m.triangles))});
