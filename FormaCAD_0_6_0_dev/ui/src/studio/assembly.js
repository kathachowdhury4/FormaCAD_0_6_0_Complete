/* Pure functions on the assembly of a project. No drawing and no requests. */
import {round} from "./model.js";

export const EMPTY={parts:{},components:[],mates:[]};
export const SELF="this";
const KEPT=["name","features","parameters","density","mesh_tolerance"];
/** The part of this project without its assembly, drawing and other pages. */
export const partOf=doc=>Object.fromEntries(KEPT.filter(k=>doc[k]!==undefined&&doc[k]!=="").map(k=>[k,doc[k]]));
export const documentOf=(doc,key)=>{const p=doc.assembly?.parts[key];return key===SELF||p?.self?partOf(doc):p?.document};
export function freshName(used,stem){const s=new Set(used);for(let n=1;;n++)if(!s.has(`${stem}-${n}`))return `${stem}-${n}`}
export const keyFor=(asm,name)=>{const stem=(name||"part").replace(/[^\p{L}\p{N}_-]+/gu," ").trim().slice(0,40)||"part";if(!asm.parts[stem])return stem;for(let n=2;;n++)if(!asm.parts[`${stem} ${n}`])return `${stem} ${n}`};
/** Add a part to the list of parts (once) and place one copy. The first copy is fixed. */
export function insert(asm,{key,document,name,self},at){
  const parts=asm.parts[key]?asm.parts:{...asm.parts,[key]:self?{self:true,name}:{name,document}},id=freshName(asm.components.map(c=>c.id),name||key);
  return {asm:{...asm,parts,components:[...asm.components,{id,part:key,at:at.map(v=>round(v,3)),turn:[0,0,0],...(asm.components.length?{}:{fixed:true})}]},id};
}
export function remove(asm,ids){
  const gone=new Set(ids),components=asm.components.filter(c=>!gone.has(c.id)),used=new Set(components.map(c=>c.part));
  return {parts:Object.fromEntries(Object.entries(asm.parts).filter(([k])=>used.has(k))),components,mates:asm.mates.filter(m=>!gone.has(m.a.component)&&!gone.has(m.b.component))};
}
export const change=(asm,id,values)=>({...asm,components:asm.components.map(c=>c.id===id?{...c,...values}:c)});
/** Write solved places into the project. */
export const settle=(asm,places)=>places?{...asm,components:asm.components.map(c=>places[c.id]&&!c.fixed?{...c,...places[c.id]}:c)}:asm;
export const changeMate=(asm,id,values)=>({...asm,mates:asm.mates.map(m=>m.id===id?{...m,...values}:m)});
export const MATES={coincident:"Touch",concentric:"Same axis",distance:"Distance",angle:"Angle",parallel:"Parallel"};
const sortOf=q=>q.kind==="edge"?(q.item.type==="CIRCLE"?"circle":q.item.type==="LINE"?"axis":null):{PLANE:"plane",CYLINDER:"axis",CONE:"axis",SPHERE:"point"}[q.item.type]||null;
/** Kinds of mate that fit two picked faces or edges, the most usual one first. */
export function matesFor(a,b){
  const s=[sortOf(a),sortOf(b)];if(s.includes(null)||a.component===b.component)return [];
  const [p,q]=[...s].sort();
  if(p==="point"||q==="point")return p===q?["concentric"]:s.includes("plane")?["coincident","distance"]:[];
  if(p==="plane"&&q==="plane")return ["coincident","distance","parallel","angle"];
  if(p==="axis"&&q==="axis")return ["concentric","distance","parallel","angle"];
  if(p==="circle"&&q==="circle")return ["coincident","concentric","distance","parallel","angle"];
  if(p==="circle"&&q==="plane")return ["coincident","distance","parallel","angle"];
  if(p==="axis"&&q==="circle")return ["concentric","distance","parallel","angle"];
  return ["coincident","distance","parallel","angle"];
}
export const endOf=q=>({component:q.component,[q.kind]:q.item.name});
export function addMate(asm,kind,a,b,value){
  const used=asm.mates.map(m=>m.id),stem=MATES[kind];let n=1;while(used.includes(`${stem} ${n}`))n++;
  return {...asm,mates:[...asm.mates,{id:`${stem} ${n}`,kind,a:endOf(a),b:endOf(b),...(["distance","angle"].includes(kind)?{value}:{})}]};
}
/** Parts list as text for a spreadsheet. */
export function partsCsv(list){
  const q=v=>v===null||v===undefined?"":typeof v==="string"?`"${v.replaceAll('"','""')}"`:String(v);
  return ["Position,Part,Quantity,Volume mm3,Density kg/m3,Mass kg,Total mass kg",...list.rows.map(r=>[r.position,r.name,r.quantity,round(r.volume_mm3,3),r.density_kg_m3,r.mass_kg,r.total_mass_kg].map(q).join(","))].join("\r\n")+"\r\n";
}
