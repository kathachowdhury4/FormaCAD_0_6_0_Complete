/* Pure functions of the strength page: cases, colours and texts. */
import {round} from "./model.js";
const mix=(stops,t)=>{const k=Math.min(Math.max(t,0),1)*(stops.length-1),i=Math.min(Math.floor(k),stops.length-2),f=k-i;return stops[i].map((v,j)=>Math.round(v+(stops[i+1][j]-v)*f))};
// colour orders that stay readable with weak colour sight: dark blue to yellow, and dark to light for heat
const SIZE=[[68,1,84],[70,50,127],[54,92,141],[39,127,142],[31,161,135],[74,194,109],[159,218,58],[253,231,37]],HEAT=[[25,35,95],[92,55,140],[165,55,120],[222,80,70],[248,140,50],[253,205,85],[255,250,210]];
export const LIMITS=[[1,"below 1",[190,30,45]],[1.5,"1 to 1.5",[240,130,40]],[3,"1.5 to 3",[250,210,90]],[Infinity,"above 3",[80,165,125]]];
export const SAFETY_TOP=1.25;// the colour range ends at stress = 1.25 x yield
export const SCALES={size:t=>mix(SIZE,t),heat:t=>mix(HEAT,t),safety:t=>LIMITS.find(([q])=>1/(t*SAFETY_TOP)<q)[2]};
export const css=c=>`rgb(${c.join(",")})`;
export const KINDS={fixed:"Fixed",slide:"Sliding",held:"Held",force:"Force",pressure:"Pressure",torque:"Torque",gravity:"Own weight",temperature:"Temperature",convection:"Cooling by air",heat:"Heat source",volume:"Heat inside"};
export const LIST={fixed:"supports",slide:"supports",held:"supports",force:"loads",pressure:"loads",torque:"loads",gravity:"loads",temperature:"heat",convection:"heat",heat:"heat",volume:"heat"};
const START={force:{force_n:[0,0,-1000]},pressure:{mpa:1},torque:{nm:10},gravity:{g:[0,0,-1]},held:{axes:["z"]},temperature:{celsius:80},convection:{w_m2k:25,celsius:20},heat:{watts:10},volume:{watts:10}};
export const EMPTY={material:"steel_s235",supports:[],loads:[],heat:[],mesh:"medium",check:true};
export function add(study,kind,faces){
  const list=LIST[kind],used=new Set([...study.supports,...study.loads,...study.heat].map(r=>r.id));let n=1;while(used.has(`${KINDS[kind]} ${n}`))n++;const id=`${KINDS[kind]} ${n}`;
  return {id,study:{...study,[list]:[...study[list],{id,kind,...(["gravity","volume"].includes(kind)?{}:{faces}),...structuredClone(START[kind]||{})}]}};
}
export const rowsOf=study=>[...study.supports,...study.loads,...study.heat];
const each=(study,fn)=>({...study,supports:fn(study.supports),loads:fn(study.loads),heat:fn(study.heat)});
export const change=(study,id,v)=>each(study,rows=>rows.map(r=>r.id===id?{...r,...v}:r));
export const drop=(study,id)=>each(study,rows=>rows.filter(r=>r.id!==id));
/** Input of the service without the names of the rows. */
export const caseOf=(part,study)=>({document:part,material:study.material,supports:study.supports.map(({id,...r})=>r),loads:study.loads.map(({id,...r})=>r),heat:study.heat.map(({id,...r})=>r),reference_celsius:study.reference??20,mesh:study.mesh,check:study.check!==false});
export const missing=study=>study.loads.length&&!study.supports.length?"Add a support.":!study.supports.length&&!study.heat.length?"Add a support and a load, or a temperature.":study.supports.length&&!study.loads.length&&!study.heat.length?"Add a load.":"";
export function words(r){
  const f=v=>round(v,3);return {fixed:"",slide:"can move along the face",held:`not along ${(r.axes||[]).join(", ").toUpperCase()}`,force:r.force_n&&`${f(Math.hypot(...r.force_n))} N`,pressure:`${r.mpa} MPa`,torque:`${r.nm} Nm`,gravity:`${f(Math.hypot(...(r.g||[0])))} g`,temperature:`${r.celsius} °C`,convection:`${r.w_m2k} W/(m² K), ${r.celsius} °C`,heat:`${r.watts} W`,volume:`${r.watts} W`}[r.kind];
}
/** Values that a search may change: named values first, then plain sizes of the steps. */
export function sizesOf(doc){
  const out=Object.entries(doc.parameters||{}).filter(([,v])=>typeof v==="number").map(([k,v])=>({name:k,path:`parameters.${k}`,value:v}));
  (doc.features||[]).forEach((f,i)=>{for(const [where,o] of [["",f],["shape.",f.shape||{}]])for(const k of ["width","depth","height","radius","top_radius","outer_radius","inner_radius","thickness","distance"])if(typeof o[k]==="number")out.push({name:`${f.id} ${k.replace("_"," ")}`,path:`features.${i}.${where}${k}`,value:o[k]})});
  return out;
}
export const nice=v=>{if(v===null||v===undefined||!Number.isFinite(v))return "–";const a=Math.abs(v);return a!==0&&(a<1e-3||a>=1e6)?v.toExponential(2):Number(v.toPrecision(4)).toLocaleString("en-US",{maximumSignificantDigits:4})};
export const percent=v=>v<.0005?"below 0.05 %":`${Number((100*v).toPrecision(2))} %`;
