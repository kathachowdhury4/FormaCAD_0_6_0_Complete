/* Pure functions of the drawing page. */
import {round} from "./model.js";
export const EMPTY=third=>({size:"A3",projection:third?"third":"first",views:["front","top",third?"right":"left","iso"].map(k=>({id:k,kind:k})),title:{}});
export const VIEW_NAMES={front:"Front",top:"Top",left:"Left",right:"Right",back:"Back",bottom:"Bottom",iso:"3D view",section:"Section"};
export const FRAME_KINDS={flatness:"Flatness",straightness:"Straightness",roundness:"Roundness",cylindricity:"Cylindricity",perpendicularity:"Perpendicularity",parallelism:"Parallelism",angularity:"Angularity",position:"Position",profile_surface:"Surface profile",runout:"Runout",total_runout:"Total runout"};
export const LINES={visible:[.5],smooth:[.18],hidden:[.25,"3 1.2"],centre:[.18,"6 1.2 .8 1.2"],cut:[.35,"6 1.2 .8 1.2"],hatch:[.13],dimension:[.18],frame:[.7],frame_thin:[.25],text:[.25],label:[.18]};
const segment=(p,a,b)=>{const d=[b[0]-a[0],b[1]-a[1]],k=Math.min(Math.max(((p[0]-a[0])*d[0]+(p[1]-a[1])*d[1])/(d[0]**2+d[1]**2||1),0),1);return Math.hypot(p[0]-a[0]-k*d[0],p[1]-a[1]-k*d[1])};
/** Anchor below a point of the sheet: the nearest one, with a small advantage for points. */
export function anchorAt(views,p,reach){
  let best=null;
  for(const v of views)for(const a of v.anchors){
    const d=a.kind==="point"?Math.hypot(p[0]-a.p[0],p[1]-a.p[1]):a.kind==="circle"?Math.abs(Math.hypot(p[0]-a.p[0],p[1]-a.p[1])-a.r):segment(p,a.a,a.b),score=d/reach+{point:-.2,circle:0,line:.15}[a.kind];
    if(d<reach&&(!best||score<best.score))best={score,anchor:a,view:v};
  }
  return best&&{anchor:best.anchor,view:best.view};
}
/** Direction of a dimension between two points, chosen by the place of its line. */
export function wayFor(a,b,place){
  const box=k=>[Math.min(a[k],b[k]),Math.max(a[k],b[k])],[x0,x1]=box(0),[y0,y1]=box(1),dx=x1-x0,dy=y1-y0;
  if(dx<1e-3)return "v";if(dy<1e-3)return "h";const insideX=place[0]>x0&&place[0]<x1,insideY=place[1]>y0&&place[1]<y1;
  return insideX&&!insideY?"h":insideY&&!insideX?"v":"along";
}
export const freshNumber=rows=>{const used=new Set((rows||[]).map(r=>r.id));for(let n=1;;n++)if(!used.has(String(n)))return String(n)};
export const freshLetter=rows=>{const used=new Set(rows);for(const c of "ABCDEFGHJKLMNPQRSTUVWXYZ")if(!used.has(c))return c;return "Z"};
/** Place of a mark: relative to the middle of its view, with the size of the view at that time. */
export const placeIn=(v,p)=>({place:p.map((q,i)=>round(q-v.at[i],2)),half:[round((v.box[2]-v.box[0])/2,3),round((v.box[3]-v.box[1])/2,3)]});
/** New dimension from one or two picked anchors and the place of its text on the sheet. */
export function dimension(drawing,picks,place){
  const v=picks[0].view,row={id:freshNumber(drawing.dimensions),view:v.id,on:picks.map(q=>q.anchor.ref),...placeIn(v,place)};
  if(picks.length===2&&picks.every(q=>q.anchor.kind!=="line"))row.way=wayFor(picks[0].anchor.p,picks[1].anchor.p,place);
  return {...drawing,dimensions:[...(drawing.dimensions||[]),row]};
}
const LISTS={dim:"dimensions",datum:"datums",frame:"frames",note:"notes"};
export function rowOf(drawing,id){const [kind,key]=id.split(/:(.*)/),list=LISTS[kind];return list?{kind,list,row:(drawing[list]||[]).find(r=>(r.letter??r.id)===key||r.id===key)}:{kind}}
export function changeRow(drawing,id,values){const {list,row}=rowOf(drawing,id);return {...drawing,[list]:drawing[list].map(r=>r===row?{...r,...values}:r)}}
/** Remove a mark of the user, or leave out an automatic one. */
export function removeMark(drawing,id){const {list,row}=rowOf(drawing,id);return row?{...drawing,[list]:drawing[list].filter(r=>r!==row)}:{...drawing,without:[...(drawing.without||[]),id]}}
export const moveView=(drawing,id,place)=>({...drawing,views:drawing.views.map(v=>v.id===id?{...v,place:place.map(q=>round(q,2))}:v)});
