/* Pure functions on a sheet-metal step. */
import {freshId,round} from "./model.js";
export const isSheet=f=>f.shape?.type==="sheet_metal";
export const START={type:"sheet_metal",thickness:2,radius:2,k_factor:.44,base:{width:120,depth:80},flanges:[],cutouts:[]};
export const sheetProject=()=>({name:"Sheet part",density:7850,features:[{id:"Sheet1",op:"base",shape:START}]});
export function addFlange(shape,edge,height){const id=freshId([...(shape.flanges||[]),{id:"base"}],"Flange");return {id,shape:{...shape,flanges:[...(shape.flanges||[]),{id,on:edge.on,edge:edge.edge,height,angle:90}]}}}
export const changeFlange=(shape,id,values)=>({...shape,flanges:shape.flanges.map(f=>f.id===id?clean({...f,...values}):f)});
const clean=o=>Object.fromEntries(Object.entries(o).filter(([,v])=>v!==undefined&&v!==null&&v!==""));
/** Remove a flange with everything that stands on it. */
export function removeFlange(shape,id){
  const gone=new Set([id]);for(let n=-1;n!==gone.size;){n=gone.size;for(const f of shape.flanges)if(gone.has(f.on))gone.add(f.id)}
  return {...shape,flanges:shape.flanges.filter(f=>!gone.has(f.id)),cutouts:(shape.cutouts||[]).filter(c=>!gone.has(c.on))};
}
export function addCutout(shape,panel,round_){
  const id=freshId(shape.cutouts||[],"Cut-out"),xs=panel.outline.map(p=>p[0]),ys=panel.outline.map(p=>p[1]),x=round((Math.min(...xs)+Math.max(...xs))/2,2),y=round((Math.min(...ys)+Math.max(...ys))/2,2),s=round(Math.min(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys))/4,1);
  return {id,shape:{...shape,cutouts:[...(shape.cutouts||[]),{id,on:panel.id,...(round_?{center:[x,y],radius:s/2}:{points:box(x,y,s*1.6,s)})}]}};
}
export const box=(x,y,w,h)=>[[x-w/2,y-h/2],[x+w/2,y-h/2],[x+w/2,y+h/2],[x-w/2,y+h/2]].map(p=>p.map(v=>round(v)));
export const boxOf=points=>{const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),w=Math.max(...xs)-Math.min(...xs),h=Math.max(...ys)-Math.min(...ys);return {x:round(Math.min(...xs)+w/2),y:round(Math.min(...ys)+h/2),w:round(w),h:round(h)}};
export const changeCutout=(shape,id,next)=>({...shape,cutouts:shape.cutouts.map(c=>c.id===id?{...c,...next}:c)});
/** Panel that a face name belongs to, for example Sheet1/Flange1-top. */
export const panelOf=name=>/\/(.+?)-(?:top|bottom|edge\d+|cut|bend-inside|bend-outside)(?:\.\d+)?$/.exec(name)?.[1]||null;
