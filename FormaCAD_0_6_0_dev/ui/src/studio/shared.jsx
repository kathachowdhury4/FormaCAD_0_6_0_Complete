/* Small parts used by both screens. */
import React,{useCallback,useEffect,useRef,useState} from "react";
import {readValue,show} from "./model.js";


const P={
  box:"M4 8l8-4 8 4v8l-8 4-8-4zM4 8l8 4 8-4M12 12v8",cylinder:"M5 6c0-1.7 3.1-3 7-3s7 1.3 7 3-3.1 3-7 3-7-1.3-7-3zM5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6",sphere:"M12 3a9 9 0 100 18 9 9 0 000-18zM3 12c0 1.7 4 3 9 3s9-1.3 9-3",cone:"M12 3L4 18c0 1.7 3.6 3 8 3s8-1.3 8-3z",tube:"M5 6c0-1.7 3.1-3 7-3s7 1.3 7 3-3.1 3-7 3-7-1.3-7-3zM9 6c0-.6 1.3-1 3-1s3 .4 3 1-1.3 1-3 1-3-.4-3-1zM5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6",
  sketch:"M4 20l1-4L16 5l3 3L8 19zM14 7l3 3",hole:"M3 9l9-4 9 4-9 4zM3 9v6l9 4 9-4V9M12 7.6a3 1.3 0 100 2.7 3 1.3 0 000-2.7",pull:"M4 14l8 4 8-4-8-4zM12 12V3M8.5 6.5L12 3l3.5 3.5",fillet:"M4 20V12a8 8 0 018-8h8M4 20h16V4",chamfer:"M4 20V11l7-7h9v16z",shell:"M4 6h16v14H4zM8 6v10h8V6",pattern:"M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z",mirror:"M12 3v18M9 7L4 17h5zM15 7l5 10h-5z",
  measure:"M3 16L16 3l5 5L8 21zM7 12l2 2M10 9l2 2M13 6l2 2",section:"M4 8l8-4 8 4v8l-8 4-8-4zM12 4v16",undo:"M9 7L4 12l5 5M4 12h10a5 5 0 010 10h-2",redo:"M15 7l5 5-5 5M20 12H10a5 5 0 000 10h2",save:"M5 4h11l3 3v13H5zM8 4v5h7V4M8 20v-6h8v6",open:"M3 7h6l2 2h10v10H3z",file:"M6 3h8l4 4v14H6zM14 3v4h4",download:"M12 4v11M7.5 11L12 15.5 16.5 11M5 20h14",fit:"M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",eye:"M2 12s3.6-6 10-6 10 6 10 6-3.6 6-10 6S2 12 2 12zM12 9a3 3 0 100 6 3 3 0 000-6z",off:"M4 4l16 16M2 12s3.6-6 10-6c2 0 3.700.6 5.100 1.400M22 12s-3.600 6-10 6c-2 0-3.700-.6-5.100-1.400",up:"M6 14l6-6 6 6",down:"M6 10l6 6 6-6",trash:"M5 7h14M9 7V4h6v3M7 7l1 13h8l1-13",play:"M7 4l13 8-13 8z",pause:"M7 4h3v16H7zM14 4h3v16h-3z",start:"M6 5v14M19 5L9 12l10 7z",end:"M18 5v14M5 5l10 7-10 7z",plus:"M12 5v14M5 12h14",close:"M6 6l12 12M18 6L6 18",tool:"M9 3h6v7H9zM10 10v9l2 2 2-2v-9",clamp:"M4 20V10h9V5h4v15M4 15h13",check:"M4 12.500l5 5L20 6.500",camera:"M4 8h4l2-3h4l2 3h4v11H4zM12 10.500a3 3 0 100 6 3 3 0 000-6z",list:"M8 6h12M8 12h12M8 18h12M4 6h.01M4 12h.01M4 18h.01",move:"M12 3v18M3 12h18M12 3l-2.500 2.500M12 3l2.500 2.500M12 21l-2.500-2.500M12 21l2.500-2.500M3 12l2.500-2.500M3 12l2.500 2.500M21 12l-2.500-2.500M21 12l-2.500 2.500",rough:"M3 7h18M3 12h14M3 17h9M18 15l3 3-3 3",wave:"M3 15c3-9 6-9 9 0s6 9 9 0",code:"M8 7l-5 5 5 5M16 7l5 5-5 5",grid:"M4 4h16v16H4zM4 10h16M4 15h16M10 4v16M15 4v16"
};
export const Icon=({name,size=18})=><svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.700" strokeLinejoin="round" strokeLinecap="round" aria-hidden="true"><path d={P[name]||P.box}/></svg>;
export const Tool=({icon,label,onClick,active,disabled,tip,small})=><button type="button" className={`tool${active?" on":""}${small?" small":""}`} aria-pressed={active===undefined?undefined:!!active} aria-label={label} title={tip||label} disabled={disabled} onClick={onClick}><Icon name={icon}/>{!small&&<span>{label}</span>}</button>;
export const Group=({name,children})=><div className="tool-group" role="group" aria-label={name}>{children}</div>;

/** Number or formula. Enter or leaving the field applies it; Escape brings the old value back. */
export function Num({label,value,onChange,unit="mm",min,plain,disabled}){
  const [text,setText]=useState(show(value)),[bad,setBad]=useState(false),editing=useRef(false);
  useEffect(()=>{if(!editing.current){setText(show(value));setBad(false)}},[JSON.stringify(value)]);
  const apply=()=>{
    editing.current=false;const v=readValue(text),ok=v!==undefined&&!(plain&&typeof v!=="number")&&!(typeof v==="number"&&min!==undefined&&v<min);
    setBad(!ok);if(ok&&JSON.stringify(v)!==JSON.stringify(value))onChange(v);
  };
  return <label className={`num${bad?" bad":""}`}><span>{label}</span><div><input inputMode="decimal" value={text} disabled={disabled} aria-invalid={bad} onFocus={e=>{editing.current=true;e.target.select()}} onChange={e=>setText(e.target.value)} onBlur={apply} onKeyDown={e=>{e.stopPropagation();if(e.key==="Enter")e.target.blur();if(e.key==="Escape"){setText(show(value));setBad(false);editing.current=false;e.target.blur()}}}/>{unit&&<i>{unit}</i>}</div></label>;
}
export const Text=({label,value,onChange})=>{const [t,setT]=useState(value);useEffect(()=>setT(value),[value]);return <label className="num"><span>{label}</span><div><input value={t} onChange={e=>setT(e.target.value)} onBlur={()=>t!==value&&onChange(t)} onKeyDown={e=>{e.stopPropagation();if(e.key==="Enter")e.target.blur()}}/></div></label>};
export const Pick=({label,value,options,onChange})=><label className="num"><span>{label}</span><div><select value={value} onChange={e=>onChange(e.target.value)}>{options.map(([v,t])=><option key={v} value={v}>{t}</option>)}</select></div></label>;

/** Document with undo and redo. */
export function useHistory(first){
  const [state,setState]=useState({past:[],now:first,next:[]});
  const commit=useCallback((doc,label="Change")=>setState(s=>({past:[...s.past.slice(-79),{doc:s.now,label}],now:doc,next:[]})),[]);
  const reset=useCallback(doc=>setState({past:[],now:doc,next:[]}),[]);
  const undo=useCallback(()=>setState(s=>s.past.length?{past:s.past.slice(0,-1),now:s.past[s.past.length-1].doc,next:[{doc:s.now,label:s.past[s.past.length-1].label},...s.next]}:s),[]);
  const redo=useCallback(()=>setState(s=>s.next.length?{past:[...s.past,{doc:s.now,label:s.next[0].label}],now:s.next[0].doc,next:s.next.slice(1)}:s),[]);
  return {doc:state.now,commit,reset,undo,redo,canUndo:state.past[state.past.length-1]?.label,canRedo:state.next[0]?.label};
}

/** Cube that turns with the camera; its sides are buttons for the standard views. */
export function ViewCube({stage,camera}){
  const ref=useRef(null);
  useEffect(()=>{
    camera.current=c=>{
      const e=c.matrixWorldInverse.elements,m=[e[0],-e[1],e[2],0,-e[4],e[5],-e[6],0,e[8],-e[9],e[10],0,0,0,0,1].map(v=>v.toFixed(5));
      if(ref.current)ref.current.style.transform=`matrix3d(${m})`;
    };
  },[]);
  const side=(view,label,css)=><button type="button" key={view} style={{transform:css}} onClick={()=>stage.current?.fit(view)} aria-label={`${label} view`}>{label}</button>;
  // model axes: x to the right, y away (up on the flat cube), z towards the viewer of the top side
  return <div className="cube"><div ref={ref}>{side("top","Top","translateZ(29px)")}{side("bottom","Bottom","rotateX(180deg) translateZ(29px)")}{side("front","Front","rotateX(-90deg) translateZ(29px)")}{side("back","Back","rotateX(90deg) rotateZ(180deg) translateZ(29px)")}{side("right","Right","rotateY(90deg) rotateZ(-90deg) translateZ(29px)")}{side("left","Left","rotateY(-90deg) rotateZ(90deg) translateZ(29px)")}</div></div>;
}
export function ViewBar({stage,view,setView}){
  return <div className="view-bar" role="toolbar" aria-label="View">
    <Tool small icon="fit" label="Fit" tip="Show everything (F)" onClick={()=>stage.current?.fit()}/><Tool small icon="box" label="3D view" tip="3D view (0)" onClick={()=>stage.current?.fit("iso")}/>
    <select aria-label="Display style" value={view.mode} onChange={e=>setView({...view,mode:e.target.value})}><option value="shaded">Shaded, edges</option><option value="plain">Shaded</option><option value="glass">Transparent</option><option value="wire">Edges only</option></select>
    <button type="button" className="tool small text" aria-pressed={view.parallel} onClick={()=>setView({...view,parallel:!view.parallel})} title="Switch between perspective and parallel view">{view.parallel?"Parallel":"Perspective"}</button>
    <Tool small icon="grid" label="Grid" active={view.grid} onClick={()=>setView({...view,grid:!view.grid})}/><Tool small icon="section" label="Section" tip="Cut the model open" active={!!view.section} onClick={()=>setView({...view,section:view.section?null:{axis:"y",flip:true,at:null}})}/>
  </div>;
}
export function SectionBar({section,bounds,onChange}){
  const k="xyz".indexOf(section.axis),lo=bounds[0][k],hi=bounds[1][k],at=section.at??(lo+hi)/2;
  return <div className="section-bar"><select aria-label="Section direction" value={section.axis} onChange={e=>onChange({...section,axis:e.target.value,at:null})}><option value="x">X</option><option value="y">Y</option><option value="z">Z</option></select><input type="range" aria-label="Section position" min={lo} max={hi} step={(hi-lo)/400||1} value={at} onChange={e=>onChange({...section,at:Number(e.target.value)})}/><b>{at.toFixed(1)} mm</b><button type="button" onClick={()=>onChange({...section,flip:!section.flip})}>Other side</button><button type="button" aria-label="Close section" onClick={()=>onChange(null)}><Icon name="close" size={14}/></button></div>;
}
/** Send the display settings to the stage. */
export function useView(stage,view,bounds,ready){
  useEffect(()=>{stage.current?.setMode(view.mode)},[view.mode,ready]);
  useEffect(()=>{stage.current?.setProjection(view.parallel)},[view.parallel,ready]);
  useEffect(()=>{stage.current?.setGrid(view.grid)},[view.grid,ready]);
  useEffect(()=>{const s=view.section;if(!stage.current)return;const k=s&&"xyz".indexOf(s.axis);stage.current.setSection(s&&bounds?{...s,at:s.at??(bounds[0][k]+bounds[1][k])/2}:null)},[JSON.stringify(view.section),JSON.stringify(bounds),ready]);
}
export function saveFile(data,type,name){const u=URL.createObjectURL(data instanceof Blob?data:new Blob([data],{type})),a=document.createElement("a");a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
export const fileName=(name,ext)=>`${(name||"part").replace(/[^\p{L}\p{N} _-]+/gu," ").trim().slice(0,60)||"part"}.${ext}`;
/** Ask for a file and give back its name, text and base64. */
export function askFile(accept){
  return new Promise(resolve=>{const i=document.createElement("input");i.type="file";i.accept=accept;i.onchange=async()=>{const f=i.files[0];if(!f)return resolve(null);const b=new Uint8Array(await f.arrayBuffer());let s="";for(let k=0;k<b.length;k+=32768)s+=String.fromCharCode(...b.subarray(k,k+32768));resolve({name:f.name,ext:f.name.split(".").pop().toLowerCase(),text:()=>new TextDecoder().decode(b),base64:btoa(s)})};i.click()});
}
const EXCHANGE={step:"step",stp:"step",iges:"iges",igs:"iges",brep:"brep"};
/** Read a project file or a solid of another program as a document. */
export async function readPart(req,file){
  if(file.ext==="json"){const d=JSON.parse(file.text());if(!d||typeof d!=="object")throw new Error("This file holds no project");return d}
  const kind=EXCHANGE[file.ext];if(!kind)throw new Error("Choose a STEP, IGES, BREP or project file");
  return req(`/api/document/${kind}`,{base64:file.base64,name:file.name.replace(/\.[^.]+$/,"")});
}
export const NoStage=()=><div className="no-stage"><b>This browser cannot show 3D.</b><p>Switch on hardware acceleration or WebGL in the browser settings. Lists, values and results work without the picture.</p></div>;

