/* Drawing page: the sheet as it is printed. Views are dragged, dimensions are placed by clicking edges and points. */
import React,{useCallback,useEffect,useMemo,useRef,useState} from "react";
import * as D from "./drawing.js";
import * as A from "./assembly.js";
import {PipelineStrip} from "../PipelineStrip.jsx";
import {useFlow} from "./useFlow.jsx";
import {Icon,Tool,Group,Num,Text,Pick,saveFile,fileName} from "./shared.jsx";

const TOOLS={select:"Click a dimension to change it. Drag a view to move it.",dimension:"Click one or two edges, circles or points, then click where the text goes.",datum:"Click an edge or a circle, then the place of the letter.",frame:"Click an edge or a circle, then the place of the frame.",note:"Click a point of the part, then the place of the note."};
const CAP=1/.729;
const Mark=React.memo(({m,on})=>{
  const [w,dash]=D.LINES[m.layer]||[.25],color=on?"#c2560c":m.layer==="label"?"#5b6b78":m.layer==="dimension"?"#1b4f8f":"#111",line={stroke:color,strokeWidth:w,strokeDasharray:dash,fill:"none",strokeLinecap:"round",strokeLinejoin:"round"};
  if(m.t==="line")return <polyline points={m.p.map(p=>p.join(",")).join(" ")} {...line}/>;
  if(m.t==="circle")return <circle cx={m.c[0]} cy={m.c[1]} r={m.r} {...line}/>;
  if(m.t==="fill")return <polygon points={m.p.map(p=>p.join(",")).join(" ")} fill={color}/>;
  if(m.t==="arc"){const [a,b]=m.a.map(v=>v*Math.PI/180),q=t=>[m.c[0]+m.r*Math.cos(t),m.c[1]+m.r*Math.sin(t)];return <path d={`M${q(a)}A${m.r},${m.r},0,${b-a>Math.PI?1:0},1,${q(b)}`} {...line}/>}
  return <text transform={`translate(${m.at}) rotate(${m.angle}) scale(1,-1)`} fontSize={m.size*CAP} textAnchor={m.align} textLength={m.width||undefined} lengthAdjust="spacingAndGlyphs" fill={color}>{m.text}</text>;
});

export function DrawingDesk({req,history,busyTask,onSave,tabs}){
  const {doc,commit,undo,redo}=history,drawing=useMemo(()=>doc.drawing||D.EMPTY(false),[doc.drawing]),box=useRef(null),svg=useRef(null);
  const [tool,setTool]=useState("select"),[picks,setPicks]=useState([]),[hover,setHover]=useState(null),[at,setAt]=useState(null),[chosen,setChosen]=useState(null),[pull,setPull]=useState(null),[view,setView]=useState(null),[pane,setPane]=useState("views");
  const [frame,setFrame]=useState({kind:"position",value_mm:.1,datums:"",modifier:"",diameter:true}),[note,setNote]=useState("Deburr all edges");
  const put=useCallback((next,label)=>commit({...doc,drawing:next},label),[doc,commit]),part=useMemo(()=>A.partOf(doc),[doc]);
  const assembly=useMemo(()=>drawing.subject==="assembly"&&doc.assembly?.components.length?{parts:Object.fromEntries(Object.keys(doc.assembly.parts).map(k=>[k,{document:A.documentOf(doc,k)}])),components:doc.assembly.components,mates:doc.assembly.mates}:null,[drawing.subject,doc]);
  const body=useMemo(()=>({document:part,drawing,...(assembly?{assembly}:{})}),[part,drawing,assembly]),usable=!!part.features?.length;
  const {flow,error,working}=useFlow(b=>req("/api/pipeline/cad.drawing_sheet_live",{params:b}),usable?body:null);
  useEffect(()=>{if(!working)setPull(null)},[working]);
  useEffect(()=>{window.formaDrawing=flow?.result},[flow]);
  const sheet=flow?.result,W=sheet?.sheet.width||420,H=sheet?.sheet.height||297;

  /* zoom and shift of the paper */
  const fit=useCallback(()=>{const b=box.current;if(!b||!b.clientWidth)return;const k=Math.min((b.clientWidth-40)/W,(b.clientHeight-90)/H);setView({k,x:(b.clientWidth-W*k)/2,y:(b.clientHeight-H*k)/2-8})},[W,H]);
  useEffect(()=>{fit();const o=new ResizeObserver(fit);o.observe(box.current);return()=>o.disconnect()},[fit]);
  useEffect(()=>{
    const b=box.current,wheel=e=>{e.preventDefault();const r=b.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,f=Math.exp(-e.deltaY*.0012);setView(v=>{const k=Math.min(Math.max(v.k*f,.3),60),q=k/v.k;return {k,x:x-(x-v.x)*q,y:y-(y-v.y)*q}})};
    b.addEventListener("wheel",wheel,{passive:false});return()=>b.removeEventListener("wheel",wheel);
  },[]);
  const spot=e=>{const r=box.current.getBoundingClientRect();return [(e.clientX-r.left-view.x)/view.k,H-(e.clientY-r.top-view.y)/view.k]};

  /* mouse */
  const down=useRef(null),viewAt=p=>sheet?.views.find(v=>p[0]>=v.box[0]-3&&p[0]<=v.box[2]+3&&p[1]>=v.box[1]-3&&p[1]<=v.box[3]+3);
  const start=e=>{if(!view)return;const p=spot(e),mark=e.target.closest?.("[data-mark]")?.dataset.mark,v=tool==="select"&&!mark&&e.button===0?viewAt(p):null;down.current={p,x:e.clientX,y:e.clientY,view:v,origin:{...view},mark,moved:false};e.currentTarget.setPointerCapture(e.pointerId)};
  const move=e=>{
    if(!view)return;const p=spot(e),d=down.current;setAt(p);
    if(d){if(Math.hypot(e.clientX-d.x,e.clientY-d.y)>4)d.moved=true;if(d.moved)d.view?setPull({id:d.view.id,by:[p[0]-d.p[0],p[1]-d.p[1]]}):setView({...d.origin,x:d.origin.x+e.clientX-d.x,y:d.origin.y+e.clientY-d.y});return}
    setHover(tool!=="select"&&sheet?D.anchorAt(sheet.views,p,9/view.k):null);
  };
  const end=e=>{
    const d=down.current;down.current=null;if(!d||!sheet)return;const p=spot(e);
    if(d.moved){if(d.view){const by=[p[0]-d.p[0],p[1]-d.p[1]];put(D.moveView(drawing,d.view.id,d.view.at.map((q,i)=>q+by[i])),"Move view")}return}
    if(tool==="select"){setChosen(d.mark||null);return}
    const q=D.anchorAt(sheet.views,p,9/view.k),same=q&&picks[0]&&q.view.id===picks[0].view.id;
    if(!picks.length){if(q)setPicks([q]);else if(tool==="note"){put({...drawing,notes:[...(drawing.notes||[]),{id:D.freshNumber(drawing.notes),text:note,place:p.map(v=>Math.round(v*10)/10)}]},"Note")}return}
    if(tool==="dimension"){
      if(picks.length===1&&same&&q.anchor.ref!==picks[0].anchor.ref&&!(q.anchor.kind==="line"&&picks[0].anchor.kind==="circle")){setPicks([picks[0],q]);return}
      if(picks.length===1&&picks[0].anchor.kind==="point")return;
      const next=D.dimension(drawing,picks,p);put(next,"Dimension");setChosen(`dim:${next.dimensions.at(-1).id}`);setPicks([]);return;
    }
    const v=picks[0].view,row={view:v.id,on:picks[0].anchor.ref,...D.placeIn(v,p)};
    if(tool==="datum")put({...drawing,datums:[...(drawing.datums||[]),{letter:D.freshLetter((drawing.datums||[]).map(r=>r.letter)),...row}]},"Datum");
    if(tool==="note")put({...drawing,notes:[...(drawing.notes||[]),{id:D.freshNumber(drawing.notes),text:note,...row}]},"Note");
    if(tool==="frame")put({...drawing,frames:[...(drawing.frames||[]),{id:D.freshNumber(drawing.frames),kind:frame.kind,value_mm:frame.value_mm,...(frame.diameter?{diameter:true}:{}),...(frame.modifier?{modifier:frame.modifier}:{}),datums:frame.datums.toUpperCase().match(/[A-Z]/g)||[],...row}]},"Tolerance");
    setPicks([]);
  };
  const use=t=>{setTool(t);setPicks([]);setChosen(null);setHover(null)};
  const drop=id=>{put(D.removeMark(drawing,id),"Remove mark");setChosen(null)};
  useEffect(()=>{
    const key=e=>{
      if(/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName))return;const c=e.ctrlKey||e.metaKey,k=e.key.toLowerCase();
      if(c&&k==="z"){e.preventDefault();e.shiftKey?redo():undo()}else if(c&&k==="y"){e.preventDefault();redo()}else if(c&&k==="s"){e.preventDefault();onSave()}else if(c)return;
      else if(k==="escape"){picks.length?setPicks([]):use("select")}else if(k==="d")use("dimension");else if(k==="f")fit();else if((k==="delete"||k==="backspace")&&chosen)drop(chosen);
    };
    window.addEventListener("keydown",key);return()=>window.removeEventListener("keydown",key);
  });
  const file=format=>busyTask(async()=>{const r=await req("/api/workflows/cad.drawing_file",{...body,format});saveFile(Uint8Array.from(atob(r.base64),c=>c.charCodeAt(0)),format==="PDF"?"application/pdf":"application/dxf",fileName(`${drawing.title?.number||doc.name||"drawing"}`,format.toLowerCase()))});

  const groups=useMemo(()=>{const g=new Map();for(const m of sheet?.marks||[]){const id=m.id||"";g.set(id,[...(g.get(id)||[]),m])}return [...g]},[sheet]);
  const selected=chosen&&sheet?{...D.rowOf(drawing,chosen),value:sheet.values.find(v=>v.id===chosen)}:null,setSheet=(v,label="Sheet")=>put({...drawing,...v},label),shown=[...picks,...(hover?[hover]:[])];
  const addView=kind=>{const used=drawing.views.map(v=>v.id);let id=kind,n=2;while(used.includes(id))id=`${kind}${n++}`;put({...drawing,views:[...drawing.views,{id,kind,...(kind==="section"?{axis:"y",letter:D.freshLetter(drawing.views.filter(v=>v.kind==="section").map(v=>v.letter))}:{})}]},"Add view")};
  const editView=(id,v)=>put({...drawing,views:drawing.views.map(q=>q.id===id?{...q,...v}:q)},"Change view");
  return <div className="studio">
    <div className="ribbon" role="toolbar" aria-label="Drawing tools">{tabs}
      <Group name="Mark"><Tool icon="move" label="Select" active={tool==="select"} onClick={()=>use("select")}/><Tool icon="measure" label="Dimension" tip="Dimension by clicking (D)" active={tool==="dimension"} disabled={!sheet} onClick={()=>use("dimension")}/><Tool icon="clamp" label="Datum" active={tool==="datum"} disabled={!sheet} onClick={()=>use("datum")}/><Tool icon="section" label="Tolerance" tip="Tolerance of form or place" active={tool==="frame"} disabled={!sheet} onClick={()=>use("frame")}/><Tool icon="sketch" label="Note" active={tool==="note"} disabled={!sheet} onClick={()=>use("note")}/></Group>
      <Group name="History"><Tool small icon="undo" label="Undo" disabled={!history.canUndo} onClick={undo}/><Tool small icon="redo" label="Redo" disabled={!history.canRedo} onClick={redo}/></Group>
      <Group name="View"><Tool icon="fit" label="Fit" tip="Show the whole sheet (F)" onClick={fit}/></Group>
      <Group name="Output"><Tool icon="save" label="Save" onClick={onSave}/><Tool icon="file" label="PDF" tip="Drawing as PDF at true scale" disabled={!sheet} onClick={()=>file("PDF")}/><Tool icon="download" label="DXF" tip="Drawing as DXF at true scale" disabled={!sheet} onClick={()=>file("DXF")}/></Group>
    </div>
    <aside className="left" aria-label="Drawing content">
      <div className="tabs" role="tablist">{[["views","Views"],["marks","Marks"],["title","Title block"]].map(([k,t])=><button key={k} role="tab" aria-selected={pane===k} onClick={()=>setPane(k)}>{t}</button>)}</div>
      {pane==="views"&&<div className="pad">{drawing.views.map(v=><div key={v.id} className="view-row"><div className="value"><b>{D.VIEW_NAMES[v.kind]}{v.kind==="section"?` ${v.letter}–${v.letter}`:""}</b><label className="tick"><input type="checkbox" checked={v.hidden??!["iso","section"].includes(v.kind)} onChange={e=>editView(v.id,{hidden:e.target.checked})}/> Hidden lines</label><button aria-label={`Remove ${D.VIEW_NAMES[v.kind]}`} disabled={drawing.views.length<2} onClick={()=>put({...drawing,views:drawing.views.filter(q=>q!==v)},"Remove view")}><Icon name="trash" size={14}/></button></div>{v.kind==="section"&&<div className="pair"><Pick label="Cut across" value={v.axis} options={[["x","X"],["y","Y"],["z","Z"]]} onChange={axis=>editView(v.id,{axis,at:null})}/><Num label="At" plain value={sheet?.views.find(q=>q.id===v.id)?.section_at??v.at??""} onChange={q=>editView(v.id,{at:q})}/></div>}</div>)}
        <label className="num"><span>Add a view</span><div><select aria-label="Add a view" value="" onChange={e=>e.target.value&&addView(e.target.value)}><option value="">Choose…</option>{Object.entries(D.VIEW_NAMES).map(([k,t])=><option key={k} value={k}>{t}</option>)}</select></div></label></div>}
      {pane==="marks"&&<ol className="steps">{(sheet?.values||[]).map(v=><li key={v.id} className={v.id===chosen?"on":""}><button className="name" onClick={()=>{use("select");setChosen(v.id)}}><Icon name="measure" size={15}/><span>{v.text}<small>{v.id.startsWith("dim:")?"Your dimension":"Automatic"}</small></span></button></li>)}{!sheet?.values.length&&<p className="empty">No dimensions.</p>}</ol>}
      {pane==="title"&&<div className="pad">{[["title","Title"],["number","Number"],["material","Material"],["general_tolerance","General tolerance"],["drawn_by","Drawn by"],["checked_by","Checked by"],["date","Date"],["revision","Revision"]].map(([k,t])=><Text key={k} label={t} value={drawing.title?.[k]||""} onChange={v=>setSheet({title:{...drawing.title,[k]:v}},"Title block")}/>)}</div>}
    </aside>
    <div className={`stage paper ${tool!=="select"?"measure":""}`} ref={box} onPointerDown={start} onPointerMove={move} onPointerUp={end} onPointerLeave={()=>setHover(null)}>
      {view&&<svg ref={svg} width="100%" height="100%" aria-label="Drawing sheet"><g transform={`translate(${view.x},${view.y+H*view.k}) scale(${view.k},${-view.k})`}>
        <rect width={W} height={H} fill="#fff" className="sheet-paper"/>
        {groups.map(([id,rows])=>{const vid=id.startsWith("view:")?id.slice(5):null,own=!vid&&id,moving=pull&&vid===pull.id;return <g key={id} data-mark={own||undefined} className={own?"mark":undefined} transform={moving?`translate(${pull.by})`:undefined}>{own&&<Hit rows={rows}/>}{rows.map((m,i)=><Mark key={i} m={m} on={own&&id===chosen}/>)}</g>})}
        {shown.map((q,i)=>{const a=q.anchor,s={stroke:i<picks.length?"#f08a24":"#1769c2",strokeWidth:2.6/view.k,fill:"none"};return a.kind==="line"?<line key={i} x1={a.a[0]} y1={a.a[1]} x2={a.b[0]} y2={a.b[1]} {...s}/>:<circle key={i} cx={a.p[0]} cy={a.p[1]} r={a.kind==="circle"?a.r:4.5/view.k} {...s}/>})}
        {picks.length>0&&at&&!hover&&<line x1={(picks[0].anchor.p||picks[0].anchor.a)[0]} y1={(picks[0].anchor.p||picks[0].anchor.a)[1]} x2={at[0]} y2={at[1]} stroke="#f08a24" strokeWidth={1/view.k} strokeDasharray={`${4/view.k}`}/>}
      </g></svg>}
      {!usable&&<div className="no-stage"><b>No part yet.</b><p>Draw a part on the page Part first.</p></div>}
      {(error||sheet?.warnings.length>0)&&<div className="fault" role="alert"><div>{error?<span>{error}</span>:sheet.warnings.slice(0,4).map(w=><div key={w}>{w}</div>)}{!error&&sheet.warnings.length>4&&<div>and {sheet.warnings.length-4} more</div>}</div></div>}
      <div className="hint-bar">{working?"Drawing the views…":TOOLS[tool]}</div>
    </div>
    <aside className="right" aria-label="Properties">
      {selected?<section><h3>{selected.value?.text||{datum:"Datum",frame:"Tolerance",note:"Note"}[selected.kind]||"Mark"}</h3>
        {selected.kind==="dim"&&selected.row&&<ToleranceFields row={selected.row} value={selected.value} change={t=>put(D.changeRow(drawing,chosen,{tolerance:t}),"Tolerance")}/>}
        {selected.kind==="note"&&selected.row&&<Text label="Text" value={selected.row.text} onChange={text=>put(D.changeRow(drawing,chosen,{text}),"Note")}/>}
        {selected.kind==="frame"&&selected.row&&<><Num plain label="Value" min={0} value={selected.row.value_mm} onChange={v=>put(D.changeRow(drawing,chosen,{value_mm:v}),"Tolerance")}/><Text label="Datums" value={(selected.row.datums||[]).join(" ")} onChange={v=>put(D.changeRow(drawing,chosen,{datums:v.toUpperCase().match(/[A-Z]/g)||[]}),"Tolerance")}/></>}
        {!selected.row&&<p className="muted">This mark is automatic. Its value comes from the part.</p>}<button className="danger" onClick={()=>drop(chosen)}><Icon name="trash" size={15}/> {selected.row?"Remove":"Leave out"}</button></section>:
      tool==="frame"?<section><h3>New tolerance</h3><Pick label="Kind" value={frame.kind} options={Object.entries(D.FRAME_KINDS)} onChange={kind=>setFrame({...frame,kind,diameter:kind==="position"})}/><Num plain label="Value" min={0} value={frame.value_mm} onChange={v=>setFrame({...frame,value_mm:v})}/><Text label="Datums, for example A B" value={frame.datums} onChange={v=>setFrame({...frame,datums:v})}/><label className="tick"><input type="checkbox" checked={frame.diameter} onChange={e=>setFrame({...frame,diameter:e.target.checked})}/> Round zone (Ø)</label><label className="tick"><input type="checkbox" checked={!!frame.modifier} onChange={e=>setFrame({...frame,modifier:e.target.checked?"M":""})}/> At most material (M)</label><p className="muted">{TOOLS.frame}</p></section>:
      tool==="note"?<section><h3>New note</h3><Text label="Text" value={note} onChange={setNote}/><p className="muted">{TOOLS.note} Click an empty place for a note without an arrow.</p></section>:
      <section><h3>Sheet</h3><Pick label="Shows" value={drawing.subject||"part"} options={[["part","This part"],...(doc.assembly?.components.length?[["assembly","The assembly"]]:[])]} onChange={subject=>setSheet({subject})}/><Pick label="Size" value={drawing.size||"A3"} options={["A4","A3","A2","A1","A0"].map(v=>[v,v])} onChange={size=>setSheet({size,views:drawing.views.map(({place,...v})=>v)})}/><Pick label="Scale" value={String(drawing.scale||"auto")} options={[["auto",sheet&&(!drawing.scale||drawing.scale==="auto")?`Automatic (${ratio(sheet.sheet.scale)})`:"Automatic"],...[10,5,2,1,.5,.2,.1,.05,.02,.01].map(v=>[String(v),ratio(v)])]} onChange={v=>setSheet({scale:v==="auto"?"auto":Number(v)})}/><Pick label="Projection" value={drawing.projection||"first"} options={[["first","First angle (Europe, India)"],["third","Third angle (USA)"]]} onChange={projection=>setSheet({projection,views:drawing.views.map(({place,...v})=>projection==="third"&&v.id==="left"?{...v,id:"right",kind:"right"}:projection==="first"&&v.id==="right"?{...v,id:"left",kind:"left"}:v)})}/>
        {[["auto_size","Overall sizes",true],["auto_holes","Holes",true],["hole_table","Hole table",false],...(drawing.subject==="assembly"?[["parts_list","Parts list",true],["balloons","Position numbers",true]]:[])].map(([k,t,on])=><label key={k} className="tick"><input type="checkbox" checked={drawing[k]??on} onChange={e=>setSheet({[k]:e.target.checked})}/> {t}</label>)}
        {drawing.without?.length>0&&<button onClick={()=>setSheet({without:[]})}>Show {drawing.without.length} left out</button>}{drawing.views.some(v=>v.place)&&<button onClick={()=>setSheet({views:drawing.views.map(({place,...v})=>v)},"Arrange")}>Arrange views</button>}
        {flow&&<PipelineStrip flow={flow}/>}</section>}
    </aside>
  </div>;
}
const ratio=v=>v>=1?`${+v.toFixed(4)}:1`:`1:${+(1/v).toFixed(4)}`;
/** Invisible wider area, so that thin marks are easy to hit. */
function Hit({rows}){return <>{rows.filter(m=>m.t==="line"&&m.layer!=="hatch").map((m,i)=><polyline key={i} points={m.p.map(p=>p.join(",")).join(" ")} stroke="transparent" strokeWidth="3" fill="none"/>)}{rows.filter(m=>m.t==="text").map((m,i)=>{const x=m.align==="start"?0:m.align==="end"?-m.width:-m.width/2;return <rect key={`t${i}`} transform={`translate(${m.at}) rotate(${m.angle})`} x={x-1} y={-1} width={(m.width||4)+2} height={m.size+2} fill="transparent"/>})}</>}
function ToleranceFields({row,value,change}){
  const t=row.tolerance||{},kind=t.kind||"none";
  return <><Pick label="Tolerance" value={kind} options={[["none","None"],["plus_minus","Plus and minus"],["limits","Two limits"],["fit","Fit (ISO 286)"]]} onChange={k=>change(k==="none"?undefined:{plus_minus:{kind:k,value:.1},limits:{kind:k,upper:.1,lower:0},fit:{kind:k,zone:"H7"}}[k])}/>
    {kind==="plus_minus"&&<Num plain label="Plus and minus" min={0} value={t.value} onChange={v=>change({...t,value:v})}/>}{kind==="limits"&&<div className="pair"><Num plain label="Upper" value={t.upper} onChange={v=>change({...t,upper:v})}/><Num plain label="Lower" value={t.lower} onChange={v=>change({...t,lower:v})}/></div>}{kind==="fit"&&<Text label="Zone, for example H7 or g6" value={t.zone} onChange={v=>change({...t,zone:v.trim()})}/>}
    {value&&<p className="muted">Measured on the part: {Number(value.value.toFixed(4))} {value.unit}</p>}</>;
}
