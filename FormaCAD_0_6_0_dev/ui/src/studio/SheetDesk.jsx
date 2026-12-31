/* Sheet-metal page: folded part above, flat pattern below. Click an edge to add a flange, a face to add a cut-out. */
import React,{useCallback,useEffect,useMemo,useState} from "react";
import {Stage,COLORS} from "./stage.js";
import * as M from "./model.js";
import * as S from "./sheet.js";
import {useStage} from "./useStage.jsx";
import {useFlow} from "./useFlow.jsx";
import {partOf} from "./assembly.js";
import {PipelineStrip} from "../PipelineStrip.jsx";
import {Icon,Tool,Group,Num,Pick,ViewCube,ViewBar,SectionBar,useView,saveFile,fileName,NoStage} from "./shared.jsx";
const n1=(v,d=2)=>Number(v).toLocaleString("en-US",{maximumFractionDigits:d});

export function SheetDesk({req,history,busyTask,onSave,tabs}){
  const {doc,commit,undo,redo}=history,{host,stage,cube,live,ready,broken}=useStage(Stage),step=(doc.features||[]).find(S.isSheet),shape=step?.shape;
  const [view,setView]=useState({mode:"shaded",parallel:false,grid:true,section:null}),[edge,setEdge]=useState(null),[near,setNear]=useState(null),[chosen,setChosen]=useState(null),[pane,setPane]=useState("parts"),[note,setNote]=useState("");
  const part=useMemo(()=>partOf(doc),[doc]),scene=useFlow(b=>req("/api/scene",b),shape?part:null),input=useMemo(()=>shape?{shape,...(doc.density?{density:Number(doc.density)}:{})}:null,[shape,doc.density]),sheet=useFlow(b=>req("/api/pipeline/cad.sheet_metal_part",{params:b}),input);
  const r=sheet.flow?.result,error=note||sheet.error||scene.error,working=sheet.working||scene.working;
  const put=useCallback((next,label)=>{setNote("");commit(M.replaceFeature(doc,step.id,{...step,shape:next}),label)},[doc,step,commit]);
  const flange=shape?.flanges?.find(f=>f.id===chosen),cut=shape?.cutouts?.find(c=>c.id===chosen),panel=r?.panels.find(p=>p.id===chosen),outer=flange&&panel;

  useEffect(()=>{if(ready)stage.current.setModel(scene.flow,!stage.current.model&&!!scene.flow)},[scene.flow,ready]);
  useView(stage,view,scene.flow?.properties.bounds_mm,ready);
  useEffect(()=>{if(!ready||!scene.flow)return;const faces=scene.flow.faces.map((item,index)=>({kind:"face",index,item}));stage.current.mark(chosen&&!cut?faces.filter(q=>S.panelOf(q.item.name)===chosen):[],null)},[chosen,scene.flow,ready]);
  /* free edges, the chosen edge and the arrow that sets the length of a flange */
  const world=(p,x,y,h=0)=>p.frame.origin.map((o,i)=>o+p.frame.x[i]*x+p.frame.y[i]*y+p.frame.n[i]*h);
  useEffect(()=>{
    const s=stage.current;if(!s||!r)return;const at=q=>edge&&q.on===edge.on&&q.edge===edge.edge,hot=near&&(q=>q.on===near.on&&q.edge===near.edge);
    s.setGhost(r.edges.filter(q=>at(q)||hot?.(q)).map(q=>s.line([q.a,q.b],at(q)?COLORS.select:COLORS.hover,{width:at(q)?6:5})));
    s.setHandles(outer?[{id:"height",at:world(panel,panel.outline[1][0]/2,panel.outline[2][1],r.thickness_mm/2),dir:panel.frame.y,color:COLORS.select}]:[]);
    s.setNotes(outer?[{text:`${n1(flange.height)} mm, ${n1(flange.angle??90)}°`,at:world(panel,panel.outline[1][0]/2,panel.outline[2][1]/2)}]:[]);
  },[r,edge,near,outer,ready,scene.flow]);
  const edgeAt=(x,y)=>{
    const s=stage.current;if(!r||!s)return null;let best=null,d=9;
    for(const q of r.edges){const a=s.screen(q.a),b=s.screen(q.b),ux=b[0]-a[0],uy=b[1]-a[1],k=Math.min(Math.max(((x-a[0])*ux+(y-a[1])*uy)/(ux*ux+uy*uy||1),0),1),e=Math.hypot(x-a[0]-ux*k,y-a[1]-uy*k);if(e<d){d=e;best=q}}
    return best;
  };
  live.current={
    hover:at=>setNear(at?edgeAt(...at):null),
    click:(x,y)=>{const q=edgeAt(x,y);if(q){setEdge(q);setChosen(null);return}setEdge(null);const f=stage.current.pick(x,y,{edges:false});setChosen(f?S.panelOf(f.item.name):null)},
    drag:(id,v)=>{const h=Math.max(M.round(Math.round((flange.height+v)*2)/2),.5);live.current.height=h;stage.current.moveHandles(["height"],panel.frame.y.map(q=>q*(h-flange.height)));stage.current.setNotes([{text:`${n1(h)} mm`,at:world(panel,panel.outline[1][0]/2,h)}])},
    dragEnd:()=>{const h=live.current.height;if(h&&h!==flange.height)put(S.changeFlange(shape,chosen,{height:h}),"Flange length")},
  };
  const start=()=>commit(S.sheetProject(),"New sheet part"),addFlange=()=>{const q=S.addFlange(shape,edge,Math.max(20,shape.thickness*10));put(q.shape,"Add flange");setEdge(null);setChosen(q.id)},addCut=round=>{const q=S.addCutout(shape,panel||r.panels[0],round);put(q.shape,"Add cut-out");setChosen(q.id)},drop=()=>{put(cut?{...shape,cutouts:shape.cutouts.filter(c=>c.id!==chosen)}:S.removeFlange(shape,chosen),"Remove");setChosen(null)};
  const file=()=>busyTask(async()=>{const q=await req("/api/workflows/cad.flat_pattern_file",{shape});saveFile(Uint8Array.from(atob(q.base64),c=>c.charCodeAt(0)),"application/dxf",fileName(`${doc.name||"sheet"} flat`,"dxf"))});
  useEffect(()=>{
    const key=e=>{
      if(/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName))return;const c=e.ctrlKey||e.metaKey,k=e.key.toLowerCase();
      if(c&&k==="z"){e.preventDefault();e.shiftKey?redo():undo()}else if(c&&k==="y"){e.preventDefault();redo()}else if(c&&k==="s"){e.preventDefault();onSave()}else if(c)return;
      else if(k==="escape"){setEdge(null);setChosen(null)}else if((k==="delete"||k==="backspace")&&(flange||cut))drop();else if(k==="f")stage.current?.fit();else if("0123456".includes(k))stage.current?.fit(["iso","top","front","right","back","left","bottom"][Number(k)]);
    };
    window.addEventListener("keydown",key);return()=>window.removeEventListener("keydown",key);
  });
  const rows=shape?[{id:"base",kind:"Base sheet"},...(shape.flanges||[]).map(f=>({id:f.id,kind:`Flange on ${f.on}`})),...(shape.cutouts||[]).map(c=>({id:c.id,kind:`Cut-out in ${c.on}`,cut:true}))]:[],set=(k,v,t="Change value")=>put({...shape,[k]:v},t);
  return <div className="studio">
    <div className="ribbon" role="toolbar" aria-label="Sheet-metal tools">{tabs}
      <Group name="Start"><Tool icon="file" label="New sheet" tip="Start a new sheet-metal project" onClick={start}/></Group>
      <Group name="History"><Tool small icon="undo" label="Undo" disabled={!history.canUndo} onClick={undo}/><Tool small icon="redo" label="Redo" disabled={!history.canRedo} onClick={redo}/></Group>
      <Group name="Shape"><Tool icon="pull" label="Flange" tip="Fold a flange at the chosen edge" disabled={!edge} onClick={addFlange}/><Tool icon="hole" label="Round cut-out" disabled={!r} onClick={()=>addCut(true)}/><Tool icon="box" label="Square cut-out" disabled={!r} onClick={()=>addCut(false)}/></Group>
      <Group name="Output"><Tool icon="save" label="Save" onClick={onSave}/><Tool icon="download" label="Flat DXF" tip="Flat pattern for cutting and bending" disabled={!r} onClick={file}/></Group>
    </div>
    <aside className="left" aria-label="Sheet parts"><div className="tabs" role="tablist">{[["parts","Parts"],["bends","Bend table"]].map(([k,t])=><button key={k} role="tab" aria-selected={pane===k} onClick={()=>setPane(k)}>{t}</button>)}</div>
      {pane==="parts"?rows.length?<ol className="steps">{rows.map(q=><li key={q.id} className={q.id===chosen?"on":""}><button className="name" onClick={()=>{setEdge(null);setChosen(q.id)}}><Icon name={q.cut?"hole":q.id==="base"?"sketch":"pull"} size={16}/><span>{q.id==="base"?"Base":q.id}<small>{q.kind}</small></span></button></li>)}</ol>:<p className="empty">This project has no sheet-metal part. Choose <b>New sheet</b>.</p>:
      <div className="pad">{r?.bends.length?<table className="compare bends"><thead><tr><th>No.</th><th>Angle</th><th>R</th><th>K</th><th>Allow.</th><th>Deduct.</th></tr></thead><tbody>{r.bends.map(b=><tr key={b.id} className={b.id===chosen?"on":""} onClick={()=>setChosen(b.id)}><td>{b.number}</td><td>{n1(b.angle_deg)}° {b.direction}</td><td>{n1(b.radius_mm)}</td><td>{n1(b.k_factor,3)}</td><td>{n1(b.allowance_mm,3)}</td><td>{n1(b.deduction_mm,3)}</td></tr>)}</tbody></table>:<p className="muted">No bends yet.</p>}<p className="muted">Allowance: flat length of the bend. Deduction: outside lengths minus flat length. All in mm.</p></div>}
    </aside>
    <div className="split"><div className="stage" ref={host}>{broken&&<NoStage/>}<ViewCube stage={stage} camera={cube}/><ViewBar stage={stage} view={view} setView={setView}/>{view.section&&scene.flow&&<SectionBar section={view.section} bounds={scene.flow.properties.bounds_mm} onChange={s=>setView({...view,section:s})}/>}
        {error&&<div className="fault" role="alert"><span>{error}</span></div>}<div className="hint-bar">{working?"Folding the sheet…":edge?"Choose Flange to fold a sheet at this edge.":flange?"Drag the arrow to change the length.":shape?"Click an edge to add a flange. Click a face for a cut-out.":"Choose New sheet to start."}</div></div>
      <FlatPattern r={r} chosen={chosen} choose={id=>{setEdge(null);setChosen(id)}}/></div>
    <aside className="right" aria-label="Properties">{!shape?<section><h3>Sheet metal</h3><p className="muted">A sheet part starts with a flat sheet. Your present part stays in the history; Undo brings it back.</p><button className="primary" onClick={start}>New sheet</button></section>:
      edge?<section><h3>Free edge</h3><dl><dt>On</dt><dd>{edge.on}</dd><dt>Length</dt><dd>{n1(Math.hypot(...edge.a.map((v,i)=>v-edge.b[i])))} mm</dd></dl><button className="primary" onClick={addFlange}>Fold a flange</button></section>:
      flange?<section><h3>{flange.id}</h3><Num plain label="Length" min={.01} value={flange.height} onChange={v=>put(S.changeFlange(shape,chosen,{height:v}),"Flange length")}/><Num plain unit="°" label="Bend angle" min={1} value={flange.angle??90} onChange={v=>put(S.changeFlange(shape,chosen,{angle:v}),"Bend angle")}/><Num plain label="Inner radius" min={.01} value={flange.radius??shape.radius} onChange={v=>put(S.changeFlange(shape,chosen,{radius:v}),"Bend radius")}/>
        <div className="seg" role="group" aria-label="Direction"><button aria-pressed={flange.up!==false} onClick={()=>put(S.changeFlange(shape,chosen,{up:undefined}),"Direction")}>Up</button><button aria-pressed={flange.up===false} onClick={()=>put(S.changeFlange(shape,chosen,{up:false}),"Direction")}>Down</button></div>
        <div className="pair"><Num plain label="Free at start" min={0} value={flange.start??0} onChange={v=>put(S.changeFlange(shape,chosen,{start:v||undefined}),"Flange width")}/><Num plain label="Free at end" min={0} value={flange.end??0} onChange={v=>put(S.changeFlange(shape,chosen,{end:v||undefined}),"Flange width")}/></div><hr/><div className="row"><button onClick={()=>addCut(true)}>Cut-out</button><button className="danger" onClick={drop}><Icon name="trash" size={15}/> Remove</button></div></section>:
      cut?<CutFields cut={cut} change={v=>put(S.changeCutout(shape,chosen,v),"Cut-out")} drop={drop}/>:
      <section><h3>Sheet</h3><Num plain label="Thickness" min={.05} value={shape.thickness} onChange={v=>set("thickness",v)}/><Num plain label="Inner radius of bends" min={.01} value={shape.radius} onChange={v=>set("radius",v)}/><Pick label="Neutral axis" value={shape.k_rule||"fixed"} options={[["fixed","Fixed K factor"],["din6935","Rule of DIN 6935"]]} onChange={v=>set("k_rule",v)}/>{shape.k_rule!=="din6935"&&<Num plain unit="" label="K factor, 0 to 0.5" min={0} value={shape.k_factor??.44} onChange={v=>set("k_factor",v)}/>}
        {!shape.base.points&&<div className="pair"><Num plain label="Base width" min={.1} value={shape.base.width} onChange={v=>set("base",{...shape.base,width:v})}/><Num plain label="Base depth" min={.1} value={shape.base.depth} onChange={v=>set("base",{...shape.base,depth:v})}/></div>}
        {r&&<><hr/><dl><dt>Flat size</dt><dd>{r.flat.size_mm.map(v=>n1(v,3)).join(" × ")} mm</dd><dt>Flat area</dt><dd>{n1(r.flat.area_mm2)} mm²</dd><dt>Cutting length</dt><dd>{n1(r.flat.cut_length_mm)} mm</dd><dt>Bends</dt><dd>{r.bends.length}</dd>{r.mass_kg!==null&&<><dt>Mass</dt><dd>{n1(r.mass_kg,4)} kg</dd></>}</dl>{r.warnings.map(w=><p key={w} className="warn">{w}</p>)}<PipelineStrip flow={sheet.flow}/></>}</section>}</aside>
  </div>;
}
function CutFields({cut,change,drop}){
  const b=cut.points&&S.boxOf(cut.points),to=v=>{const q={...b,...v};change({points:S.box(q.x,q.y,q.w,q.h)})};
  return <section><h3>{cut.id}</h3><p className="muted">In {cut.on}. Places count from the corner where the bend or the base starts.</p>{b?<div className="pair"><Num plain label="Centre 1" value={b.x} onChange={x=>to({x})}/><Num plain label="Centre 2" value={b.y} onChange={y=>to({y})}/><Num plain label="Width" min={.01} value={b.w} onChange={w=>to({w})}/><Num plain label="Height" min={.01} value={b.h} onChange={h=>to({h})}/></div>:<div className="pair"><Num plain label="Centre 1" value={cut.center[0]} onChange={v=>change({center:[v,cut.center[1]]})}/><Num plain label="Centre 2" value={cut.center[1]} onChange={v=>change({center:[cut.center[0],v]})}/><Num plain label="Diameter" min={.01} value={M.round(cut.radius*2)} onChange={v=>change({radius:v/2})}/></div>}<button className="danger" onClick={drop}><Icon name="trash" size={15}/> Remove</button></section>;
}
/** Flat pattern with bend lines; numbers match the bend table. */
function FlatPattern({r,chosen,choose}){
  if(!r)return <div className="flat-pattern"/>;
  const [x0,y0,x1,y1]=r.flat.bounds,w=x1-x0,h=y1-y0,pad=Math.max(w,h)*.09,px=Math.max(w/900,h/230)*1.25,path=p=>`M${p.map(q=>q.join(",")).join("L")}Z`,text=(x,y,t,k,angle=0)=><text key={k} transform={`translate(${x},${y}) rotate(${angle}) scale(1,-1)`} fontSize={12*px} textAnchor="middle" fill="#33444f">{t}</text>;
  return <div className="flat-pattern" aria-label="Flat pattern"><svg width="100%" height="100%" viewBox={`${x0-pad*1.6} ${-y1-pad} ${w+pad*2.6} ${h+pad*2}`} preserveAspectRatio="xMidYMid meet"><g transform="scale(1,-1)">
    <path d={[r.flat.outline,...r.flat.holes].map(path).join("")} fill="#e9eef2" stroke="#1c2a35" strokeWidth={1.6*px} fillRule="evenodd"/>{r.flat.cutouts.map(c=>c.radius?<circle key={c.id} cx={c.center[0]} cy={c.center[1]} r={c.radius} fill="#fff" stroke="#1c2a35" strokeWidth={1.4*px} onClick={()=>choose(c.id)}/>:<path key={c.id} d={path(c.points)} fill="#fff" stroke="#1c2a35" strokeWidth={1.4*px} onClick={()=>choose(c.id)}/>)}
    {r.bends.map(b=>{const [a,e]=b.line,m=[(a[0]+e[0])/2,(a[1]+e[1])/2],on=b.id===chosen;return <g key={b.id} className="bend" onClick={()=>choose(b.id)}><line x1={a[0]} y1={a[1]} x2={e[0]} y2={e[1]} stroke="transparent" strokeWidth={12*px}/><line x1={a[0]} y1={a[1]} x2={e[0]} y2={e[1]} stroke={on?"#f08a24":b.direction==="up"?"#1769c2":"#b3261e"} strokeWidth={(on?3:1.6)*px} strokeDasharray={`${8*px} ${4*px}`}/><circle cx={m[0]} cy={m[1]} r={9*px} fill="#fff" stroke={b.direction==="up"?"#1769c2":"#b3261e"} strokeWidth={px}/>{text(m[0],m[1]-4*px,b.number,"n")}</g>})}
    <g stroke="#5b6b78" strokeWidth={px}><path d={`M${x0},${y0-pad*.55}H${x1}M${x0},${y0-pad*.2}v${-pad*.5}M${x1},${y0-pad*.2}v${-pad*.5}M${x0-pad*.55},${y0}V${y1}M${x0-pad*.2},${y0}h${-pad*.5}M${x0-pad*.2},${y1}h${-pad*.5}`} fill="none"/></g>{text((x0+x1)/2,y0-pad*.5,`${n1(w,3)} mm`,"w")}{text(x0-pad*.62,(y0+y1)/2,`${n1(h,3)} mm`,"h",90)}
  </g></svg><div className="flat-key"><span className="up">Bend up</span><span className="down">Bend down</span></div></div>;
}
