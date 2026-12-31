/* Assembly page: insert parts, relate their faces, drag them, check contact, pull the view apart, count and weigh. */
import React,{useCallback,useEffect,useMemo,useRef,useState} from "react";
import {AssemblyStage} from "./assemblyStage.js";
import {COLORS} from "./stage.js";
import * as A from "./assembly.js";
import {round} from "./model.js";
import {useStage} from "./useStage.jsx";
import {useFlow} from "./useFlow.jsx";
import {MateProposals} from "./LearnedPanels.jsx";
import {PipelineStrip} from "../PipelineStrip.jsx";
import {Icon,Tool,Group,Num,Pick,ViewCube,ViewBar,SectionBar,useView,saveFile,fileName,askFile,readPart,NoStage} from "./shared.jsx";

const n1=(v,d=2)=>Number(v).toLocaleString("en-US",{maximumFractionDigits:d});
const FIRST=0x1769c2,SECOND=0xf08a24;
const scenes=new Map(); // scene of each part document, kept while the page is open

/** Scenes and fingerprints of all parts in use. */
function useParts(req,doc,asm,onError){
  const [state,setState]=useState({}),used=useMemo(()=>[...new Set(asm.components.map(c=>c.part))],[asm.components]);
  const texts=useMemo(()=>Object.fromEntries(used.map(k=>[k,JSON.stringify(A.documentOf(doc,k)||null)])),[used,doc]),mark=JSON.stringify(texts);
  useEffect(()=>{
    let alive=true;
    (async()=>{
      for(const [key,text] of Object.entries(texts))if(!scenes.has(text)){
        try{scenes.set(text,await req("/api/workflows/cad.part_scene",{document:JSON.parse(text)}))}catch(e){if(alive)onError(`${key}: ${e.message}`);return}
      }
      if(alive)setState(Object.fromEntries(Object.entries(texts).map(([k,t])=>[k,scenes.get(t)])));
    })();
    return()=>{alive=false};
  },[mark]);
  return state;
}
/** Call a workflow with fingerprints first; the documents follow only when the service does not know them. */
function useCall(req,doc){
  const live=useRef(doc);live.current=doc;
  return useCallback(async(path,parts,body,wrap)=>{
    const send=rows=>req(path,wrap?{params:{...body,parts:rows}}:{...body,parts:rows});
    try{return await send(Object.fromEntries(Object.entries(parts).map(([k,s])=>[k,{sha256:s.document_sha256}])))}
    catch(e){if(!/not loaded/.test(e.message))throw e;return send(Object.fromEntries(Object.keys(parts).map(k=>[k,{document:A.documentOf(live.current,k)}])))}
  },[req]);
}
const plain=c=>({id:c.id,part:c.part,at:c.at||[0,0,0],turn:c.turn||[0,0,0],...(c.fixed?{fixed:true}:{})});

export function AssemblyDesk({req,history,busyTask,onSave,tabs}){
  const {doc,commit,undo,redo}=history,asm=doc.assembly||A.EMPTY,{host,stage,cube,live,ready,broken}=useStage(AssemblyStage);
  const [error,setError]=useState(""),[view,setView]=useState({mode:"shaded",parallel:false,grid:true,section:null});
  const [chosen,setChosen]=useState(null),[hover,setHover]=useState(null),[picks,setPicks]=useState([]),[mating,setMating]=useState(false),[pane,setPane]=useState("parts"),[explode,setExplode]=useState(0),[stopAt,setStopAt]=useState(false),[touch,setTouch]=useState([]),[saved,setSaved]=useState(null);
  const parts=useParts(req,doc,asm,setError),call=useCall(req,doc),complete=asm.components.length>0&&asm.components.every(c=>parts[c.part]);
  const put=useCallback((next,label)=>commit({...doc,assembly:next},label),[doc,commit]),settled=()=>A.settle(asm,result?.places);

  /* mates are solved again after every change */
  const body=useMemo(()=>complete?JSON.stringify({components:asm.components.map(plain),mates:asm.mates,parts:Object.values(parts).map(p=>p.document_sha256)}):null,[asm,complete,parts]);
  const solved=useFlow(text=>{const {parts:_,...rest}=JSON.parse(text);return call("/api/pipeline/cad.assembly_solve",parts,rest,true)},body),{flow,working}=solved,result=flow?.result;
  useEffect(()=>{if(solved.error){setError(solved.error);return}if(!result)return;setTouch([]);setError(result.solved?"":`These mates do not fit together: ${result.mates.filter(m=>!m.ok).map(m=>m.id).join(", ")}`);stage.current?.setPlaces(result.places)},[flow,solved.error]);

  /* draw all parts when parts or copies change; the camera follows only for a new set */
  const shape=JSON.stringify(asm.components.map(c=>[c.id,c.part]))+JSON.stringify(Object.values(parts).map(p=>p.document_sha256)),count=useRef(0);
  useEffect(()=>{if(!ready)return;stage.current.setAssembly(complete?asm.components.map(c=>({...c,...(result?.places[c.id]||{})})):[],parts,count.current!==asm.components.length);count.current=complete?asm.components.length:0},[shape,ready,complete]);

  const bounds=useMemo(()=>{const b=stage.current?.bounds;return b&&complete?[b.min.toArray(),b.max.toArray()]:null},[result,complete]);
  useView(stage,view,bounds,ready);
  useEffect(()=>{if(ready&&result){stage.current.setPlaces({},explode?result.explode:null,explode);stage.current.trails(result.explode,explode)}},[explode,result,ready]);

  /* colours: chosen part, contact, picked faces */
  const hits=touch.length?touch:(result?.collision_check?.collisions||[]).map(c=>[c.a,c.b]);
  useEffect(()=>{if(!ready)return;stage.current.tint({...(chosen?{[chosen]:0xf6c48e}:{}),...Object.fromEntries(hits.flat().map(k=>[k,0xe58a86]))})},[chosen,JSON.stringify(hits),ready,shape,complete]);
  useEffect(()=>{if(ready)stage.current.markPicks([...picks.map((pick,i)=>({pick,color:i?SECOND:FIRST})),...(hover&&mating?[{pick:hover,color:COLORS.hover}]:[])])},[picks,hover,mating,ready,result]);

  /* dragging: one question at a time, always with the newest pointer place */
  const drag=useRef(null);
  const ask=async()=>{
    const d=drag.current;if(!d||d.busy||!d.target)return;const target=d.target;d.target=null;d.busy=true;
    try{
      const r=await call("/api/workflows/cad.assembly_drag",parts,{components:d.components,mates:asm.mates,component:d.id,grip:d.grip,target,stop_at_contact:stopAt});
      d.components=d.components.map(c=>r.places[c.id]?{...c,...r.places[c.id]}:c);d.places={...d.places,...r.places};stage.current?.setPlaces(r.places);setTouch(r.collisions);setError("");
    }catch(e){setError(e.message)}
    d.busy=false;if(d.target)ask();else d.idle?.();
  };
  live.current={
    hover:at=>setHover(at?stage.current.pick(...at,{edges:mating}):null),
    down:(x,y,e)=>{
      if(e.button!==0||mating||explode||!result)return false;const q=stage.current.pick(x,y,{edges:false}),c=q&&asm.components.find(o=>o.id===q.component);if(!c||c.fixed)return false;
      drag.current={id:c.id,grip:q.local,plane:{origin:q.point,normal:stage.current.camera.getWorldDirection(stage.current.controls.target.clone()).toArray()},components:asm.components.map(o=>plain({...o,...result.places[o.id]})),places:{},from:[x,y],moved:false,busy:false};return true;
    },
    move:(x,y)=>{const d=drag.current;if(!d)return false;if(!d.moved&&Math.hypot(x-d.from[0],y-d.from[1])<4)return true;d.moved=true;d.target=stage.current.onPlane(x,y,d.plane);ask();return true},
    up:()=>{
      const d=drag.current;if(!d)return false;if(!d.moved){drag.current=null;return false}
      const end=()=>{drag.current=null;if(Object.keys(d.places).length)put(A.settle(asm,{...result.places,...d.places}),"Move part");setTouch([])};if(d.busy||d.target)d.idle=end;else end();return true;
    },
    click:(x,y)=>{
      const q=stage.current.pick(x,y,{edges:mating});
      if(mating){if(!q)return;setPicks(p=>p.length===2||!p.length?[q]:p[0].component===q.component?[q]:[p[0],q]);return}
      setChosen(q?q.component:null);
    },
  };

  /* inserting */
  const spot=()=>{const b=stage.current?.bounds;return asm.components.length&&b?[b.max.x+Math.max(b.max.x-b.min.x,20)*.15,b.min.y,b.min.z]:[0,0,0]};
  const add=source=>{const r=A.insert(settled(),source,spot());put(r.asm,"Insert part");setChosen(r.id)};
  const addSelf=()=>add({key:A.SELF,self:true,name:doc.name||"This part"});
  const addDocument=d=>{
    const document=A.partOf({...d,name:d.name||"Part"}),text=JSON.stringify(document),known=Object.entries(asm.parts).find(([,p])=>JSON.stringify(p.document)===text);
    add({key:known?.[0]||A.keyFor(asm,document.name),document,name:document.name});
  };
  const addFile=()=>busyTask(async()=>{const f=await askFile(".step,.stp,.iges,.igs,.brep,.json");if(!f)return;const d=await readPart(req,f);if(!Array.isArray(d.features)||!d.features.length)throw new Error("This file has no part");addDocument({name:f.name.replace(/\.[^.]+$/,""),...d})});
  const openSaved=()=>busyTask(async()=>{const rows=await req("/api/projects"),out=[];for(const r of rows.slice(0,24)){const p=await req(`/api/projects/${r.id}`);if(p.data.features?.length)out.push({id:r.id,revision:r.revision,data:p.data})}setSaved(out)});

  const component=asm.components.find(c=>c.id===chosen),place=component&&(result?.places[chosen]||{at:component.at,turn:component.turn}),free=result?.freedom[chosen];
  const removeIt=id=>{put(A.remove(settled(),[id]),"Remove part");setChosen(null)};
  const saveStep=()=>busyTask(async()=>{
    const base=settled(),r=await req("/api/workflows/cad.step_assembly",{parts:Object.fromEntries(Object.keys(base.parts).map(k=>[k,{document:A.documentOf(doc,k)}])),assembly:{id:`${doc.name||"Assembly"} assembly`,children:base.components.map(c=>{const a=Math.hypot(...(c.turn||[0,0,0]));return {part:c.part,name:c.id,translation:c.at,axis:a?c.turn.map(v=>v/a):[0,0,1],angle_deg:a}})}});
    if(!r.round_trip_ok)throw new Error(`The STEP file differs from the assembly: ${r.differences[0]?.issue}`);
    saveFile(Uint8Array.from(atob(r.step_base64),c=>c.charCodeAt(0)),"model/step",fileName(`${doc.name||"assembly"} assembly`,"step"));
  });
  useEffect(()=>{
    const key=e=>{
      if(/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName))return;const c=e.ctrlKey||e.metaKey,k=e.key.toLowerCase(),s=stage.current;
      if(c&&k==="z"){e.preventDefault();e.shiftKey?redo():undo()}else if(c&&k==="y"){e.preventDefault();redo()}else if(c&&k==="s"){e.preventDefault();onSave()}else if(c)return;
      else if(k==="escape"){setMating(false);setPicks([]);setChosen(null)}else if((k==="delete"||k==="backspace")&&chosen)removeIt(chosen);
      else if(k==="m"){setMating(!mating);setPicks([])}else if(k==="f")s?.fit();else if("0123456".includes(k))s?.fit(["iso","top","front","right","back","left","bottom"][Number(k)]);
    };
    window.addEventListener("keydown",key);return()=>window.removeEventListener("keydown",key);
  });

  const hint=mating?(picks.length===0?"Click a face or an edge of the first part.":picks.length===1?"Click a face or an edge of the second part.":"Choose how the two fit together."):explode?"Set the slider to zero to move parts again.":"Drag a part to move it. It keeps all its mates.";
  const groups=useMemo(()=>{const m=new Map();for(const c of asm.components)m.set(c.part,[...(m.get(c.part)||[]),c]);return [...m]},[asm.components]);
  return <div className="studio">
    <div className="ribbon" role="toolbar" aria-label="Assembly tools">{tabs}
      <Group name="Insert"><Tool icon="box" label="This part" tip="Place the part of this project" disabled={!doc.features?.length} onClick={addSelf}/><Tool icon="open" label="File" tip="Place a part from a STEP, IGES, BREP or project file" onClick={addFile}/><Tool icon="list" label="Saved" tip="Place a part from a saved project" onClick={openSaved}/></Group>
      <Group name="History"><Tool small icon="undo" label="Undo" disabled={!history.canUndo} onClick={undo}/><Tool small icon="redo" label="Redo" disabled={!history.canRedo} onClick={redo}/></Group>
      <Group name="Relate"><Tool icon="clamp" label="Mate" tip="Relate two faces or edges (M)" active={mating} disabled={asm.components.length<2} onClick={()=>{setMating(!mating);setPicks([]);setChosen(null)}}/></Group>
      <Group name="Check"><Tool icon="check" label="Stop at contact" tip="A dragged part stops in front of other parts" active={stopAt} onClick={()=>setStopAt(!stopAt)}/><label className="slide">Pull apart<input type="range" aria-label="Pull apart" min="0" max="1.5" step=".01" value={explode} disabled={!result} onChange={e=>{setExplode(Number(e.target.value));setMating(false)}}/></label></Group>
      <Group name="Output"><Tool icon="save" label="Save" tip="Save a revision (Ctrl+S)" onClick={onSave}/><Tool icon="list" label="Parts list" tip="Parts list for a spreadsheet (CSV)" disabled={!result} onClick={()=>saveFile(A.partsCsv(result.parts_list),"text/csv",fileName(`${doc.name||"assembly"} parts`,"csv"))}/><Tool icon="download" label="STEP" tip="Assembly as a STEP file" disabled={!result} onClick={saveStep}/></Group>
    </div>
    <aside className="left" aria-label="Assembly tree">
      <div className="tabs" role="tablist">{[["parts","Parts"],["mates","Mates"],["list","List"]].map(([k,t])=><button key={k} role="tab" aria-selected={pane===k} onClick={()=>setPane(k)}>{t}{k==="mates"&&result?.mates.some(m=>!m.ok)&&<span className="count">!</span>}</button>)}</div>
      {pane==="parts"&&(groups.length?<ol className="steps">{groups.map(([key,rows])=><PartRows key={key} title={asm.parts[key]?.name||key} rows={rows} chosen={chosen} choose={setChosen} hits={hits.flat()}/>)}</ol>:<p className="empty">Insert a part to start.</p>)}
      {pane==="mates"&&(asm.mates.length?<ol className="steps">{asm.mates.map(m=>{const s=result?.mates.find(q=>q.id===m.id);return <li key={m.id} className={s&&!s.ok?"fault":""}><button className="name" onClick={()=>setChosen(m.b.component)}><Icon name="clamp" size={16}/><span>{m.id}<small>{m.a.component} and {m.b.component}{s&&!s.ok?`, off by ${n1(s.off_mm,3)} mm`:""}</small></span></button>{m.kind!=="angle"&&<button aria-label={`Turn round ${m.id}`} title="Turn round" onClick={()=>put(A.changeMate(settled(),m.id,{aligned:!(m.aligned??s?.aligned)}),"Turn mate round")}><Icon name="mirror" size={15}/></button>}<button aria-label={`Remove ${m.id}`} title="Remove" onClick={()=>put({...settled(),mates:asm.mates.filter(q=>q.id!==m.id)},"Remove mate")}><Icon name="trash" size={15}/></button></li>})}</ol>:<p className="empty">No mates yet. Choose <b>Mate</b> and click two faces.</p>)}
      {pane==="list"&&(result?<PartsList list={result.parts_list}/>:<p className="empty">No parts yet.</p>)}
    </aside>
    <div className={`stage ${mating?"sketch":""}`} ref={host}>{broken&&<NoStage/>}<ViewCube stage={stage} camera={cube}/><ViewBar stage={stage} view={view} setView={setView}/>
      {view.section&&bounds&&<SectionBar section={view.section} bounds={bounds} onChange={s=>setView({...view,section:s})}/>}
      {error&&<div className="fault" role="alert"><span>{error}</span><button aria-label="Close message" onClick={()=>setError("")}><Icon name="close" size={14}/></button></div>}
      <div className="hint-bar">{working||(!complete&&asm.components.length)?"Solving the assembly…":hint}</div>
      {result&&!working&&<div className={`state ${hits.length?"bad":"good"}`}>{hits.length?`${hits.length} ${hits.length===1?"collision":"collisions"}`:result.collision_check.not_checked.length?`${result.collision_check.not_checked.length} pairs not checked`:"No collision"}</div>}
    </div>
    <aside className="right" aria-label="Properties">
      {saved?<section><div className="value"><h3 style={{flex:1}}>Saved projects</h3><button aria-label="Close list" onClick={()=>setSaved(null)}><Icon name="close" size={14}/></button></div>{!saved.length&&<p className="muted">No saved project has a part.</p>}<div className="stack">{saved.map(p=><button key={p.id} className="model" onClick={()=>{addDocument(p.data);setSaved(null)}}><b>{p.data.name||"Part"}</b>Revision {p.revision}</button>)}</div></section>:
      mating?<MatePanel picks={picks} onPick={(kind,value)=>{put(A.addMate(settled(),kind,picks[0],picks[1],value),`Mate: ${A.MATES[kind]}`);setPicks([])}} onDone={()=>{setMating(false);setPicks([])}} hint={hint}>{!picks.length&&complete&&<MateProposals {...{req,asm,parts}} add={(kind,a,b)=>put(A.addMate(settled(),kind,{component:a.component,kind:"face",item:{name:a.face}},{component:b.component,kind:"face",item:{name:b.face}}),`Mate: ${A.MATES[kind]}`)}/>}</MatePanel>:
      component&&place?<section><h3>{component.id}</h3><p className="muted">{component.fixed?"Fixed in space":free?.text}</p>
        <label className="tick"><input type="checkbox" checked={!!component.fixed} onChange={e=>put(A.change(settled(),chosen,{...place,fixed:e.target.checked||undefined}),e.target.checked?"Fix part":"Release part")}/> Fixed</label>
        <div className="triple">{place.at.map((v,i)=><Num key={i} plain label={`At ${"XYZ"[i]}`} value={round(v,3)} onChange={q=>put(A.change(settled(),chosen,{...place,at:place.at.map((o,j)=>j===i?q:o)}),"Move part")}/>)}</div>
        <div className="triple">{place.turn.map((v,i)=><Num key={i} plain unit="°" label={`Turn ${"XYZ"[i]}`} value={round(v,3)} onChange={q=>put(A.change(settled(),chosen,{...place,turn:place.turn.map((o,j)=>j===i?q:o)}),"Turn part")}/>)}</div>
        <Repeat component={component} place={place} req={req} busyTask={busyTask} put={rows=>{const base=settled(),used=new Set(base.components.map(c=>c.id));let k=1;const fresh=()=>{while(used.has(`${asm.parts[component.part]?.name||component.part}-${k}`))k++;const id=`${asm.parts[component.part]?.name||component.part}-${k}`;used.add(id);return id};put({...base,components:[...base.components,...rows.map(r=>({id:fresh(),part:r.part,at:r.at,turn:r.turn,...(component.fixed?{fixed:true}:{})}))]},"Repeat part")}}/>
        <hr/><button className="danger" onClick={()=>removeIt(chosen)}><Icon name="trash" size={15}/> Remove</button></section>:
      <section><h3>Assembly</h3>{result?<><dl><dt>Parts</dt><dd>{result.parts_list.component_count}</dd><dt>Different parts</dt><dd>{result.parts_list.rows.length}</dd><dt>Mates</dt><dd>{asm.mates.length}</dd><dt>Free motions</dt><dd>{result.degrees_of_freedom}</dd><dt>Mass</dt><dd>{result.parts_list.total_mass_kg?`${n1(result.parts_list.total_mass_kg,4)} kg`:"–"}</dd></dl>
        {result.parts_list.without_material.length>0&&<p className="muted">No material: {result.parts_list.without_material.join(", ")}. The mass leaves these out.</p>}
        {result.collision_check.collisions.length>0&&<div className="findings">{result.collision_check.collisions.slice(0,30).map(c=><button key={c.a+c.b} className="finding" onClick={()=>setChosen(c.b)}><b>{c.a} and {c.b}</b>share {n1(c.volume_mm3)} mm³</button>)}</div>}
        <div className="chooser"><PipelineStrip flow={flow}/></div></>:<p className="muted">Place this part, a file or a saved project. The first part is fixed.</p>}</section>}
    </aside>
  </div>;
}
function PartRows({title,rows,chosen,choose,hits}){
  const [open,setOpen]=useState(rows.length<=12),row=c=><li key={c.id} className={`${c.id===chosen?"on":""}${hits.includes(c.id)?" fault":""}`}><button className="name" onClick={()=>choose(c.id)}><Icon name={c.fixed?"clamp":"box"} size={16}/><span>{c.id}{c.fixed&&<small>Fixed</small>}</span></button></li>;
  if(rows.length===1)return row(rows[0]);
  return <><li><button className="name" aria-expanded={open} onClick={()=>setOpen(!open)}><Icon name={open?"up":"down"} size={16}/><span>{title}<small>{rows.length} times</small></span></button></li>{open&&rows.slice(0,200).map(row)}{open&&rows.length>200&&<li className="muted">and {rows.length-200} more</li>}</>;
}
function PartsList({list}){
  return <div className="pad"><table className="compare bom"><thead><tr><th>No.</th><th>Part</th><th>Qty</th><th>Mass, kg</th></tr></thead><tbody>{list.rows.map(r=><tr key={r.position}><td>{r.position}</td><td>{r.name}</td><td>{r.quantity}</td><td>{r.total_mass_kg===null?"–":n1(r.total_mass_kg,4)}</td></tr>)}</tbody></table><p className="muted">Total {n1(list.total_mass_kg,4)} kg</p></div>;
}
function MatePanel({picks,onPick,onDone,hint,children}){
  const kinds=picks.length===2?A.matesFor(...picks):[],[value,setValue]=useState(10),[angle,setAngle]=useState(90),name=q=>`${q.component}, ${q.item.name}`;
  return <section><h3>New mate</h3><p className="muted">{hint}</p><dl className="picks"><dt style={{color:"#1769c2"}}>First</dt><dd>{picks[0]?name(picks[0]):"–"}</dd><dt style={{color:"#b85c00"}}>Second</dt><dd>{picks[1]?name(picks[1]):"–"}</dd></dl>
    {picks.length===2&&!kinds.length&&<p className="warn">These two cannot be related. Choose flat or round faces, or round or straight edges, of two parts.</p>}
    <div className="stack">{kinds.map((k,i)=><div key={k} className="value">{k==="distance"&&<Num plain label="Distance" value={value} onChange={setValue}/>}{k==="angle"&&<Num plain unit="°" label="Angle" value={angle} min={0} onChange={setAngle}/>}<button className={i?"":"primary wide"} onClick={()=>onPick(k,k==="angle"?angle:value)}>{k==="distance"||k==="angle"?"Set":A.MATES[k]}</button></div>)}</div>{children}<hr/><button onClick={onDone}>Finish</button></section>;
}
function Repeat({component,place,req,busyTask,put}){
  const [layout,setLayout]=useState("linear"),[count,setCount]=useState(3),[count2,setCount2]=useState(2),[step,setStep]=useState([30,0,0]),[step2,setStep2]=useState([0,30,0]),[axis,setAxis]=useState("Z"),[centre,setCentre]=useState([0,0,0]);
  const go=()=>busyTask(async()=>{const r=await req("/api/workflows/cad.assembly_repeat",{component:{part:component.part,...place},layout,count,step:layout==="circular"?{X:[1,0,0],Y:[0,1,0],Z:[0,0,1]}[axis]:step,...(layout==="grid"?{count2,step2}:layout==="circular"?{step2:centre}:{})});put(r.copies)});
  const triple=(t,v,set)=><div className="triple">{v.map((q,i)=><Num key={i} plain label={`${t} ${"XYZ"[i]}`} value={q} onChange={w=>set(v.map((o,j)=>j===i?w:o))}/>)}</div>;
  return <><hr/><h4>Repeat</h4><Pick label="Layout" value={layout} options={[["linear","Row"],["grid","Grid"],["circular","Circle"]]} onChange={setLayout}/><Num plain label="Count" unit="" min={1} value={count} onChange={v=>setCount(Math.round(v))}/>
    {layout==="circular"?<><Pick label="Axis" value={axis} options={["X","Y","Z"].map(v=>[v,v])} onChange={setAxis}/>{triple("Centre",centre,setCentre)}</>:triple("Step",step,setStep)}{layout==="grid"&&<><Num plain label="Rows" unit="" min={1} value={count2} onChange={v=>setCount2(Math.round(v))}/>{triple("Row step",step2,setStep2)}</>}<button onClick={go}>Repeat</button></>;
}
