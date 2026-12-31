/* Strength and heat page: choose faces for supports, loads and temperatures, calculate, and read the result on the part. */
import React,{useCallback,useEffect,useMemo,useRef,useState} from "react";
import {ResultStage} from "./resultStage.js";
import {COLORS} from "./stage.js";
import * as R from "./result.js";
import * as M from "./model.js";
import {partOf} from "./assembly.js";
import {useStage} from "./useStage.jsx";
import {useFlow} from "./useFlow.jsx";
import {PartSearch} from "./PartSearch.jsx";
import {EstimatePanel} from "./LearnedPanels.jsx";
import {PipelineStrip} from "../PipelineStrip.jsx";
import {Icon,Tool,Group,Num,Pick,ViewCube,ViewBar,SectionBar,useView,saveFile,fileName,NoStage} from "./shared.jsx";

const GROUP_COLOR={supports:0x2f9e6e,loads:0xd1242f,heat:0xe08a00},ICON={supports:"clamp",loads:"pull",heat:"wave"};
const FIELDS={stress:["Stress","MPa"],movement:["Movement","mm"],safety:["Safety factor",""],temperature:["Temperature","°C"]};
const same=(a,b)=>a.index===b.index;

export function StrengthDesk({req,history,onSave,tabs}){
  const {doc,commit,undo,redo}=history,{host,stage,cube,live,ready,broken}=useStage(ResultStage),study=useMemo(()=>({...R.EMPTY,...doc.study}),[doc.study]),part=useMemo(()=>partOf(doc),[doc]),usable=!!part.features?.length;
  const [view,setView]=useState({mode:"shaded",parallel:false,grid:true,section:null}),[picked,setPicked]=useState([]),[hover,setHover]=useState(null),[chosen,setChosen]=useState(null),[note,setNote]=useState("");
  const [out,setOut]=useState(null),[running,setRunning]=useState(false),[field,setField]=useState("stress"),[scale,setScale]=useState("auto"),[playing,setPlaying]=useState(false),[pin,setPin]=useState(null),[setup,setSetup]=useState(true),[searching,setSearching]=useState(false),[guessing,setGuessing]=useState(false),[materials,setMaterials]=useState([]);
  const partText=useMemo(()=>JSON.stringify(part),[part]),partInput=useMemo(()=>usable?JSON.parse(partText):null,[partText]);
  const scene=useFlow(b=>req("/api/scene",b),partInput),put=useCallback((next,label)=>{setNote("");commit({...doc,study:next},label)},[doc,commit]),row=R.rowsOf(study).find(r=>r.id===chosen),input=useMemo(()=>R.caseOf(part,study),[part,study]),text=JSON.stringify(input),stale=out&&out.text!==text,r=out?.flow.result,lack=R.missing(study);
  useEffect(()=>{req("/api/workflows/cad.material_list",{}).then(q=>setMaterials(q.materials)).catch(e=>setNote(e.message))},[]);

  useEffect(()=>{if(ready&&scene.flow)stage.current.setModel(scene.flow,!stage.current.model)},[scene.flow,ready]);
  useView(stage,view,scene.flow?.properties.bounds_mm,ready);
  /* setup: faces in colour and arrows for the loads */
  useEffect(()=>{
    const s=stage.current;if(!s||!scene.flow)return;s.showPart(setup);if(!setup)return;
    const faces=scene.flow.faces.map((item,index)=>({kind:"face",index,item})),paint=(names,color,strong)=>faces.filter(q=>names?.includes(q.item.name)).map(q=>{const m=s.faceMesh(q.index,s.solidMaterial(color,strong?.85:.55));m.material.polygonOffset=true;m.material.polygonOffsetFactor=-1;m.material.polygonOffsetUnits=-1;return m}),out=[];
    for(const q of R.rowsOf(study))out.push(...paint(q.faces,GROUP_COLOR[R.LIST[q.kind]],q.id===chosen));
    const long=s.radius()*.35;for(const q of study.loads){const v=q.force_n||q.g;for(const f of faces.filter(o=>q.faces?.includes(o.item.name)&&(v||q.kind==="pressure"))){const n=f.item.plane?.normal,d=v&&Math.hypot(...v)?v.map(c=>c/Math.hypot(...v)):n?.map(c=>-c*Math.sign(q.mpa||1));if(!d)continue;const out_=n?M.dot(d,n)>0:false,tip=out_?M.add(f.item.center,d,long):f.item.center,tail=out_?f.item.center:M.add(f.item.center,d,-long);out.push(...s.arrow(tail,tip,GROUP_COLOR.loads))}}
    s.setGhost(out);s.setNotes(row?.faces?[{text:`${row.id}${R.words(row)?`: ${R.words(row)}`:""}`,at:faces.find(q=>row.faces.includes(q.item.name))?.item.center||[0,0,0]}]:[]);
  },[study,chosen,scene.flow,ready,setup]);
  useEffect(()=>{if(ready&&setup)stage.current.mark(picked,hover);else if(ready)stage.current.mark([],null)},[picked,hover,ready,setup,scene.flow]);

  /* result */
  const have=r?{stress:!!r.strength,movement:!!r.strength,safety:!!r.strength,temperature:!!r.heat}:{},limits=useMemo(()=>!r?[0,1]:field==="stress"?[0,r.strength?.peak_stress_mpa||1]:field==="movement"?[0,r.strength?.largest_movement_mm||1]:field==="safety"?[0,r.yield_mpa*R.SAFETY_TOP]:[r.heat?.lowest_c??0,r.heat?.highest_c??1],[r,field]);
  const auto=useMemo(()=>{const v=r?.strength?.largest_movement_mm,b=scene.flow?.properties.dimensions_mm;return v&&b?M.niceStep(Math.max(...b)*.08/v):1},[r]),factor=r?.strength?(scale==="auto"?auto:Number(scale)):0;
  useEffect(()=>{if(!ready)return;if(!r){stage.current.dropResult();return}stage.current.setResult(r.field)},[r,ready]);
  useEffect(()=>{if(!ready||!r)return;if(setup){stage.current.play(false,factor);return}stage.current.setGhost([]);stage.current.paintField(field,...limits);stage.current.play(playing,factor)},[r,field,limits,factor,playing,setup,ready]);
  useEffect(()=>{if(!ready||setup||!r)return;const s=r.strength,spot=field==="stress"||field==="safety"?s?.peak_at_mm:field==="movement"?s?.largest_movement_at_mm:null,notes=[];if(spot&&!playing&&scale!=="auto"&&factor<=1)notes.push({text:`Highest ${value(field,r)}`,at:spot});if(pin)notes.push({text:reading(pin,field,r),at:pin.at});stage.current.setNotes(notes)},[pin,field,setup,r,playing,factor,ready]);

  live.current={
    hover:at=>{if(!setup){setPin(p=>p?.fixed?p:at?stage.current.probe(...at):null);return}setHover(at?stage.current.pick(...at,{edges:false}):null)},
    click:(x,y,e)=>{
      if(!setup){const q=stage.current.probe(x,y);setPin(q&&{...q,fixed:true});return}
      const q=stage.current.pick(x,y,{edges:false});setChosen(null);if(!q){setPicked([]);return}setPicked(p=>{const has=p.some(o=>same(o,q));return e.shiftKey||e.ctrlKey||e.metaKey?(has?p.filter(o=>!same(o,q)):[...p,q]):has&&p.length===1?[]:[q]});
    },
  };
  const names=[...new Set(picked.map(q=>q.item.name))],add=kind=>{const q=R.add(study,kind,names);put(q.study,`Add ${R.KINDS[kind].toLowerCase()}`);setChosen(q.id);setPicked([]);setSetup(true)};
  const run=async()=>{setRunning(true);setNote("");setPlaying(false);setPin(null);try{const flow=await req("/api/pipeline/cad.part_strength",{params:input});setOut({flow,text});setSetup(false);setPicked([]);setChosen(null);if(!flow.result.strength)setField("temperature");else if(field==="temperature"&&!flow.result.heat)setField("stress")}catch(e){setNote(e.message)}finally{setRunning(false)}};
  useEffect(()=>{
    const key=e=>{
      if(/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName))return;const c=e.ctrlKey||e.metaKey,k=e.key.toLowerCase();
      if(c&&k==="z"){e.preventDefault();e.shiftKey?redo():undo()}else if(c&&k==="y"){e.preventDefault();redo()}else if(c&&k==="s"){e.preventDefault();onSave()}else if(c)return;
      else if(k==="escape"){setPicked([]);setChosen(null);setPin(null)}else if((k==="delete"||k==="backspace")&&row){put(R.drop(study,row.id),"Remove");setChosen(null)}else if(k==="f")stage.current?.fit();else if("0123456".includes(k))stage.current?.fit(["iso","top","front","right","back","left","bottom"][Number(k)]);
    };
    window.addEventListener("keydown",key);return()=>window.removeEventListener("keydown",key);
  });
  const Kind=({k,icon,tip,free})=><Tool icon={icon} label={R.KINDS[k]} tip={tip} disabled={running||(!free&&!names.length)} onClick={()=>add(k)}/>;
  const error=note||scene.error,hint=running?"Meshing and solving. This can take a minute.":setup?(names.length?"Choose what happens at the marked faces.":lack?`Click a face, then choose a support or a load. ${lack}`:"Click faces to add more, or choose Run."):"Move over the part to read values. Click to keep one.";
  return <div className="studio">
    <div className="ribbon" role="toolbar" aria-label="Strength tools">{tabs}
      <Group name="Supports"><Kind k="fixed" icon="clamp" tip="The face cannot move"/><Kind k="slide" icon="move" tip="The face can only slide along itself; also a plane of symmetry"/><Kind k="held" icon="grid" tip="Hold the face in chosen directions"/></Group>
      <Group name="Loads"><Kind k="force" icon="pull"/><Kind k="pressure" icon="down"/><Kind k="torque" icon="redo" tip="Torque about a round face"/><Kind k="gravity" icon="download" free/></Group>
      <Group name="Heat"><Kind k="temperature" icon="measure"/><Kind k="convection" icon="wave"/><Kind k="heat" icon="plus"/></Group>
      <Group name="Solve"><Tool icon="play" label="Run" tip={lack||"Mesh the part and solve"} disabled={!!lack||running||!usable} onClick={run}/><Tool icon="wave" label="Improve" tip="Search for better sizes" active={searching} disabled={!study.supports.length||running} onClick={()=>{setGuessing(false);setSearching(!searching)}}/><Tool icon="measure" label="Estimate" tip="Quick estimate while sizes change, learned from solver runs" active={guessing} disabled={!study.supports.length||!study.loads.length||running} onClick={()=>{setSearching(false);setGuessing(!guessing)}}/></Group>
      <Group name="Show"><Tool icon="sketch" label="Setup" active={setup} onClick={()=>setSetup(true)}/><Tool icon="eye" label="Result" active={!setup} disabled={!r} onClick={()=>setSetup(false)}/><Tool icon="camera" label="Picture" onClick={()=>fetch(stage.current.picture()).then(q=>q.blob()).then(b=>saveFile(b,"",fileName(`${doc.name||"part"} ${setup?"setup":field}`,"png")))}/></Group>
    </div>
    <aside className="left" aria-label="Strength case">
      <div className="pad"><MaterialFields study={study} materials={materials} put={put}/></div>
      <ol className="steps">{R.rowsOf(study).map(q=><li key={q.id} className={q.id===chosen?"on":""}><button className="name" onClick={()=>{setChosen(q.id);setPicked([]);setSetup(true)}}><i className={`dot ${R.LIST[q.kind]}`}/><span>{q.id}<small>{R.words(q)||(q.faces||[]).join(", ")}</small></span></button></li>)}</ol>
      {!R.rowsOf(study).length&&<p className="empty">Click a face of the part. Then choose a support or a load.</p>}
      <div className="roll"><Pick label="Mesh" value={study.mesh} options={[["coarse","Coarse, quick"],["medium","Medium"],["fine","Fine, slow"]]} onChange={mesh=>put({...study,mesh},"Mesh")}/><label className="tick"><input type="checkbox" checked={study.check!==false} onChange={e=>put({...study,check:e.target.checked},"Mesh check")}/> Check with a finer mesh</label></div>
    </aside>
    <div className="stage" ref={host}>{broken&&<NoStage/>}<ViewCube stage={stage} camera={cube}/><ViewBar stage={stage} view={view} setView={setView}/>{view.section&&scene.flow&&<SectionBar section={view.section} bounds={scene.flow.properties.bounds_mm} onChange={s=>setView({...view,section:s})}/>}
      {error&&<div className="fault" role="alert"><span>{error}</span><button aria-label="Close message" onClick={()=>setNote("")}><Icon name="close" size={14}/></button></div>}
      {!setup&&r&&<Legend field={field} limits={limits}/>}
      {!setup&&r&&<div className="field-bar" role="toolbar" aria-label="Result">{Object.entries(FIELDS).filter(([k])=>have[k]).map(([k,[t]])=><button key={k} aria-pressed={field===k} onClick={()=>setField(k)}>{t}</button>)}{r.strength&&<><label>Movement shown<select aria-label="Movement shown" value={scale} onChange={e=>setScale(e.target.value)}><option value="auto">{`${R.nice(auto)} × larger`}</option><option value="1">True size</option><option value="0">Not moved</option></select></label><button aria-pressed={playing} onClick={()=>setPlaying(!playing)}><Icon name={playing?"pause":"play"} size={13}/> {playing?"Stop":"Animate"}</button></>}</div>}
      <div className="hint-bar">{hint}</div>{stale&&!setup&&<div className="state wait">Input changed. Run again.</div>}
    </div>
    <aside className="right" aria-label="Properties">
      {searching?<PartSearch {...{req,doc,study,input,commit,close:()=>setSearching(false)}}/>:guessing?<EstimatePanel {...{req,doc,study,input}} close={()=>setGuessing(false)} save={estimate=>put({...study,estimate},"Quick estimate")} use={d=>commit(d,"Change sizes")}/>:
      row?<RowFields row={row} change={v=>put(R.change(study,row.id,v),"Change value")} drop={()=>{put(R.drop(study,row.id),"Remove");setChosen(null)}}/>:
      names.length&&setup?<section><h3>{names.length===1?"Face":`${names.length} faces`}</h3><p className="muted">{names.join(", ")}</p><div className="stack two">{["fixed","slide","force","pressure","temperature","convection"].map(k=><button key={k} onClick={()=>add(k)}>{R.KINDS[k]}</button>)}</div></section>:
      r?<Report r={r} flow={out.flow} stale={stale}/>:<section><h3>Strength and heat</h3><p className="muted">Three steps: hold the part, load it, and choose Run. Hold Shift to mark several faces.</p><p className="muted">Linear theory: small movements, no plastic flow, no contact.</p><button className="primary" disabled={!!lack||running||!usable} onClick={run}>Run</button></section>}
    </aside>
  </div>;
}
const value=(field,r)=>field==="movement"?`${R.nice(r.strength.largest_movement_mm)} mm`:`${R.nice(r.strength.peak_stress_mpa)} MPa`;
const reading=(p,field,r)=>field==="safety"?`Safety factor ${R.nice(r.yield_mpa/p.stress)}`:`${R.nice(p[field])} ${FIELDS[field][1]}`;
function Legend({field,limits}){
  if(field==="safety")return <div className="field-key" aria-label="Legend"><b>Safety factor</b>{[...R.LIMITS].reverse().map(([,t,c])=><span key={t}><i style={{background:R.css(c)}}/>{t}</span>)}</div>;
  const scale=field==="temperature"?R.SCALES.heat:R.SCALES.size,stops=Array.from({length:9},(_,i)=>R.css(scale(i/8))).join(",");
  return <div className="field-key" aria-label="Legend"><b>{FIELDS[field][0]}, {FIELDS[field][1]}</b><div className="ramp"><i style={{background:`linear-gradient(0deg,${stops})`}}/><div>{[1,.75,.5,.25,0].map(t=><span key={t}>{R.nice(limits[0]+(limits[1]-limits[0])*t)}</span>)}</div></div></div>;
}
function MaterialFields({study,materials,put}){
  const own=typeof study.material==="object",now=own?study.material:materials.find(m=>m.id===study.material),[open,setOpen]=useState(false),rows=[["e_gpa","Stiffness (Young)","GPa"],["poisson","Poisson's ratio",""],["yield_mpa","Yield stress","MPa"],["density","Density","kg/m³"],["expansion","Thermal expansion","10⁻⁶/K"],["conductivity","Heat conductivity","W/(m K)"]];
  return <><Pick label="Material" value={own?"own":study.material} options={[...materials.map(m=>[m.id,m.name]),...(own?[["own",study.material.name]]:[])]} onChange={v=>v!=="own"&&put({...study,material:v},"Material")}/>{now&&<button className="link" aria-expanded={open} onClick={()=>setOpen(!open)}>{open?"Hide values":"Show values"}</button>}
    {open&&now&&<>{rows.map(([k,t,u])=><Num key={k} plain label={t} unit={u} min={0} value={now[k]} onChange={v=>{const {id,...m}=now;put({...study,material:{...m,[k]:v,name:own?m.name:`${m.name}, changed`}},"Material value")}}/>)}<p className="muted">Typical values. Use the certificate of your material for a release.</p></>}</>;
}
function RowFields({row,change,drop}){
  const triple=(k,label,unit)=><div className="triple">{row[k].map((v,i)=><Num key={i} plain label={`${label} ${"XYZ"[i]}`} unit={unit} value={v} onChange={q=>change({[k]:row[k].map((o,j)=>j===i?q:o)})}/>)}</div>;
  return <section><h3>{row.id}</h3>{row.faces&&<p className="muted">{row.faces.join(", ")}</p>}{row.force_n&&<>{triple("force_n","Force","N")}<p className="muted">In N. The total force, spread evenly over the marked faces.</p></>}{row.g&&<>{triple("g","Weight","g")}<p className="muted">In g. −1 along Z is normal weight.</p></>}
    {row.mpa!==undefined&&<Num plain label="Pressure on the face" unit="MPa" value={row.mpa} onChange={mpa=>change({mpa})}/>}{row.nm!==undefined&&<Num plain label="Torque about the axis" unit="Nm" value={row.nm} onChange={nm=>change({nm})}/>}{row.w_m2k!==undefined&&<Num plain label="Heat transfer" unit="W/(m² K)" min={.001} value={row.w_m2k} onChange={w_m2k=>change({w_m2k})}/>}{row.celsius!==undefined&&<Num plain label={row.kind==="convection"?"Air temperature":"Temperature"} unit="°C" value={row.celsius} onChange={celsius=>change({celsius})}/>}{row.watts!==undefined&&<Num plain label="Heat into the part" unit="W" value={row.watts} onChange={watts=>change({watts})}/>}
    {row.axes&&["x","y","z"].map(a=><label key={a} className="tick"><input type="checkbox" checked={row.axes.includes(a)} onChange={e=>{const axes=e.target.checked?[...row.axes,a]:row.axes.filter(q=>q!==a);if(axes.length)change({axes})}}/> Held along {a.toUpperCase()}</label>)}<hr/><button className="danger" onClick={drop}><Icon name="trash" size={15}/> Remove</button></section>;
}
function Report({r,flow,stale}){
  const s=r.strength,c=r.mesh_check,line=(t,k,u)=>c?.[k]&&<tr key={k}><td>{t}</td><td>{R.nice(c[k].coarse)}</td><td>{R.nice(c[k].fine)}</td><td>{R.percent(c[k].error)}</td></tr>;
  return <section className={stale?"old":""}><h3>Result</h3>{s&&<><p className={`verdict ${s.safety_factor>=1.5?"better":s.safety_factor<1?"worse":""}`}><b>Safety factor {R.nice(s.safety_factor)}</b>{s.safety_factor<1?"The stress passes the yield stress. The part would deform for good.":s.safety_factor<1.5?"Small reserve against yielding.":"The stress stays below the yield stress."}</p>
    <dl><dt>Highest stress</dt><dd>{R.nice(s.peak_stress_mpa)} MPa</dd>{Math.abs(s.peak_away_mpa-s.peak_stress_mpa)>.01*s.peak_stress_mpa&&<><dt>Away from supports</dt><dd>{R.nice(s.peak_away_mpa)} MPa</dd></>}<dt>Yield stress</dt><dd>{R.nice(r.yield_mpa)} MPa</dd><dt>Largest movement</dt><dd>{R.nice(s.largest_movement_mm)} mm</dd><dt>Mass</dt><dd>{R.nice(r.mass_kg)} kg</dd></dl></>}
    {r.heat&&<dl><dt>Highest temperature</dt><dd>{R.nice(r.heat.highest_c)} °C</dd><dt>Lowest temperature</dt><dd>{R.nice(r.heat.lowest_c)} °C</dd></dl>}
    <h4>How exact is it?</h4>{c?<><table className="compare mesh"><thead><tr><th></th><th>First</th><th>Finer</th><th>Error left</th></tr></thead><tbody>{line("Stress, MPa","peak_stress_mpa")}{line("Beside supports","peak_away_mpa")}{line("Movement, mm","largest_movement_mm")}{c.highest_c&&<tr><td>Heat, °C</td><td>{R.nice(c.highest_c.coarse)}</td><td>{R.nice(c.highest_c.fine)}</td><td>{R.percent(c.highest_c.change)}</td></tr>}</tbody></table>{c.advice&&<p className={c.peak_still_grows?"warn":"muted"}>{c.advice}</p>}</>:<p className="muted">{r.mesh_note||"No second mesh was calculated."}</p>}
    <dl><dt>Elements</dt><dd>{r.mesh.elements.toLocaleString("en-US")}</dd>{s&&<><dt>Force balance</dt><dd>{s.balance_error<1e-6?"closed":R.percent(s.balance_error)}</dd></>}<dt>Time</dt><dd>{R.nice(r.mesh.seconds)} s</dd></dl><PipelineStrip flow={flow}/></section>;
}
