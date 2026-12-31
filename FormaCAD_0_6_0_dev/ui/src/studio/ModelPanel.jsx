/* Selector on the 3D screens: the core is the default, an upgrade is used only when it is measurably better. */
import React,{useState} from "react";
import {Icon,Num} from "./shared.jsx";
import {PipelineStrip} from "../PipelineStrip.jsx";

const shown=v=>typeof v==="number"?Number(v.toPrecision(5)).toLocaleString("en-US",{maximumSignificantDigits:5}):v===null||v===undefined?"–":typeof v==="object"?Object.entries(v).map(([k,q])=>`${k.replaceAll("_"," ")} ${shown(q)}`).join("; "):String(v);
const Permission=({value,onChange,children})=><label className="tick"><input type="checkbox" checked={value} onChange={e=>onChange(e.target.checked)}/> {children}</label>;
const Verdict=({core,name,reason})=><p className={`verdict ${core?"":"better"}`} role="status"><b>{core?"Core used":`${name} used`}</b>{reason[0].toUpperCase()+reason.slice(1)}.</p>;
const NAMES={core:"Core",depth_1_25:"Deeper cut × 1.25",depth_1_5:"Deeper cut × 1.5",depth_2:"Deeper cut × 2",depth_1_5_step_1_25:"Deeper × 1.5, wider × 1.25"};
const nameOf=r=>NAMES[r.replaceAll(".","_")]||r;

export function StoredModel({req,run}){
  const [words,setWords]=useState(""),[rows,setRows]=useState([]),[model,setModel]=useState(null),[values,setValues]=useState({}),[measured,setMeasured]=useState(""),[allow,setAllow]=useState(false),[out,setOut]=useState(null);
  const find=()=>run(async()=>{const r=await req("/api/workflows/models.search",{words,limit:12});setRows(r.result?.models??r.models);setModel(null);setOut(null)});
  const open=id=>run(async()=>{const r=await req("/api/workflows/models.describe",{model_id:id}),d=r.result??r;setModel(d);setValues(Object.fromEntries((d.inputs||[]).filter(q=>typeof q.reference_value==="number").map(q=>[q.name,q.reference_value])));setOut(null);setMeasured("");setAllow(false)});
  const go=()=>run(async()=>{setOut(await req("/api/pipeline/models.run",{params:{model_id:model.id,inputs:values},try_upgrade:allow,...(measured!==""?{reference:Number(measured)}:{})}))});
  if(!model)return <><div className="row"><input aria-label="Search models" placeholder="shaft in torsion, cooling fin…" value={words} onChange={e=>setWords(e.target.value)} onKeyDown={e=>e.key==="Enter"&&find()}/><button onClick={find}>Search</button></div><div className="findings">{rows.map(m=><button key={m.id} className="model" onClick={()=>open(m.id)}><b>{m.title}</b>{m.family}</button>)}</div></>;
  return <><button onClick={()=>setModel(null)}>Other model</button><h4>{model.title}</h4><p className="muted">{model.equation}</p>
    {(model.inputs||[]).filter(q=>q.name in values).map(q=><Num key={q.name} plain unit="" label={q.range?`${q.name}, ${shown(q.range[0])} to ${shown(q.range[1])}`:q.name} value={values[q.name]} onChange={v=>{setValues({...values,[q.name]:v});setOut(null)}}/>)}
    {model.upgrade_locked||model.has_upgrade===false?<p className="muted">{model.upgrade_locked?model.upgrade_locked[0].toUpperCase()+model.upgrade_locked.slice(1):"No upgrade exists for this solver"}.</p>:<><label className="num"><span>Measured value, if known</span><div><input inputMode="decimal" value={measured} onChange={e=>{setMeasured(e.target.value);setOut(null)}}/></div></label><Permission value={allow} onChange={v=>{setAllow(v);setOut(null)}}>Try the upgrade too</Permission></>}
    <button className="primary" disabled={measured!==""&&!Number.isFinite(Number(measured))} onClick={go}>Run</button>
    {out&&<><Verdict core={out.selected==="core"} name="Upgrade" reason={out.reason}/><dl><dt>Core</dt><dd>{shown((out.core||out.result).core.value)}</dd>{out.comparison.filter(c=>c.route==="upgraded").map(c=><React.Fragment key="u"><dt>Upgrade</dt><dd>{shown(c.value)}</dd></React.Fragment>)}</dl><PipelineStrip flow={out}/></>}</>;
}
export function ProgramChoice({req,run,job,use}){
  const widest=Math.max(1,...(job.tools||[]).map(t=>t.diameter_mm)),[limit,setLimit]=useState(widest),[allow,setAllow]=useState(false),[out,setOut]=useState(null);
  const go=()=>run(async()=>setOut({job,...await req("/api/program/select",{job,max_stepdown_mm:limit,opt_in:allow})}));
  const stale=out&&out.job!==job;
  return <><Num plain label="Largest depth of cut" min={.01} value={limit} onChange={v=>{setLimit(v);setOut(null)}}/><Permission value={allow} onChange={v=>{setAllow(v);setOut(null)}}>Try faster programs too</Permission><button className="primary" onClick={go}>Compare</button>
    {out&&!stale&&<><Verdict core={out.selected==="core"} name={nameOf(out.selected)} reason={out.reason.replace(out.selected,"The new program")}/><table className="compare"><thead><tr><th>Program</th><th>Time, s</th><th>Result</th></tr></thead><tbody>{out.comparison.map(r=><tr key={r.route} className={r.route===out.selected?"on":""}><td>{nameOf(r.route)}</td><td>{r.seconds?Math.round(r.seconds):"–"}</td><td>{r.route===out.selected?"used":r.why||(r.route==="core"?"passes":"not faster than the choice")}</td></tr>)}</tbody></table>{out.selected!=="core"&&<button className="primary" onClick={()=>use(out.selected_job)}>Use this program</button>}</>}</>;
}
export function ModelPanel({req,busyTask,onError,close,job,use}){
  const [working,setWorking]=useState(false),[tab,setTab]=useState(job?"program":"model");
  const run=fn=>busyTask(async()=>{setWorking(true);try{await fn();onError("")}catch(e){onError(e.message)}finally{setWorking(false)}});
  return <section className="chooser" aria-busy={working}><div className="value"><h3 style={{flex:1}}>Model choice</h3><button aria-label="Close model choice" onClick={close}><Icon name="close" size={14}/></button></div>
    {job&&<div className="seg">{[["program","Program"],["model","Calculation"]].map(([k,t])=><button key={k} aria-pressed={tab===k} onClick={()=>setTab(k)}>{t}</button>)}</div>}
    {tab==="program"?<ProgramChoice {...{req,run,job,use}}/>:<StoredModel {...{req,run}}/>}{working&&<p className="muted" role="status">Calculating…</p>}</section>;
}
