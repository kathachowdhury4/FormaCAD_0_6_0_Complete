import React,{useEffect,useState} from "react";
import {SolverDepthWorkspace} from "./SolverDepthWorkspace.jsx";
import {DesignTools} from "./DesignTools.jsx";
import {PipelineStrip} from "./PipelineStrip.jsx";

export function AdvancedWorkspace({req,Viewport,activeIndustry,product,documentText}){
  const [catalog,setCatalog]=useState([]),[selection,setSelection]=useState(""),[input,setInput]=useState("{}"),[out,setOut]=useState(null),[error,setError]=useState(""),[busy,setBusy]=useState(false),[consent,setConsent]=useState(false);
  const [sector,setSector]=useState(null),[flow,setFlow]=useState(null),[states,setStates]=useState({}),[better,setBetter]=useState(false),[known,setKnown]=useState("");
  const [machineEvidence,setMachineEvidence]=useState(JSON.stringify({plan:null,measurements:null,review:null},null,2)),[machineResult,setMachineResult]=useState(null);
  const [benchmarkPack,setBenchmarkPack]=useState("{}"),[benchmarkResult,setBenchmarkResult]=useState(null);
  const [gaps,setGaps]=useState(null),[gapFilter,setGapFilter]=useState("all");
  async function run(fn){setBusy(true);setError("");try{await fn()}catch(e){setError(e.message||String(e))}finally{setBusy(false)}}
  async function load(id){setSelection(id);setConsent(false);setOut(null);setFlow(null);setBetter(false);setKnown("");setInput(JSON.stringify(await req("/api/workflows/"+id+"/example"),null,2))}
  useEffect(()=>{run(async()=>{const c=await req("/api/workflows");setCatalog(c);setStates(Object.fromEntries((await req("/api/pipeline")).map(p=>[p.id,p])));if(c.length)await load(c[0].id)})},[]);
  const visible=sector?catalog.filter(x=>sector.routes.some(r=>r.id===x.id)):catalog;
  const groups=[...new Set(visible.map(x=>x.group))];
  useEffect(()=>{setSector(null);setBenchmarkResult(null)},[activeIndustry]);
  async function toggleSector(){
    if(sector){setSector(null);return}
    const scoped=await req("/api/sector-execution/"+activeIndustry);
    setSector(scoped);if(scoped.routes.length)await load(scoped.routes[0].id);
  }
  const ai=selection.startsWith("ai.")||selection==="or.design_space";
  return <div className="advanced-workspace">
    <div className="editor">
      <button disabled={busy||!activeIndustry} onClick={()=>run(toggleSector)}>{sector?"Show all workflows":"Show selected industry workflows"}</button>
      {sector&&<p><strong>{sector.name}</strong> — bounded models. Pending: {sector.remaining_specialist_scope}</p>}
      <label>Engineering workflow</label>
      <select value={selection} disabled={busy} onChange={e=>run(()=>load(e.target.value))}>{groups.map(g=><optgroup label={g} key={g}>{visible.filter(x=>x.group===g).map(x=><option key={x.id} value={x.id}>{x.title}</option>)}</optgroup>)}</select>
      <label>Workflow input (JSON)</label>
      <textarea aria-label="Workflow input" value={input} onChange={e=>setInput(e.target.value)} spellCheck={false}/>
      {ai&&<label className="consent"><input type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/> Enable optional candidate search or advisory ML for this run</label>}
      {!sector&&states[selection]?.upgrade==="available"&&<><label className="consent"><input type="checkbox" checked={better} onChange={e=>setBetter(e.target.checked)}/> Try the upgrade too; use it only if it is measurably better</label>{better&&<><label>Measured or exact value, if known (JSON)</label><input aria-label="Known value" value={known} onChange={e=>setKnown(e.target.value)}/></>}</>}
      {!sector&&states[selection]&&<p className="muted">{states[selection].upgrade==="available"?"Core is the default. An upgrade exists.":states[selection].reason?`${states[selection].reason[0].toUpperCase()}${states[selection].reason.slice(1)}.`:"Core only: no upgrade is registered for this calculation."}</p>}
      <div className="button-row"><button disabled={busy||!selection} onClick={()=>run(()=>load(selection))}>Reset example</button><button className="primary" disabled={busy||!selection} onClick={()=>run(async()=>{const params=JSON.parse(input);if(ai)params.consent=consent;setFlow(null);if(sector){setOut(await req("/api/sector-execution/"+sector.industry+"/"+selection,params));return}const r=await req("/api/pipeline/"+selection,{params,try_upgrade:better,...(known.trim()?{reference:JSON.parse(known)}:{})});setFlow(r);setOut(r.result)})}>{busy?"Working…":"Execute workflow"}</button></div>
      {error&&<div role="alert" className="error">{error}</div>}{flow&&<PipelineStrip flow={flow}/>}
    </div>
    <div className="editor"><button disabled={busy} onClick={()=>run(async()=>setGaps(gaps===null?await req("/api/competitive-gaps"):null))}>{gaps===null?"Show competitive gap backlog":"Hide competitive gap backlog"}</button>
      {gaps!==null&&<><label>Implementation status</label><select value={gapFilter} onChange={e=>setGapFilter(e.target.value)}><option value="all">All capabilities</option><option value="software_complete">Software complete, outside proof needed</option><option value="partial">Partly complete</option><option value="external">Needs licence or physical test</option></select>
      <div className="gap-list">{gaps.filter(g=>gapFilter==="all"||g.status===gapFilter).map(g=><div className="gap-entry" key={g.id}><strong>{g.capability}</strong><span className="gap-status">{g.status}</span><p>{g.remaining}</p>{g.workflow?.split(";").filter(id=>visible.some(o=>o.id===id)).map(id=><button key={id} disabled={busy} onClick={()=>run(()=>load(id))}>Open {id}</button>)}</div>)}</div></>}
    </div>
    {product==="cad"&&<DesignTools req={req} documentText={documentText}/>}
    <SolverDepthWorkspace req={req}/>
    <div className="editor"><details><summary>Independent reference benchmark</summary>
      <p>Run a signed reference pack locally. This does not constitute independently executed qualification.</p>
      <label>Signed benchmark pack (JSON)</label><textarea value={benchmarkPack} onChange={e=>{setBenchmarkPack(e.target.value);setBenchmarkResult(null)}}/>
      <button disabled={busy||!activeIndustry} onClick={()=>run(async()=>setBenchmarkResult(await req("/api/benchmark/"+activeIndustry,{envelope:JSON.parse(benchmarkPack)})))}>Run benchmark pack</button>
      {benchmarkResult&&<pre className="workflow-result">{JSON.stringify(benchmarkResult,null,2)}</pre>}
    </details></div>
    {product==="cam"&&<div className="editor"><details><summary>Physical machine qualification evidence</summary>
      <p>Requires externally signed plan, real measurement records and independent review. Does not operate or release a machine.</p>
      <label>Signed qualification evidence (JSON)</label><textarea value={machineEvidence} onChange={e=>{setMachineEvidence(e.target.value);setMachineResult(null)}}/>
      <button disabled={busy} onClick={()=>run(async()=>setMachineResult(await req("/api/machine-qualification",JSON.parse(machineEvidence))))}>Screen machine qualification evidence</button>
      {machineResult&&<pre className="workflow-result">{JSON.stringify(machineResult,null,2)}</pre>}
    </details></div>}
    {out&&<div className="editor"><label>Computed result</label>{out.mesh&&<div className="viewport"><Viewport product="cad" result={out}/></div>}<pre className="workflow-result">{JSON.stringify(out,null,2)}</pre></div>}
  </div>
}

export function LifecycleWorkspace({req,product,documentText}){
  const [records,setRecords]=useState([]),[selected,setSelected]=useState(null),[deps,setDeps]=useState([]),[token,setToken]=useState(""),[evidence,setEvidence]=useState(""),[error,setError]=useState(""),[busy,setBusy]=useState(false),[details,setDetails]=useState(null);
  async function run(fn){setBusy(true);setError("");try{await fn()}catch(e){setError(e.message||String(e))}finally{setBusy(false)}}
  const refresh=async()=>setRecords(await req("/api/pdm"));
  useEffect(()=>{run(refresh)},[]);
  async function transition(new_state){await run(async()=>{const body={aid:selected.id,revision:selected.revision,new_state};if(["released","obsolete"].includes(new_state)){body.reviewer_token=token;body.evidence=evidence}try{setSelected(await req("/api/pdm/transition",body));await refresh()}finally{setToken("")}})}
  async function revision(update){await run(async()=>{const body={kind:product,data:JSON.parse(documentText),dependencies:deps.map(x=>({id:x.id,revision:x.revision,sha256:x.sha}))};if(update){body.artifact_id=selected.id;body.expected=selected.revision}setSelected(await req("/api/pdm/revision",body));setDeps([]);await refresh()})}
  return <div className="advanced-workspace"><div className="editor">
    <label>Engineering artifacts</label>
    <button disabled={busy} onClick={()=>revision(false)}>Create artifact from active model</button>
    {records.map(x=><div className="artifact-row" key={x.id}><button disabled={busy} onClick={()=>run(async()=>{setSelected(await req("/api/pdm/"+encodeURIComponent(x.id)));setDetails(null)})}>{x.kind} · r{x.revision} · {x.state} · {x.id.slice(0,8)}</button><label><input type="checkbox" checked={deps.some(y=>y.id===x.id)} disabled={selected?.id===x.id} onChange={e=>setDeps(d=>e.target.checked?[...d,x]:d.filter(y=>y.id!==x.id))}/> Dependency</label></div>)}
    <button disabled={busy} onClick={()=>run(async()=>setDetails(await req("/api/pdm/audit")))}>Verify audit chain</button>
    {error&&<div className="error" role="alert">{error}</div>}
  </div>{selected&&<div className="editor"><label>{selected.kind} · Revision {selected.revision} · {selected.state}</label><code>{selected.id}</code>
    <div className="button-row"><button disabled={busy||selected.kind!==product} onClick={()=>revision(true)}>New revision from active model</button><button disabled={busy} onClick={()=>run(async()=>setDetails(await req("/api/pdm/"+encodeURIComponent(selected.id)+"/"+selected.revision+"/impact")))}>Dependency impact</button></div>
    {selected.state==="draft"&&<button disabled={busy} onClick={()=>transition("review")}>Submit for review</button>}
    {["review","released"].includes(selected.state)&&<><label>Reviewer token<input type="password" value={token} onChange={e=>setToken(e.target.value)} autoComplete="off"/></label><label>Review evidence SHA-256<input value={evidence} onChange={e=>setEvidence(e.target.value)} pattern="[a-f0-9]{64}"/></label><button disabled={busy||!token||! /^[a-f0-9]{64}$/.test(evidence)} onClick={()=>transition(selected.state==="review"?"released":"obsolete")}>{selected.state==="review"?"Release revision":"Mark obsolete"}</button>{selected.state==="review"&&<button disabled={busy} onClick={()=>transition("draft")}>Return to draft</button>}</>}
    <pre className="workflow-result">{JSON.stringify(selected.dependencies,null,2)}</pre></div>}
    {details&&<pre className="workflow-result">{JSON.stringify(details,null,2)}</pre>}
  </div>
}
