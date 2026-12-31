import React,{useEffect,useState} from "react";

export function SolverDepthWorkspace({req}){
  const [catalog,setCatalog]=useState([]),[family,setFamily]=useState(""),[problem,setProblem]=useState("{}");
  const [atol,setAtol]=useState("1e-8"),[rtol,setRtol]=useState("0"),[budget,setBudget]=useState(20000),[digits,setDigits]=useState(256);
  const [id,setId]=useState(""),[job,setJob]=useState(null),[history,setHistory]=useState([]),[busy,setBusy]=useState(false),[error,setError]=useState("");
  async function run(fn){setBusy(true);setError("");try{await fn()}catch(e){setError(e.message||String(e))}finally{setBusy(false)}}
  function select(row){setFamily(row.id);setProblem(JSON.stringify(row.example,null,2));setJob(null);setId("");setHistory([])}
  async function load(){const rows=await req("/api/solver-depth/catalogue");setCatalog(rows);if(rows.length)select(rows[0])}
  async function show(j){setJob(j);setId(j.id);setHistory(await req("/api/solver-depth/jobs/"+j.id+"/history?limit=50"))}
  return <div className="editor"><details><summary>Adaptive numerical refinement</summary>
    <p>Refine or resume a mathematical problem. Numerical agreement is not independent qualification; no change is made to the conventional design.</p>
    {!catalog.length?<button disabled={busy} onClick={()=>run(load)}>Load solver families</button>:<>
      <label>Solver family</label><select disabled={busy} value={family} onChange={e=>select(catalog.find(r=>r.id===e.target.value))}>{catalog.map(r=><option key={r.id} value={r.id}>{r.id}</option>)}</select>
      <label>Problem specification (JSON)</label><textarea value={problem} onChange={e=>setProblem(e.target.value)}/>
      <label>Absolute tolerance<input value={atol} onChange={e=>setAtol(e.target.value)}/></label>
      <label>Relative tolerance<input value={rtol} onChange={e=>setRtol(e.target.value)}/></label>
      <button disabled={busy} onClick={()=>run(async()=>show(await req("/api/solver-depth/jobs",{family,problem:JSON.parse(problem),atol,rtol})))}>Create refinement session</button>
      <label>Resume by session ID<input value={id} onChange={e=>setId(e.target.value)}/></label>
      <button disabled={busy||!id} onClick={()=>run(async()=>show(await req("/api/solver-depth/jobs/"+encodeURIComponent(id))))}>Load checkpoint</button>
      <label>Work units per request<input type="number" min="1" max="2000000" value={budget} onChange={e=>setBudget(Number(e.target.value))}/></label>
      <label>Maximum decimal precision<input type="number" min="32" max="2048" value={digits} onChange={e=>setDigits(Number(e.target.value))}/></label>
      <button disabled={busy||!job} onClick={()=>run(async()=>show(await req("/api/solver-depth/jobs/"+job.id+"/advance",{expected_version:job.version,stages:3,work_budget:budget,max_dps:digits})))}>Refine next stages</button>
      {job&&<><p>Session {job.id} · {job.status} · next level {job.next_level}</p>{job.reason&&<p>{job.reason}</p>}<pre className="workflow-result">{JSON.stringify({latest:job.latest,history:history.map(({values,...stage})=>stage),qualification:job.qualified},null,2)}</pre></>}
    </>}
    {error&&<div role="alert" className="error">{error}</div>}
  </details></div>
}
