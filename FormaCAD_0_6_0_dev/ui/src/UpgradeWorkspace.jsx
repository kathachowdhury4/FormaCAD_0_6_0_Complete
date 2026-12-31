import React,{useEffect,useState} from "react";

const defaults={
 "science.block_analysis":{document:{features:[{op:"base",shape:{type:"box",width:20,depth:10,height:5}}]},divisions:[1,1,1],E:200e9,nu:.3,fixed_face:"xmin",loaded_face:"xmax",pressure_pa:1e6},
 "science.stored_model":{model_id:"UC10000"}
};
export function UpgradeWorkspace({req,product,activeIndustry}){
 const [options,setOptions]=useState([]),[sectors,setSectors]=useState([]),[sector,setSector]=useState(activeIndustry||10),[operation,setOperation]=useState("science.stored_model"),[payload,setPayload]=useState(JSON.stringify(defaults["science.stored_model"],null,2)),[optIn,setOptIn]=useState(false),[review,setReview]=useState("{}"),[countries,setCountries]=useState("{}"),[approval,setApproval]=useState("{}"),[choice,setChoice]=useState(""),[customer,setCustomer]=useState(false),[result,setResult]=useState(null),[error,setError]=useState(""),[busy,setBusy]=useState(false);
 const [clauseBinding,setClauseBinding]=useState(""),[clauseMetrics,setClauseMetrics]=useState("{}"),[clausePacks,setClausePacks]=useState("{}"),[clauseResult,setClauseResult]=useState(null);
 async function task(fn){setBusy(true);setError("");try{await fn()}catch(e){setError(e.message||String(e))}finally{setBusy(false)}}
 useEffect(()=>{task(async()=>{let data=await req("/api/upgrade/catalogue");setOptions(data.operations.filter(x=>x.upgrade_available));setSectors(await req("/api/upgrade/industry"))})},[]);
 async function load(op,i=sector){setOperation(op);setResult(null);setChoice("");setCustomer(false);setOptIn(false);setClauseResult(null);setClauseBinding("");
   if(op==="cam.path_plan"){
     const [c,m]=await Promise.all([req("/api/upgrade/example/cad/"+i),req("/api/upgrade/example/cam/"+i)]);
     setPayload(JSON.stringify({document:c,job:m},null,2))
   }else setPayload(JSON.stringify(defaults[op]||{},null,2))
 }
 const selected=sectors.find(x=>x.industry===Number(sector));
 async function execute(){
  const body={operation,payload:JSON.parse(payload),industry:Number(sector),opt_in:optIn};
  if(optIn){body.threshold_review=JSON.parse(review);body.country_assessments=JSON.parse(countries);body.customer_approve=customer;body.approved_binding=choice;body.approval=JSON.parse(approval)}
  const r=await req("/api/upgrade/run",body);setResult(r);if(!r.eligible_bindings?.includes(choice)){setChoice("");setCustomer(false)}
 }
 return <div className="advanced-workspace">
  <div className="editor"><label>Industry framework</label>
   <select disabled={busy} value={sector} onChange={e=>{const i=Number(e.target.value);setSector(i);task(()=>load(operation,i))}}>{sectors.map(x=><option key={x.industry} value={x.industry}>{x.name}</option>)}</select>
   {selected&&<details><summary>Industry evidence requirements</summary><ul>{selected.obligations.map(o=><li key={o.id}><strong>{o.category}</strong>: {o.requirement}</li>)}</ul></details>}
   <label>Model upgrade route</label><select value={operation} disabled={busy} onChange={e=>task(()=>load(e.target.value))}>{options.map(x=><option key={x.operation} value={x.operation}>{x.title}</option>)}</select>
   <label>Core model input</label><textarea value={payload} onChange={e=>{setPayload(e.target.value);setResult(null);setCustomer(false);setChoice("")}}/>
   <label className="consent"><input type="checkbox" checked={optIn} onChange={e=>{setOptIn(e.target.checked);setResult(null);setCustomer(false);setChoice("")}}/> Request optional intelligent model upgrade</label>
   {optIn&&<><label>Signed independent standard thresholds and reference (JSON)</label><textarea value={review} onChange={e=>{setReview(e.target.value);setCustomer(false)}}/>
   <label>Signed 26-country reviews keyed by candidate binding (JSON)</label><textarea value={countries} onChange={e=>{setCountries(e.target.value);setCustomer(false)}}/>
   {result?.eligible_bindings?.length>0&&<><label>Eligible candidate binding</label><select value={choice} onChange={e=>{setChoice(e.target.value);setCustomer(false)}}><option value="">Select reviewed candidate</option>{result.eligible_bindings.map(b=><option key={b} value={b}>{b}</option>)}</select>
   <label>Independent candidate approval (JSON)</label><textarea value={approval} onChange={e=>{setApproval(e.target.value);setCustomer(false)}}/>
   <label className="consent"><input type="checkbox" checked={customer} disabled={!choice} onChange={e=>setCustomer(e.target.checked)}/> Explicit customer approval of selected candidate</label></>}
   </>}
   <details><summary>Independent executable clause screening</summary>
    <p>Supply authored, signed country rule packs and measurement evidence. A pass is not release approval.</p>
    <label>Candidate binding SHA-256</label><input value={clauseBinding} onChange={e=>{setClauseBinding(e.target.value);setClauseResult(null)}}/>
    <label>Measurements with units, uncertainty and evidence hash (JSON)</label><textarea value={clauseMetrics} onChange={e=>{setClauseMetrics(e.target.value);setClauseResult(null)}}/>
    <label>Signed country rule packs (JSON)</label><textarea value={clausePacks} onChange={e=>{setClausePacks(e.target.value);setClauseResult(null)}}/>
    <button disabled={busy||! /^[a-f0-9]{64}$/.test(clauseBinding)} onClick={()=>task(async()=>setClauseResult(await req("/api/clause-screen/"+sector,{candidate_binding:clauseBinding,metrics:JSON.parse(clauseMetrics),packs:JSON.parse(clausePacks)})))}>Evaluate clause screens</button>
    {clauseResult&&<><p>{clauseResult.all_rule_screens_pass?"All supplied rule screens passed — no release approval":"Rule screens incomplete or failed"}</p><pre className="workflow-result">{JSON.stringify(clauseResult,null,2)}</pre></>}
   </details>
   <button className="primary" disabled={busy||!operation} onClick={()=>task(execute)}>{busy?"Evaluating…":optIn?"Evaluate candidate upgrades":"Run core model"}</button>
   {error&&<p role="alert" className="error">{error}</p>}
  </div>
  {result&&<div className="editor"><label>Decision: {result.decision.replaceAll("_"," ")}</label><strong>{result.adoption_allowed?"Approved selection; core preserved":"Core retained — no candidate adoption"}</strong>
   {result.candidates?.map(c=><div className="gap-entry" key={c.route}><strong>{c.route}</strong><p>{c.status}</p>{c.binding&&<code>{c.binding}</code>}{c.comparison&&<p>{c.comparison.passed?"Thresholds passed":"Thresholds failed or missing"}</p>}<p>{c.country_gate?.all_pass?"26-country reviews passed":"Country reviews incomplete or failed"}</p></div>)}
   <details><summary>Complete evaluation evidence</summary><pre className="workflow-result">{JSON.stringify(result,null,2)}</pre></details>
  </div>}
 </div>
}
