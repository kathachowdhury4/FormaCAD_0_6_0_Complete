/* Plan of the whole part: options, features, one line for each operation in every setup, and the exact proof. */
import React,{useState} from "react";
import {Icon,Num,Pick} from "./shared.jsx";
import {PipelineStrip} from "../PipelineStrip.jsx";
import {allSetups,editLines,moveLine,setLine} from "./cam_plan.js";

export const MATERIALS=[["aluminium","Aluminium alloy"],["steel","Carbon steel"],["stainless","Stainless steel"],["cast_iron","Grey cast iron"],["titanium","Titanium alloy"],["plastic","Hard plastic"]];
const clock=s=>`${Math.floor(s/60)}:${String(Math.round(s%60)).padStart(2,"0")}`,n1=(v,d=2)=>Number(v).toLocaleString("en-US",{maximumFractionDigits:d});
const FIELDS=[["stepdown","Step down"],["stepover","Step over"],["allowance","Leave on walls"]];

export function PlanOptions({value,set,run,busy,replace}){
  return <section className="plan-options"><h3>Plan the whole part</h3><p className="muted">Holes, pockets, slots, bosses, chamfers and free surfaces are read from the shape. Setups, tools, order and cutting data follow from them. You can change every line.</p>
    <Pick label="Material" value={value.material_key} options={MATERIALS} onChange={v=>set({...value,material_key:v})}/>
    <div className="pair"><Num plain label="Extra on the sides" min={0} value={value.margin_mm} onChange={v=>set({...value,margin_mm:v})}/><Num plain label="Extra on top" min={0} value={value.top_mm} onChange={v=>set({...value,top_mm:v})}/></div>
    <div className="pair"><Num plain label="Holding stock below" min={0} value={value.grip_mm} onChange={v=>set({...value,grip_mm:v})}/><Num plain label="Largest end mill" min={1} value={value.largest_tool_mm} onChange={v=>set({...value,largest_tool_mm:v})}/></div>
    <Pick label="First setup" value={value.side} options={[["auto","Best side"],["0,0,1","From above (+Z)"],["0,0,-1","From below (−Z)"],["1,0,0","From the right (+X)"],["-1,0,0","From the left (−X)"],["0,1,0","From the back (+Y)"],["0,-1,0","From the front (−Y)"]]} onChange={v=>set({...value,side:v})}/>
    <button className="primary" disabled={busy} onClick={run}>{replace?"Plan again":"Make the plan"}</button>{replace&&<p className="muted">The present operations are replaced. Undo brings them back.</p>}
    <p className="muted">Speeds and feeds are the middle of generally published ranges. Use the values of your tool supplier for real work.</p></section>;
}

export function PlanSheet({job,change,open,active,onLine,plan,proof,flow,prove,busy,close,opinion,askOpinion}){
  const [tab,setTab]=useState("lines"),setups=allSetups(job),tools=job.tools||[],current=job.setup;
  const seconds=(s,i)=>s.id===current?plan?.operations[i]?.seconds:null,time=s=>s.id===current&&plan?plan.seconds:proof?.setups.find(r=>r.id===s.id)?.seconds;
  const set=(s,i,v)=>change(setLine(job,s.id,i,v),"Change plan line"),edit=(s,fn,label)=>change(editLines(job,s.id,fn),label);
  return <div className="plan-sheet" role="region" aria-label="Plan of the part">
    <div className="plan-head"><div className="tabs" role="tablist">{[["lines","Operations"],["features","Features"],["proof","Proof"],["steps","Pipeline"]].map(([k,t])=><button key={k} role="tab" aria-selected={tab===k} onClick={()=>setTab(k)}>{t}</button>)}</div>
      <span className="plan-sum">{setups.length} {setups.length===1?"setup":"setups"} · {setups.reduce((n,s)=>n+s.operations.filter(o=>o.enabled!==false).length,0)} operations · {tools.length} tools{proof?` · ${clock(proof.seconds)}`:""}</span>
      <button className="primary" disabled={busy} onClick={()=>{setTab("proof");prove()}}>Prove the plan</button><button className="plain" aria-label="Close plan" onClick={close}><Icon name="close" size={15}/></button></div>
    <div className="plan-body">
      {tab==="lines"&&<table className="plan-table"><thead><tr><th>On</th><th>Operation</th><th>Tool</th>{FIELDS.map(([k,t])=><th key={k}>{t}</th>)}<th>Speed, 1/min</th><th>Feed, mm/min</th><th>Time</th><th/></tr></thead>
        {setups.map(s=><tbody key={s.id} className={s.id===current?"open":""}><tr className="setup-row"><th colSpan={8}><button onClick={()=>open(s.id)}>{s.name}</button>{s.notes?.map(n=><span className="note" key={n}>{n}</span>)}</th><th>{time(s)!=null?clock(time(s)):"–"}</th><th/></tr>
          {s.operations.map((o,i)=>{const t=tools.find(q=>q.id===o.tool),bad=s.id===current&&plan?.operations[i]?.error;return <tr key={o.id||i} className={`${o.enabled===false?"off ":""}${s.id===current&&active===i?"on ":""}${bad?"wrong":""}`}>
            <td><input type="checkbox" aria-label={`${o.name} on`} checked={o.enabled!==false} onChange={e=>set(s,i,{enabled:e.target.checked})}/></td>
            <td className="what"><button title={bad||o.why||""} onClick={()=>onLine(s.id,i)}>{o.name}</button><small>{bad||o.why}</small></td>
            <td><select aria-label={`Tool of ${o.name}`} value={o.tool} onChange={e=>set(s,i,{tool:Number(e.target.value)})}>{tools.map(q=><option key={q.id} value={q.id}>T{q.id} {q.name}</option>)}</select></td>
            {FIELDS.map(([k,l])=><td key={k}>{k in o?<Cell label={`${l} of ${o.name}`} value={o[k]} onChange={v=>set(s,i,{[k]:v})}/>:<span className="none">–</span>}</td>)}
            <td><Cell label={`Speed of ${o.name}`} value={o.rpm??t?.rpm} own={o.rpm!==undefined} onChange={v=>set(s,i,{rpm:v})}/></td><td><Cell label={`Feed of ${o.name}`} value={o.feed_mm_min??t?.feed_mm_min} own={o.feed_mm_min!==undefined} onChange={v=>set(s,i,{feed_mm_min:v})}/></td>
            <td className="time">{seconds(s,i)!=null?clock(seconds(s,i)):"–"}</td>
            <td className="acts"><button aria-label={`${o.name} earlier`} disabled={!i} onClick={()=>edit(s,r=>moveLine(r,i,-1),"Change order")}><Icon name="up" size={13}/></button><button aria-label={`${o.name} later`} disabled={i===s.operations.length-1} onClick={()=>edit(s,r=>moveLine(r,i,1),"Change order")}><Icon name="down" size={13}/></button><button aria-label={`Remove ${o.name}`} onClick={()=>edit(s,r=>r.filter((_,k)=>k!==i),"Remove plan line")}><Icon name="trash" size={13}/></button></td></tr>})}
        </tbody>)}</table>}
      {tab==="features"&&<><FeatureList setups={setups} missing={job.faces_not_reached}/><Opinion flow={opinion} ask={askOpinion} busy={busy}/></>}
      {tab==="proof"&&<Proof proof={proof} busy={busy} setups={setups}/>}
      {tab==="steps"&&(flow?<PipelineStrip flow={flow}/>:<p className="muted">Make a plan or a proof first.</p>)}
    </div></div>;
}
/** Number in the table: Enter or leaving applies it. */
function Cell({label,value,onChange,own}){
  const [text,setText]=useState(null),apply=()=>{const v=Number(text);if(text!==null&&text!==""&&Number.isFinite(v)&&v>=0&&v!==value)onChange(v);setText(null)};
  return <input className={`cell${own?" own":""}`} aria-label={label} inputMode="decimal" value={text??(value===undefined?"":String(value))} onFocus={e=>{setText(String(value??""));e.target.select()}} onChange={e=>setText(e.target.value)} onBlur={apply} onKeyDown={e=>{e.stopPropagation();if(e.key==="Enter")e.target.blur();if(e.key==="Escape"){setText(null);e.target.blur()}}}/>;
}
function FeatureList({setups,missing}){
  const facts=f=>{const d=f.data,s=[];if(d.diameter_mm)s.push(`⌀ ${n1(d.diameter_mm,3)}`);if(d.steps?.length>1)s.push(d.steps.map(q=>`⌀ ${n1(q.upper_diameter_mm,2)}`).join(" / "));if(d.length_mm)s.push(`${n1(d.length_mm,1)} × ${n1(d.width_mm,1)}`);if(f.top-f.bottom>1e-6)s.push(`${n1(f.top-f.bottom)} deep`);if(d.corner_radius_mm!=null)s.push(d.corner_radius_mm?`corners about R${n1(d.corner_radius_mm,1)}`:"sharp corners");if(d.thread)s.push(`${d.thread.sure?"thread":"perhaps thread"} ${d.thread.size}`);if(d.angle_deg)s.push(`${n1(d.angle_deg,1)}°`);if(d.count)s.push(`${d.count} in this pocket`);return s.join(", ")};
  return <div className="feature-list">{setups.map(s=><div key={s.id}><h4>{s.name}</h4><ul>{(s.features||[]).map((f,i)=><li key={i}><b>{f.name}</b> {facts(f)}</li>)}</ul></div>)}{missing?.length>0&&<p className="warn">No setup reaches: {missing.join(", ")}</p>}{!setups.some(s=>s.features)&&<p className="muted">Press Plan part to read the features.</p>}</div>;
}
const KIND={top:"top face",base:"lower side",outline:"outer shape",wall:"wall",pocket:"pocket",slot:"slot",step:"step",boss:"boss",through_hole:"through hole",blind_hole:"blind hole",counterbore:"counterbore",countersink:"countersink",window:"opening",chamfer:"chamfer",surface:"free surface"};
/** Learned recognition beside the rules, with the error of both on parts that were never used for training. */
function Opinion({flow,ask,busy}){
  const r=flow?.result,pc=v=>`${n1(100*v,1)} %`;
  return <div className="opinion"><h4>Second opinion by a learned model</h4>{!r?<p className="muted">A small model, trained on random parts that this product made, names each face too. The plan itself follows the rules. <button disabled={busy} onClick={ask}>Ask the learned model</button></p>:<>
    <p>On {n1(r.held_out.test_faces,0)} faces of {r.held_out.test_parts} parts never seen in training, the rules are wrong for {pc(r.held_out.rule_error)} and the learned model for {pc(r.held_out.learned_error)}. {r.used==="learned"?"On your own part either may be right.":"The learned model is not clearly better here."}</p>
    {r.disagree?<table className="compare"><thead><tr><th>Face</th><th>Rules</th><th>Learned</th><th>Sure</th></tr></thead><tbody>{r.faces.filter(f=>!f.agree).slice(0,30).map(f=><tr key={f.face}><td>{f.face}</td><td>{KIND[f.rules]}</td><td>{KIND[f.learned]}</td><td>{pc(f.sure)}</td></tr>)}</tbody></table>:<p>Both name all {r.faces.length} faces of this side alike.</p>}<p className="muted">Trained on random parts made by this product, not on real shop parts. Look at the faces where the two differ. The plan is not changed.</p></>}</div>;
}
function Proof({proof,busy,setups}){
  if(!proof)return <p className="muted">{busy?"Removing the material of all setups…":"Press Prove the plan. All setups cut one solid blank, and the rest is compared with the part."}</p>;
  const state=!proof.no_overcut?["bad","The part is cut too deep"]:!proof.programs_ok?["bad","A setup has findings or errors"]:proof.finished?["good","The part comes out right"]:["wait","No overcut, some material stays"];
  return <div className="proof"><p className={`big-state ${state[0]}`}>{state[1]}</p><dl><dt>Cut too much</dt><dd>{n1(proof.overcut_real_mm3,3)} mm³</dd><dt>Material that stays</dt><dd>{n1(proof.remaining_real_mm3,3)} mm³</dd><dt>Skin below {proof.smallest_real_thickness_mm} mm</dt><dd>+{n1(proof.remaining_mm3-proof.remaining_real_mm3,2)} / −{n1(proof.overcut_mm3-proof.overcut_real_mm3,2)} mm³</dd><dt>Blank, part</dt><dd>{n1(proof.blank_mm3,0)} mm³, {n1(proof.part_mm3,0)} mm³</dd><dt>Cutting and rapid time</dt><dd>{clock(proof.seconds)}</dd></dl>
    <div className="proof-lists">{proof.setups.map(r=>(r.errors.length>0||r.issues>0||r.finding_count>0)&&<p className="warn" key={r.id}><b>{setups.find(s=>s.id===r.id)?.name}</b>: {[...r.errors,r.issues?`${r.issues} findings in the plan`:"",r.finding_count?`${r.finding_count} contacts with material`:""].filter(Boolean).join("; ")}</p>)}
      {[["overcut_pieces","Cut too much","bad"],["rest_pieces","Material that stays","rest"]].map(([k,t,c])=>proof[k].length>0&&<div key={k}><h4><i className={`dot ${c}`}/>{t}</h4><ul>{proof[k].slice(0,12).map((q,i)=><li key={i}>{n1(q.volume_mm3,2)} mm³, about {n1(q.thickness_mm,2)} mm thick{q.near?`, at ${q.near}`:""}</li>)}</ul></div>)}
      {proof.threads_left_out>0&&<p className="muted">{proof.threads_left_out} threading {proof.threads_left_out===1?"line is":"lines are"} not in the proof, because the model shows plain holes.</p>}<p className="muted">This is a calculation. A skilled person must check the program on the machine.</p></div></div>;
}
