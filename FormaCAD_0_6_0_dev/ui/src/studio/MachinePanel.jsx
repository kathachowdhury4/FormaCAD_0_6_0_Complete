/* Machine of the job: type, travel, speeds, simulation with contacts, and the directions its axes reach. */
import React from "react";
import {Icon,Num,Pick} from "./shared.jsx";
import {PipelineStrip} from "../PipelineStrip.jsx";

export const MACHINES={mill3:["3-axis mill",{X:[-400,400],Y:[-250,250],Z:[100,700]}],mill4:["4-axis mill, A table",{X:[-400,400],Y:[-250,250],Z:[100,750],A:[-360,360]}],table_ac:["5-axis mill, A/C table",{X:[-350,350],Y:[-300,300],Z:[100,750],A:[-120,30],C:[-36000,36000]}],head_b_table_c:["5-axis mill, B head and C table",{X:[-500,500],Y:[-350,350],Z:[100,800],B:[-110,110],C:[-36000,36000]}]};
const SPEED=[["rapid_mm_min","Rapid","mm/min",30000],["rapid_deg_min","Rotary rapid","°/min",9000],["acceleration_mm_s2","Acceleration","mm/s²",4000],["acceleration_deg_s2","Rotary acceleration","°/s²",800],["jerk_mm_s3","Jerk","mm/s³",40000],["jerk_deg_s3","Rotary jerk","°/s³",8000],["corner_mm","Corner tolerance","mm",.01],["tool_change_s","Tool change","s",6]];
const SIZE=[["table_radius_mm","Table radius",200],["riser_mm","Riser below the blank",60],["axis_height_mm","Tilt axis above table",40],["nose_radius_mm","Spindle nose radius",45]];
const n=(v,d=1)=>Number(v).toLocaleString("en-US",{maximumFractionDigits:d}),clock=s=>`${Math.floor(s/60)}:${String(Math.round(s%60)).padStart(2,"0")}`;
export const machineOf=job=>job.machine_model||{type:"mill3"};

export function MachinePanel({job,change,simulate,run,flow,stale,show,setShow,showDome,setDome,jump,ops,close}){
  const m=machineOf(job),[,standard]=MACHINES[m.type],travel={...standard,...(m.travel||{})},set=v=>change({...job,machine_model:{...m,...v}},"Change machine"),r=run?.result;
  return <section className="machine"><div className="value"><h3 style={{flex:1}}>Machine</h3><button aria-label="Close machine" onClick={close}><Icon name="close" size={14}/></button></div>
    <Pick label="Kind" value={m.type} options={Object.entries(MACHINES).map(([k,[t]])=>[k,t])} onChange={v=>change({...job,machine_model:{type:v}},"Change machine")}/>
    <details><summary>Travel of the axes</summary>{Object.entries(travel).map(([k,[a,b]])=><div className="pair" key={k}><Num plain label={`${k} from`} unit={"XYZ".includes(k)?"mm":"°"} value={a} onChange={v=>set({travel:{...(m.travel||{}),[k]:[v,b]}})}/><Num plain label={`${k} to`} unit={"XYZ".includes(k)?"mm":"°"} value={b} onChange={v=>set({travel:{...(m.travel||{}),[k]:[a,v]}})}/></div>)}<p className="muted">X and Y from the middle of the table. Z is the spindle nose above the table.</p></details>
    <details><summary>Speeds</summary>{SPEED.map(([k,l,u,d])=><Num key={k} plain label={l} unit={u} min={.0001} value={m.dynamics?.[k]??d} onChange={v=>set({dynamics:{...(m.dynamics||{}),[k]:v}})}/>)}</details>
    <details><summary>Sizes and place of the blank</summary>{SIZE.map(([k,l,d])=><Num key={k} plain label={l} min={0} value={m.shape?.[k]??d} onChange={v=>set({shape:{...(m.shape||{}),[k]:v}})}/>)}<div className="pair">{["X","Y"].map((a,i)=><Num key={a} plain label={`Blank, ${a}`} value={(m.offset_mm||[0,0])[i]} onChange={v=>set({offset_mm:(m.offset_mm||[0,0]).map((q,k)=>k===i?v:q)})}/>)}</div></details>
    <button className="primary" onClick={simulate}>Run on this machine</button>
    <label className="tick"><input type="checkbox" checked={show} disabled={!r||stale} onChange={e=>setShow(e.target.checked)}/> Show the machine</label>
    <label className="tick"><input type="checkbox" checked={showDome} onChange={e=>setDome(e.target.checked)}/> Show directions the tool can come from</label>
    {r&&stale&&<p className="muted">The job has changed. Run it again.</p>}
    {r&&!stale&&<><p className={`verdict ${r.clear?"better":"bad"}`} role="status"><b>{r.clear?"No contact, inside the travel":`${r.warning_count} ${r.warning_count===1?"warning":"warnings"}`}</b>{r.poses_checked<r.moves?`${n(r.poses_checked,0)} of ${n(r.moves,0)} positions looked at.`:"All positions looked at."}</p>
      {r.warnings.slice(0,40).map((w,i)=><button key={i} className="finding bad" onClick={()=>jump(w.move)}><b>{w.text}</b>{ops[w.operation]?.name}, at {clock(w.seconds)}</button>)}
      <dl><dt>Time on this machine</dt><dd>{clock(r.seconds)}</dd><dt>Without acceleration</dt><dd>{clock(r.plain_seconds)}</dd></dl>
      <h4>Travel used</h4><ul className="travel">{Object.entries(r.used).map(([k,[a,b]])=>{const [lo,hi]=r.machine.travel[k],wide=hi-lo>2000,p=v=>wide?50:Math.min(Math.max((v-lo)/(hi-lo)*100,0),100);return <li key={k}><b>{k}</b><i>{!wide&&<u style={{left:`${p(a)}%`,width:`${Math.max(p(b)-p(a),1.500)}%`}} className={a<lo-1e-6||b>hi+1e-6?"out":""}/>}</i><span>{n(a)} to {n(b)}{"XYZ".includes(k)?"":"°"}</span></li>})}</ul>
      <p className="muted">Head and table are simple bodies. The real machine and its control decide.</p>{flow&&<PipelineStrip flow={flow}/>}</>}
  </section>;
}
