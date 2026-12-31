/* Controller settings with live program text, and any program read back and compared with the plan. */
import React,{useEffect,useRef,useState} from "react";
import {Icon,Num,Pick} from "./shared.jsx";
import {PipelineStrip} from "../PipelineStrip.jsx";

const n=(v,d=3)=>Number(v).toLocaleString("en-US",{maximumFractionDigits:d});
export function PostPanel({job,change,control,setControl,options,plan,compare,flow,clear,jump,close}){
  const post=job.post||{},set=(k,v)=>change({...job,post:{...post,[k]:v}},"Change controller setting"),iso=!["siemens_840d","heidenhain_640"].includes(control);
  // a long program stays outside React, because every key would draw all of it again
  const field=useRef(null),[edited,setEdited]=useState(false),r=flow?.result,restore=()=>{if(field.current)field.current.value=plan?.program||"";setEdited(false);clear()};
  useEffect(restore,[plan?.program]);
  return <section className="post-panel"><div className="value"><h3 style={{flex:1}}>Controller</h3><button aria-label="Close controller settings" onClick={close}><Icon name="close" size={14}/></button></div>
    <Pick label="Kit" value={control} options={options} onChange={setControl}/>
    <h4>Program text</h4>
    <label className="tick"><input type="checkbox" checked={!!post.arcs} onChange={e=>set("arcs",e.target.checked)}/> Arcs (G2, G3) in place of short lines</label><label className="tick"><input type="checkbox" checked={post.tool_names!==false} onChange={e=>set("tool_names",e.target.checked)}/> Tool names as comments</label><label className="tick"><input type="checkbox" checked={!!post.stop_at_tool} onChange={e=>set("stop_at_tool",e.target.checked)}/> Optional stop before each tool</label>
    <div className="pair"><Num plain label="Line number step" unit="" min={0} value={post.line_step||0} onChange={v=>set("line_step",Math.round(v))}/><Num plain label="Decimals" unit="" min={2} value={post.decimals??3} onChange={v=>set("decimals",Math.round(v))}/></div>
    {iso&&<Line label="Tool change, {t} is the number" value={post.tool_line||"T{t} M6"} onChange={v=>set("tool_line",v)}/>}
    <div className="pair"><Line label="Coolant on" value={post.coolant_on||"M8"} onChange={v=>set("coolant_on",v)}/><Line label="Coolant off" value={post.coolant_off||"M9"} onChange={v=>set("coolant_off",v)}/></div>
    <Lines label="Own first lines" value={post.first_lines||[]} onChange={v=>set("first_lines",v)}/><Lines label="Own last lines" value={post.last_lines||[]} onChange={v=>set("last_lines",v)}/>
    <p className={plan?.program?"muted":"warn"}>{plan?.program_note||"No program yet."}</p>
    <h4>Read back and compare</h4><p className="muted">The text is turned into motions again and followed against the plan. You can change it here or paste a program.</p>
    <textarea aria-label="Program to compare" spellCheck={false} ref={field} defaultValue="" onInput={()=>{if(!edited)setEdited(true);if(r)clear()}}/>
    <div className="row"><button className="primary" disabled={!plan?.program&&!edited} onClick={()=>compare(field.current.value)}>Compare with the plan</button>{edited&&<button onClick={restore}>Back to the plan's text</button>}</div>
    {r&&<><p className={`verdict ${r.agrees?"better":"bad"}`} role="status"><b>{r.agrees?"All motions agree":"The program differs from the plan"}</b>{r.agrees?`Largest gap ${n(r.largest_gap_mm,4)} mm on ${n(r.motions,0)} motions.`:r.first_difference?`First at move ${r.first_difference.move+1}: ${n(r.first_difference.gap_mm)} mm away.`:!r.same_plane?"The tilted plane is missing or different.":`The path is ${n(r.read_length_mm,1)} mm long, planned are ${n(r.planned_length_mm,1)} mm.`}</p>{r.first_difference&&<button onClick={()=>jump(r.first_difference.move)}>Show this place</button>}<p className="muted">The green line shows the motions of the text.</p><PipelineStrip flow={flow}/></>}
  </section>;
}
function Line({label,value,onChange}){const [t,setT]=useState(value);useEffect(()=>setT(value),[value]);return <label className="num"><span>{label}</span><div><input value={t} onChange={e=>setT(e.target.value)} onBlur={()=>t!==value&&onChange(t)} onKeyDown={e=>{e.stopPropagation();if(e.key==="Enter")e.target.blur()}}/></div></label>}
function Lines({label,value,onChange}){const joined=value.join("\n"),[t,setT]=useState(joined);useEffect(()=>setT(joined),[joined]);return <label className="num"><span>{label}</span><textarea className="short" rows={2} value={t} spellCheck={false} onChange={e=>setT(e.target.value)} onBlur={()=>t!==joined&&onChange(t.split("\n").map(q=>q.trim()).filter(Boolean))}/></label>}
