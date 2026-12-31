/* Digital twin: where the readings of the machine come from, and plan against reality. It only reads. */
import React,{useEffect,useMemo,useRef,useState} from "react";
import {Icon,Num,Pick,Text,askFile} from "./shared.jsx";
import {PipelineStrip} from "../PipelineStrip.jsx";

const n=(v,d=1)=>v===null||v===undefined?"–":Number(v).toLocaleString("en-US",{maximumFractionDigits:d});
const clock=s=>`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,"0")}`;
const SOURCE=[["simulated","Simulated machine"],["csv","CSV file"],["mtconnect","MTConnect address"],["push","Values pushed over HTTP"]];
const FAULTS=[["load","Too much load"],["position","Wrong position"],["slow","Slow part"],["stop","A stop"]];
const EVERY_MS=3000,LIVE_ROWS=100000;
const upper=t=>t[0].toUpperCase()+t.slice(1);

/** Call a route that needs the login of the user. */
async function withLogin(path,token,body){
  const r=await fetch(path,{method:body?"POST":"GET",headers:{Authorization:`Bearer ${token}`,...(body?{"Content-Type":"application/json"}:{})},body:body?JSON.stringify(body):undefined}),j=await r.json().catch(()=>({}));
  if(!r.ok)throw new Error(j.error||j.detail||r.statusText);return j;
}

/** Reads a machine again and again until it is stopped or fails. */
function useLive(show,onError){
  const [live,setLive]=useState(false),state=useRef({timer:0,rows:[],last:0,run:0});
  const stop=()=>{state.current.run++;clearTimeout(state.current.timer);setLive(false)};
  useEffect(()=>()=>{state.current.run++;clearTimeout(state.current.timer)},[]);
  const start=async({machine,address,token,fresh})=>{
    stop();const s=state.current,run=++s.run,path=`/api/twin/${encodeURIComponent(machine)}`;s.rows=[];s.last=0;setLive(true);
    const newest=async()=>{const got=[];for(;;){const r=await withLogin(`${path}?after=${s.last}`,token);s.last=r.last;got.push(...r.samples);if(!r.samples.length||got.length>LIVE_ROWS)return got}};
    const step=async()=>{
      try{
        if(address)await withLogin("/api/twin/address",token,{machine,address});
        const got=await newest();if(run!==s.run)return;
        s.rows=[...s.rows,...got].slice(-LIVE_ROWS);if(got.length&&s.rows.length>1)await show(s.rows,true);
        if(run===s.run)s.timer=setTimeout(step,EVERY_MS);
      }catch(e){if(run===s.run){stop();onError(e.message)}}
    };
    try{if(fresh&&!address)await newest();await step()}catch(e){stop();onError(e.message)}
  };
  return {live,start,stop};
}

export function TwinPanel({req,job,run,show,onError,twin,stale,sheet,setSheet,close}){
  const [source,setSource]=useState("simulated"),[faults,setFaults]=useState(["load"]),[machine,setMachine]=useState("Mill 1"),[address,setAddress]=useState("http://"),[token,setToken]=useState(null),[who,setWho]=useState({user:"",password:""}),[fresh,setFresh]=useState(true);
  const link=useLive(show,onError),needsLogin=["mtconnect","push"].includes(source);
  const simulate=()=>run(async()=>{const r=await req("/api/pipeline/cam.twin_simulated",{params:{job,faults,step_s:1}});await show(r.result.samples)});
  const file=()=>run(async()=>{const f=await askFile(".csv,.txt");if(!f)return;const r=await req("/api/pipeline/cam.twin_csv",{params:{text:f.text()}});await show(r.result.samples)});
  const login=()=>run(async()=>{const r=await req("/api/team/login",who);setToken(r.token);setWho({...who,password:""})});
  const r=twin?.result;
  return <section className="machine twin"><div className="value"><h3 style={{flex:1}}>Digital twin</h3><button aria-label="Close twin" onClick={()=>{link.stop();close()}}><Icon name="close" size={14}/></button></div><p className="muted">Lays the readings of a machine on the plan. It only reads and never sends anything to a machine.</p>
    <Pick label="Readings from" value={source} options={SOURCE} onChange={v=>{link.stop();setSource(v)}}/>
    {source==="simulated"&&<><p className="simulated">Simulated data. No real machine.</p>{FAULTS.map(([k,t])=><label className="tick" key={k}><input type="checkbox" checked={faults.includes(k)} onChange={e=>setFaults(e.target.checked?[...faults,k]:faults.filter(q=>q!==k))}/> {t}</label>)}<button className="primary" onClick={simulate}>Run the simulated machine</button></>}
    {source==="csv"&&<><p className="muted">Columns: time, X, Y, Z, A, B, C, load, rpm, feed, state. Only time and one axis are needed.</p><button className="primary" onClick={file}>Choose a file</button></>}
    {needsLogin&&!token&&<form onSubmit={e=>{e.preventDefault();login()}}><h4>Log in to read a machine</h4><label className="num"><span>User</span><div><input autoComplete="username" value={who.user} onChange={e=>setWho({...who,user:e.target.value})}/></div></label><label className="num"><span>Password</span><div><input type="password" autoComplete="current-password" value={who.password} onChange={e=>setWho({...who,password:e.target.value})}/></div></label><button className="primary" disabled={!who.user||!who.password}>Log in</button><p className="muted">Use your team account. The login is forgotten when this panel is closed.</p></form>}
    {needsLogin&&token&&<><Text label="Machine" value={machine} onChange={setMachine}/>{source==="mtconnect"?<><Text label="Address" value={address} onChange={setAddress}/><p className="muted">Example: http://machine:5000/current</p></>:<><label className="tick"><input type="checkbox" checked={fresh} onChange={e=>setFresh(e.target.checked)}/> Only readings from now on</label><p className="muted">Send JSON to <code>/api/twin/push</code> with the login token: machine, samples (time, axes, load, rpm, feed, state).</p></>}
      {link.live?<button onClick={link.stop}>Stop reading</button>:<button className="primary" onClick={()=>link.start({machine,address:source==="mtconnect"?address:null,token,fresh})}>Read every 3 seconds</button>}{link.live&&<p className="muted" role="status">Reading {machine}…</p>}</>}
    {r&&<>{stale&&<p className="warn">The job has changed since these readings were compared.</p>}{r.simulated&&source!=="simulated"&&<p className="simulated">Simulated data. No real machine.</p>}<p className={`verdict ${r.warning_count?"bad":"better"}`} role="status"><b>{r.warning_count?`${r.warning_count} ${r.warning_count===1?"warning":"warnings"}`:"As planned"}</b>{n(r.samples,0)} readings.</p>
      <dl><dt>Real time</dt><dd>{clock(r.real_seconds)}</dd><dt>Planned time</dt><dd>{clock(r.planned_seconds)}</dd><dt>Largest position error</dt><dd>{n(r.largest_gap_mm,3)} mm</dd></dl><label className="tick"><input type="checkbox" checked={sheet} onChange={e=>setSheet(e.target.checked)}/> Show the comparison</label><PipelineStrip flow={twin}/></>}
    <WearForecast req={req} run={run}/>
  </section>;
}

function WearForecast({req,run}){
  const [life,setLife]=useState(100),[data,setData]=useState(null),r=data?.flow.result;
  const ask=(loads,expected,simulated)=>run(async()=>setData({simulated,flow:await req("/api/pipeline/cam.wear_forecast",{params:{loads,expected_parts:expected}})}));
  const file=async()=>{const f=await askFile(".csv,.txt");if(!f)return;const loads=f.text().split(/\r?\n/).map(l=>l.split(/[;,\t]/).pop().trim()).filter(Boolean).map(Number),rows=Number.isFinite(loads[0])?loads:loads.slice(1);ask(rows.map(v=>Number.isFinite(v)?v:-1),life,false)};
  const example=()=>run(async()=>{const e=await req("/api/workflows/cam.wear_forecast/example");setLife(e.expected_parts);const flow=await req("/api/pipeline/cam.wear_forecast",{params:e});setData({simulated:true,flow})});
  return <details><summary>Wear of a tool</summary><p className="muted">One spindle load for each equal part, in order, made with one tool. The load is in the last column.</p><Num plain label="Usual tool life" unit="parts" min={1} value={life} onChange={setLife}/><div className="row"><button onClick={file}>Choose a file</button><button onClick={example}>Simulated example</button></div>
    {r&&<>{data.simulated&&<p className="simulated">Simulated data. No real tool.</p>}<p className={`verdict ${r.change_tool?"bad":"better"}`} role="status"><b>{r.change_tool?"Change the tool":`About ${n(r.parts_left,0)} parts left`}</b>{n(100*r.used_share,0)} % of the life is used after {n(r.parts_made,0)} parts.</p>{r.unusual.slice(-5).map(u=><p className="warn" key={u.part}>Part {u.part}: load {u.change>0?"+":""}{n(100*u.change,0)} % against the parts before.</p>)}<p className="muted">{r.used==="learned"?"Learned model used":"Simple rule used"}: {r.reason}. {upper(r.trained_on)}.</p></>}
  </details>;
}

/** Comparison below the picture: load over time, operations, warnings. */
export function TwinSheet({twin,at,setAt,close}){
  const r=twin.result,[running,setRunning]=useState(false),[speed,setSpeed]=useState(20),here=useRef(at);here.current=at;const end=r.clock[r.clock.length-1]||1;
  const find=t=>{let a=0,b=r.clock.length-1;while(a<b){const m=(a+b+1)>>1;r.clock[m]<=t?a=m:b=m-1}return a};
  useEffect(()=>{if(!running)return;let last=performance.now(),t=r.clock[here.current],id;const step=now=>{t=Math.min(t+(now-last)/1000*speed,end);last=now;setAt(find(t));if(t>=end){setRunning(false);return}id=requestAnimationFrame(step)};id=requestAnimationFrame(step);return()=>cancelAnimationFrame(id)},[running,speed,twin]);
  const go=k=>{setRunning(false);setAt(k)},op=r.operations.find(o=>o.name&&o.operation===r.operation_of?.[at]);
  return <div className="plan-sheet twin-sheet" role="region" aria-label="Plan and machine">
    <div className="twin-head"><b>Plan and machine</b>{r.simulated&&<span className="simulated">Simulated data. No real machine.</span>}<button className="primary" aria-label={running?"Pause the machine":"Play the machine"} onClick={()=>{if(!running&&at>=r.clock.length-1)setAt(0);setRunning(!running)}}><Icon name={running?"pause":"play"} size={15}/></button><label>Speed <select aria-label="Speed of the machine" value={speed} onChange={e=>setSpeed(Number(e.target.value))}>{[1,5,20,60].map(v=><option key={v} value={v}>{v}×</option>)}</select></label>
      <output>{clock(r.clock[at])} / {clock(end)}</output><code>{r.axes.map((a,k)=>`${a} ${r.positions[at][k].toFixed(2)}`).join("  ")}</code><button aria-label="Close comparison" onClick={close}><Icon name="close" size={14}/></button></div>
    <dl className="now">{[["Operation",op?.name||"–"],["State",upper(r.state[at])],["Spindle load",r.load[at]===null?"–":`${n(r.load[at],0)} %`],["Expected",r.expected_load[at]===null?"–":`${n(r.expected_load[at],0)} %`],["Speed",`${n(r.rpm[at],0)} 1/min`],["Feed",`${n(r.feed[at],0)} mm/min`],["Position error",`${n(r.gap_mm[at],3)} mm`]].map(([t,v])=><div key={t}><dt>{t}</dt><dd>{v}</dd></div>)}</dl>
    <LoadChart r={r} at={at} go={go} end={end} find={find}/>
    <div className="twin-rows"><table><thead><tr><th>Operation</th><th>Time</th><th>Plan</th><th>Mean load</th><th>Expected</th><th>Peak load</th><th>Position error</th></tr></thead><tbody>{r.operations.map(o=><tr key={o.operation} className={o.state==="bad"?"wrong":""}><td><button onClick={()=>go(Math.max(r.operation_of.indexOf(o.operation),0))}>{o.state==="bad"&&<span className="flag" title="Out of range">!</span>}{o.name}</button></td><td>{clock(o.real_seconds)}</td><td>{clock(o.planned_seconds)}</td><td>{o.mean_load===null?"–":`${n(o.mean_load,0)} %`}</td><td>{o.expected_load===null?"–":`${n(o.expected_load,0)} %`}</td><td>{o.largest_load===null?"–":`${n(o.largest_load,0)} %`}</td><td>{n(o.largest_gap_mm,3)} mm</td></tr>)}</tbody></table>
      <div className="twin-warnings" aria-label="Warnings">{r.warnings.length?r.warnings.slice(0,60).map((w,i)=><button key={i} className="finding bad" onClick={()=>go(w.sample)}><b>{w.text}</b>{r.operations.find(o=>o.operation===w.operation)?.name}, at {clock(w.time)}</button>):<p className="muted">No warnings.</p>}<p className="muted">Expected load is an estimate from cutting force and spindle power.</p></div></div>
  </div>;
}

const W=1000,H=96,BINS=500;
/** Highest value of each short piece of time, so that no peak is lost. NaN marks a time without a value. */
function thin(clocks,values,end){
  const bins=new Array(BINS+1).fill(null);values.forEach((v,i)=>{const k=Math.round(clocks[i]/end*BINS),old=bins[k];bins[k]=v===null?(old===null?NaN:old):old===null||Number.isNaN(old)?v:Math.max(old,v)});
  return bins.map((v,k)=>v===null?null:[k/BINS*W,v]).filter(Boolean);
}
function LoadChart({r,at,go,end,find}){
  const box=useRef(null),[tip,setTip]=useState(null),real=useMemo(()=>thin(r.clock,r.load,end),[r]),plan=useMemo(()=>thin(r.clock,r.expected_load,end),[r]),top=useMemo(()=>{const m=Math.max(10,...[...real,...plan].map(q=>q[1]).filter(Number.isFinite));const s=[10,20,25,50,100,200,250,500,1000].find(v=>v*2>=m)||m/2;return 2*s},[real,plan]);
  const line=q=>q.map(([x,v],i)=>Number.isNaN(v)?"":`${i&&!Number.isNaN(q[i-1][1])?"L":"M"}${x.toFixed(1)} ${(H-v/top*H).toFixed(1)}`).join(""),place=e=>{const b=box.current.getBoundingClientRect();return find(Math.min(Math.max((e.clientX-b.left)/b.width,0),1)*end)},x=k=>r.clock[k]/end*100;
  if(!real.some(q=>Number.isFinite(q[1])))return <p className="muted pad">These readings hold no spindle load.</p>;
  return <figure className="load-chart"><figcaption>Spindle load, %<span><i style={{background:"#257de0"}}/>Machine</span><span><i style={{background:"#f47230"}}/>Expected</span></figcaption>
    <div className="plot"><div className="ticks">{[top,top/2,0].map(v=><span key={v}>{v}</span>)}</div><div className="area" ref={box} onPointerMove={e=>setTip(place(e))} onPointerLeave={()=>setTip(null)} onClick={e=>go(place(e))}><svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="Spindle load of the machine and expected load over time">{[0,.5,1].map(g=><line key={g} x1="0" x2={W} y1={H*g} y2={H*g} className="grid"/>)}<path d={line(plan)} stroke="#f47230"/><path d={line(real)} stroke="#257de0"/></svg>
      {r.warnings.slice(0,60).map((w,i)=><b key={i} className="flag" style={{left:`${x(w.sample)}%`}} title={w.text}>!</b>)}<u style={{left:`${x(at)}%`}}/>{tip!==null&&<><u className="cross" style={{left:`${x(tip)}%`}}/><div className="tip" style={x(tip)>70?{right:`${101-x(tip)}%`}:{left:`${x(tip)+1}%`}}><b>{clock(r.clock[tip])}</b><span>Machine {n(r.load[tip],0)} %</span><span>Expected {n(r.expected_load[tip],0)} %</span><span>Position error {n(r.gap_mm[tip],3)} mm</span></div></>}</div></div></figure>;
}
