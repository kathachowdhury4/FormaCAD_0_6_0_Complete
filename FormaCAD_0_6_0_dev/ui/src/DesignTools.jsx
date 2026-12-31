import React,{useEffect,useRef,useState} from "react";

/* Sketch with live constraint dragging, dimension links and company rules (CAD only). */
const SIZE=[640,360];
const bern=(n,i,t)=>{let c=1;for(let k=0;k<i;k++)c=c*(n-k)/(k+1);return c*t**i*(1-t)**(n-i)};
export function curvePoints(e){
  if(e.kind==="line")return [e.start,e.end];
  const pts=[],N=48;
  for(let k=0;k<=N;k++){const t=k/N;
    if(e.kind==="spline"){const n=e.controls.length-1;pts.push([0,1].map(a=>e.controls.reduce((s,p,i)=>s+bern(n,i,t)*p[a],0)))}
    else if(e.kind==="circle")pts.push([e.center[0]+e.radius*Math.cos(2*Math.PI*t),e.center[1]+e.radius*Math.sin(2*Math.PI*t)]);
    else if(e.kind==="arc"){const a=(e.start_deg+t*e.sweep_deg)*Math.PI/180;pts.push([e.center[0]+e.radius*Math.cos(a),e.center[1]+e.radius*Math.sin(a)])}
    else if(e.kind==="ellipse"){const a=2*Math.PI*t,r=(e.angle_deg||0)*Math.PI/180,x=e.major*Math.cos(a),y=e.minor*Math.sin(a);pts.push([e.center[0]+x*Math.cos(r)-y*Math.sin(r),e.center[1]+x*Math.sin(r)+y*Math.cos(r)])}
  }
  return pts.length?pts:[e.at];
}
export function handles(e){
  if(e.kind==="point")return [{point:"at",xy:e.at}];
  if(e.kind==="line")return [{point:"start",xy:e.start},{point:"end",xy:e.end}];
  if(e.kind==="spline")return e.controls.map((xy,i)=>({point:i,xy}));
  return [{point:"center",xy:e.center}];
}
const LINE_PAIR=["parallel","perpendicular","equal_length","collinear"],JOIN=["join_g0","join_g1","join_g2"],SINGLE=["horizontal","vertical"],VALUE=["length","radius"];

export function DesignTools({req,documentText}){
  const [sketch,setSketch]=useState(null),[state,setState]=useState(null),[view,setView]=useState([20,40,300]),[error,setError]=useState("");
  const [kind,setKind]=useState("horizontal"),[a,setA]=useState(""),[b,setB]=useState(""),[value,setValue]=useState("10");
  const [graph,setGraph]=useState(null),[graphOut,setGraphOut]=useState(null),[rules,setRules]=useState([{id:"wall",require:"min_wall_mm>=2",severity:"error"}]),[ruleOut,setRuleOut]=useState(null);
  const grab=useRef(null),busy=useRef(false),pending=useRef(null);
  const guard=async fn=>{setError("");try{await fn()}catch(e){setError(e.message||String(e))}};
  useEffect(()=>{guard(async()=>{const s=await req("/api/workflows/cad.sketch_solver/example");if(!s?.entities)throw new Error("Sketch workflow is not available");setSketch(s);await solve(s);const g=await req("/api/workflows/cad.dependency_graph/example");if(g?.parts)setGraph(g)})},[]);
  async function solve(s,drag){
    const out=await req("/api/workflows/cad.sketch_solver",drag?{...s,drag}:s);setState(out);
    if(out?.committed){const next={...s,entities:out.entities};setSketch(next);return next}
    return s;
  }
  function fit(){const p=(sketch?.entities||[]).flatMap(curvePoints);if(!p.length)return;const x=p.map(q=>q[0]),y=p.map(q=>q[1]),w=Math.max(...x)-Math.min(...x)||1,h=Math.max(...y)-Math.min(...y)||1,s=Math.min((SIZE[0]-80)/w,(SIZE[1]-80)/h);setView([s,40-Math.min(...x)*s,SIZE[1]-40+Math.min(...y)*s])}
  useEffect(()=>{if(sketch&&view[0]===20)fit()},[sketch]);
  const toScreen=p=>[view[1]+p[0]*view[0],view[2]-p[1]*view[0]];
  const toModel=e=>{const r=e.currentTarget.getBoundingClientRect();return [((e.clientX-r.left)*SIZE[0]/(r.width||SIZE[0])-view[1])/view[0],(view[2]-(e.clientY-r.top)*SIZE[1]/(r.height||SIZE[1]))/view[0]]};
  async function pull(to){
    // only one request at a time; the newest pointer position wins
    pending.current=to;if(busy.current)return;busy.current=true;let s=sketch;
    try{while(pending.current&&grab.current){const t=pending.current;pending.current=null;s=await solve(s,{point:grab.current,to:t})}}catch(e){setError(e.message)}finally{busy.current=false}
  }
  function addConstraint(){guard(async()=>{
    let c={kind};
    if(SINGLE.includes(kind))c.entity=a;
    else if(VALUE.includes(kind)){c.entity=a;c.value=Number(value)}
    else if(LINE_PAIR.includes(kind)){c.a=a;c.b=b}
    else if(JOIN.includes(kind)){c.a=[a,"end"];c.b=[b,"start"]}
    const s={...sketch,constraints:[...sketch.constraints,c]};const out=await req("/api/workflows/cad.sketch_solver",s);
    if(out.committed){setSketch({...s,entities:out.entities});setState(out)}else setError("Constraint not added. Conflict between: "+out.conflicts.map(g=>g.join(", ")).join(" / "));
  })}
  const addEntity=k=>guard(async()=>{const id=k[0]+(sketch.entities.length+1)+"x",o=sketch.entities.length;const e=k==="line"?{id,kind:k,start:[o,0],end:[o+5,3]}:k==="circle"?{id,kind:k,center:[o,5],radius:2}:{id,kind:k,controls:[[o,0],[o+2,4],[o+5,4],[o+7,0]]};await solve({...sketch,entities:[...sketch.entities,e]})});
  const ids=(sketch?.entities||[]).map(e=>e.id),two=LINE_PAIR.includes(kind)||JOIN.includes(kind);
  return <div className="editor design-tools">
    <details open><summary>Sketch with live constraints</summary>
      <p>Drag a point. The solver keeps all constraints while you move it.</p>
      <svg role="img" aria-label="Sketch canvas" viewBox={`0 0 ${SIZE[0]} ${SIZE[1]}`} style={{width:"100%",background:"#0f2430",touchAction:"none"}} onPointerMove={e=>{if(grab.current)pull(toModel(e))}} onPointerUp={()=>{grab.current=null}} onPointerLeave={()=>{grab.current=null}}>
        {(sketch?.entities||[]).map(e=><g key={e.id}>
          <polyline fill="none" stroke={(state?.movable_entities||[]).includes(e.id)?"#7cc7ff":"#8fe3a8"} strokeWidth="2" points={curvePoints(e).map(p=>toScreen(p).join(",")).join(" ")}/>
          {e.kind==="spline"&&<polyline fill="none" stroke="#48636f" strokeDasharray="4 4" points={e.controls.map(p=>toScreen(p).join(",")).join(" ")}/>}
          {handles(e).map(h=>{const [x,y]=toScreen(h.xy);return <circle key={String(h.point)} data-handle={e.id+":"+h.point} cx={x} cy={y} r="6" fill="#ffd27a" onPointerDown={()=>{grab.current={entity:e.id,point:h.point}}}/>})}
        </g>)}
      </svg>
      <div className="button-row"><button onClick={fit}>Fit view</button><button onClick={()=>addEntity("line")}>Add line</button><button onClick={()=>addEntity("circle")}>Add circle</button><button onClick={()=>addEntity("spline")}>Add spline</button></div>
      <p aria-live="polite">{state?.status?`${state.status.replace("_"," ")}. Free movements: ${state.degrees_of_freedom??"-"}.${state.redundant_constraints?.length?" Repeated: "+state.redundant_constraints.join(", "):""}`:"Loading"}</p>
      <label>Constraint</label>
      <div className="button-row"><select aria-label="Constraint kind" value={kind} onChange={e=>setKind(e.target.value)}>{[...SINGLE,...VALUE,...LINE_PAIR,...JOIN].map(k=><option key={k}>{k}</option>)}</select>
        <select aria-label="First entity" value={a} onChange={e=>setA(e.target.value)}><option value="">first</option>{ids.map(i=><option key={i}>{i}</option>)}</select>
        {two&&<select aria-label="Second entity" value={b} onChange={e=>setB(e.target.value)}><option value="">second</option>{ids.map(i=><option key={i}>{i}</option>)}</select>}
        {VALUE.includes(kind)&&<input aria-label="Constraint value" type="number" value={value} onChange={e=>setValue(e.target.value)}/>}
        <button className="primary" disabled={!a||(two&&!b)} onClick={addConstraint}>Add constraint</button></div>
      <ul>{(sketch?.constraints||[]).map((c,i)=><li key={i}>K{i+1} {c.kind} {c.entity||[c.a,c.b].map(q=>Array.isArray(q)?q.join("."):q?.entity||q||"").join(" ")} {typeof c.value==="number"?c.value:""} <button aria-label={"Remove constraint "+(i+1)} onClick={()=>guard(()=>solve({...sketch,constraints:sketch.constraints.filter((_,j)=>j!==i)}))}>Remove</button></li>)}</ul>
    </details>
    <details><summary>Linked dimensions of an assembly</summary>
      {graph&&<table><thead><tr><th>Dimension</th><th>Definition</th><th>Value</th><th>Used by</th></tr></thead><tbody>{graph.parts.flatMap((p,i)=>Object.entries(p.dimensions).map(([k,d])=>{const key=p.id+"."+k,r=graphOut?.dimensions?.[key];return <tr key={key}><td>{key}</td><td>{"value" in d?<input aria-label={key} type="number" value={d.value} onChange={e=>{const g=structuredClone(graph);g.parts[i].dimensions[k].value=Number(e.target.value);setGraph(g)}}/>:d.expr||`${d.measure.part} ${d.measure.property}`}</td><td>{r?`${Number(r.value.toFixed(6))} ${r.unit}`:"-"}</td><td>{(graphOut?.used_by?.[key]||[]).map(k=>k.endsWith("!")?"shape of "+k.slice(0,-1):k).join(", ")}</td></tr>}))}</tbody></table>}
      <button className="primary" disabled={!graph} onClick={()=>guard(async()=>{const {previous,...body}=graph;setGraphOut(await req("/api/workflows/cad.dependency_graph",graphOut?{...body,previous:{bodies:graphOut.bodies}}:body))})}>Recalculate</button>
      {graphOut&&<p>Rebuilt: {graphOut.rebuilt.join(", ")||"none"}. Unchanged: {graphOut.reused.join(", ")||"none"}.</p>}
    </details>
    <details><summary>Company design rules</summary>
      <p>Quantities: min_wall_mm, min_gap_mm, undercut_count, min_draft_deg, min_hole_mm, max_hole_depth_ratio, width_mm, depth_mm, height_mm, volume_mm3.</p>
      {rules.map((r,i)=><div className="button-row" key={i}><input aria-label={"Rule name "+(i+1)} value={r.id} onChange={e=>setRules(rules.map((q,j)=>j===i?{...q,id:e.target.value}:q))}/><input aria-label={"Rule condition "+(i+1)} value={r.require} onChange={e=>setRules(rules.map((q,j)=>j===i?{...q,require:e.target.value}:q))}/><select aria-label={"Rule level "+(i+1)} value={r.severity} onChange={e=>setRules(rules.map((q,j)=>j===i?{...q,severity:e.target.value}:q))}><option>error</option><option>warning</option></select><button onClick={()=>setRules(rules.filter((_,j)=>j!==i))}>Remove</button></div>)}
      <div className="button-row"><button onClick={()=>setRules([...rules,{id:"rule"+(rules.length+1),require:"width_mm<=500",severity:"error"}])}>Add rule</button><button className="primary" onClick={()=>guard(async()=>setRuleOut(await req("/api/workflows/cad.design_rules",{document:documentText?JSON.parse(documentText):(await req("/api/workflows/cad.design_rules/example")).document,rule_set:{owner:"local",version:"draft",rules}})))}>Check model</button></div>
      {ruleOut&&<ul>{ruleOut.rules.map(r=><li key={r.id}>{r.id}: {r.result} {r.measured&&JSON.stringify(r.measured)}</li>)}</ul>}
    </details>
    {error&&<div role="alert" className="error">{error}</div>}
  </div>
}
