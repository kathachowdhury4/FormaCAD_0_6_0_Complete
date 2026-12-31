/* The seven steps that every calculation passes. */
import React from "react";
const NAME={input:"Input",core:"Core",rule:"Rule",upgrade:"Upgrade",evidence:"Evidence",selector:"Selector",release:"Release"};
export function PipelineStrip({flow}){
  return <section className="pipeline" aria-label="Pipeline"><ol>{flow.steps.map(s=><li key={s.step} className={s.state} title={s.text}><b>{NAME[s.step]}</b><span>{s.state}</span></li>)}</ol><p role="status"><strong>{flow.selected==="core"?"Core used":"Upgrade used"}:</strong> {flow.reason}.</p></section>;
}
