/* Machining workspace: the milling or the turning screen, by the kind of the open job. */
import React from "react";
import {CamStudio} from "./CamStudio.jsx";
import {TurnStudio} from "./TurnStudio.jsx";

export function CamWorkspace(props){
  const {req,history}=props;
  if(history.doc?.kind==="turning")return <TurnStudio {...props} toMilling={async part=>history.reset(await req("/api/program/propose",{part}))}/>;
  return <CamStudio {...props} toTurning={async(part,material)=>history.reset((await req("/api/pipeline/cam.turning_from_part",{params:{part,material_key:material||"steel"}})).result)}/>;
}
