/* Pages of the design product. All pages work on the same project, so undo and saving cover everything. */
import React,{useState} from "react";
import {CadStudio} from "./CadStudio.jsx";
import {AssemblyDesk} from "./AssemblyDesk.jsx";
import {DrawingDesk} from "./DrawingDesk.jsx";
import {SheetDesk} from "./SheetDesk.jsx";
import {StrengthDesk} from "./StrengthDesk.jsx";
import "./desk.css";

const PAGES=[["part","Part",CadStudio],["assembly","Assembly",AssemblyDesk],["drawing","Drawing",DrawingDesk],["sheet","Sheet metal",SheetDesk],["strength","Strength and heat",StrengthDesk]];
export function CadDesk(props){
  const [page,setPage]=useState("part"),Page=PAGES.find(p=>p[0]===page)[2];
  const tabs=<div className="desk-tabs" role="tablist" aria-label="Pages">{PAGES.map(([k,t])=><button key={k} type="button" role="tab" aria-selected={page===k} onClick={()=>setPage(k)}>{t}</button>)}</div>;
  return <Page {...props} tabs={tabs} openPage={setPage}/>;
}
