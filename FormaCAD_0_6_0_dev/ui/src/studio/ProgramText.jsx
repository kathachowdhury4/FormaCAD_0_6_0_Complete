/* Program text with the present line marked; long programs draw only the visible lines. */
import React,{useEffect,useMemo,useRef,useState} from "react";
import {Pick} from "./shared.jsx";

export function ProgramText({text,note,line,onLine,control,setControl,options}){
  const box=useRef(null),rows=useMemo(()=>text?text.split("\n"):[],[text]),[top,setTop]=useState(0),H=18,first=Math.max(0,Math.floor(top/H)-20),part=rows.slice(first,first+120);
  useEffect(()=>{const b=box.current;if(!b||typeof line!=="number")return;const y=line*H;if(y<b.scrollTop+H*3||y>b.scrollTop+b.clientHeight-H*3)b.scrollTop=y-b.clientHeight/2},[line]);
  return <div className="program"><div className="pad"><Pick label="Controller" value={control} options={options} onChange={setControl}/><p className="muted">{note||"No program yet."}</p></div>{rows.length>0&&<div className="code" ref={box} onScroll={e=>setTop(e.target.scrollTop)}><div style={{height:rows.length*H}}><ol style={{transform:`translateY(${first*H}px)`}}>{part.map((r,i)=><li key={first+i} className={first+i===line?"on":""} onClick={()=>onLine(first+i)}>{r||" "}</li>)}</ol></div></div>}</div>;
}
