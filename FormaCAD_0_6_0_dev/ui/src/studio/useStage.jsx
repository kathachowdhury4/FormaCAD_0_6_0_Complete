/* One 3D stage inside a React screen. Handlers are read at the time of the event, so they always see the present state. */
import {useEffect,useRef,useState} from "react";

const EVENTS=["hover","click","down","move","up","double","drag","dragEnd"];
export function useStage(Kind){
  const host=useRef(null),stage=useRef(null),cube=useRef(null),live=useRef({}),[ready,setReady]=useState(false),[broken,setBroken]=useState(false);
  useEffect(()=>{
    const on={camera:c=>cube.current?.(c)};for(const name of EVENTS)on[name]=(...a)=>live.current[name]?.(...a);
    try{stage.current=new Kind(host.current,on);window.formaStage=stage.current;setReady(true)}catch(e){console.warn("3D view is not available",e);setBroken(true)}
    return()=>{stage.current?.dispose();stage.current=null};
  },[]);
  return {host,stage,cube,live,ready,broken};
}
