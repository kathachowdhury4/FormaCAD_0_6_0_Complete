/* Result of a workflow for the present input. One question runs at a time; when it is answered, only the newest input is asked. */
import {useEffect,useRef,useState} from "react";

export function useFlow(ask,input){
  const [state,setState]=useState({flow:null,error:"",working:false}),work=useRef({alive:true,busy:false,next:undefined});
  useEffect(()=>{work.current.alive=true;return()=>{work.current.alive=false}},[]);
  useEffect(()=>{
    const w=work.current,run=async()=>{
      w.busy=true;
      while(w.alive&&w.next!==undefined){
        const now=w.next;w.next=undefined;let answer;
        try{answer={flow:await ask(now),error:""}}catch(e){answer={error:e.message}}
        if(w.alive&&w.next===undefined)setState(s=>({...s,...answer,working:false}));
      }
      w.busy=false;
    };
    if(input===null){w.next=undefined;setState({flow:null,error:"",working:false});return}
    w.next=input;setState(s=>({...s,working:true}));if(!w.busy)run();
  },[input]);
  return state;
}
