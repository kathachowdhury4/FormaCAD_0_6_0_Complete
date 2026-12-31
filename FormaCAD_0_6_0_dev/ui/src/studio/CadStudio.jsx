/* Design screen: click faces and edges, draw on faces, drag, round, cut and measure. */
import React,{useCallback,useEffect,useMemo,useRef,useState} from "react";
import {Stage,COLORS,regionsOf} from "./stage.js";
import * as M from "./model.js";
import {ModelPanel} from "./ModelPanel.jsx";
import * as F from "./forms.js";
import {FormFields,PatternFields,WordsPanel} from "./FormPanels.jsx";
import {partOf} from "./assembly.js";
import {FindPanel} from "./LearnedPanels.jsx";
import {Icon,Tool,Group,Num,Text,Pick,ViewCube,ViewBar,SectionBar,useView,saveFile,fileName,askFile,readPart,NoStage} from "./shared.jsx";

const OPS={base:"Base",add:"Add",cut:"Cut",intersect:"Intersect",fillet:"Round",chamfer:"Chamfer",shell:"Hollow",translate:"Move",rotate:"Turn",pattern:"Repeat body",feature_pattern:"Pattern",mirror:"Mirror",push_pull:"Pull face"};
const SHAPES={box:"box",cylinder:"cylinder",tube:"tube",sphere:"sphere",cone:"cone",profile:"sketch",extrude:"sketch",revolve:"cone",sweep:"tube",loft:"cone",polygon_loft:"cone",turned:"cone",swept:"tube",lofted:"cone",sheet_metal:"sketch",native:"file"};
const ICONS={fillet:"fillet",chamfer:"chamfer",shell:"shell",translate:"move",rotate:"redo",pattern:"pattern",feature_pattern:"pattern",mirror:"mirror",push_pull:"pull"};
const FIELD={width:"Width X",depth:"Depth Y",height:"Height",radius:"Radius",top_radius:"Top radius",outer_radius:"Outer radius",inner_radius:"Inner radius",angle:"Angle",distance:"Distance",thickness:"Wall",count:"Count"};
const DENSITY=[["","No material"],["7850","Steel"],["2700","Aluminium"],["4430","Titanium"],["8500","Brass"],["1240","PLA plastic"],["1140","Nylon"]];
const faceTitle=f=>({PLANE:"Flat face",CYLINDER:f.inside?"Hole wall":"Round face",CONE:"Conical face",SPHERE:"Spherical face"}[f.type]||"Free-form face");
const n1=(v,d=2)=>Number(v).toLocaleString("en-US",{maximumFractionDigits:d});
const same=(a,b)=>a.kind===b.kind&&a.index===b.index;

export function CadStudio({req,history,busyTask,onSave,revision,examples,tabs}){
  const [choosing,setChoosing]=useState(false),[wording,setWording]=useState(false),[finding,setFinding]=useState(false);
  const {doc,commit,undo,redo}=history,host=useRef(null),stage=useRef(null),cube=useRef(null),live=useRef({});
  const [scene,setScene]=useState(null),[error,setError]=useState(""),[working,setWorking]=useState(false),[ready,setReady]=useState(false),[broken,setBroken]=useState(false);
  const [picked,setPicked]=useState([]),[hover,setHover]=useState(null),[active,setActive]=useState(null),[mode,setMode]=useState("select"),[view,setView]=useState({mode:"shaded",parallel:false,grid:true,section:null});
  const [stop,setStop]=useState(null),[sketch,setSketch]=useState(null),[pull,setPull]=useState(0),[size,setSize]=useState(2),[ruler,setRuler]=useState([]),[pane,setPane]=useState("steps"),[json,setJson]=useState("");
  const features=doc.features||[],shown=useMemo(()=>stop===null?doc:{...doc,features:features.slice(0,stop)},[doc,stop]);
  const feature=features.find(f=>f.id===active),faces=picked.filter(p=>p.kind==="face"),edges=picked.filter(p=>p.kind==="edge"),face=faces.length===1&&!edges.length?faces[0]:null;

  const findPart=useMemo(()=>partOf(doc),[doc]);
  /* the service rebuilds the solid after each change; an older answer never replaces a newer one */
  const turn=useRef(0),seen=useRef(null);
  useEffect(()=>{
    const id=++turn.current;if(!shown.features?.length){setScene(null);setError("");return}
    setWorking(true);
    req("/api/scene",shown).then(s=>{if(id===turn.current){setScene(s);setError("")}}).catch(e=>{if(id===turn.current)setError(e.message)}).finally(()=>{if(id===turn.current)setWorking(false)});
  },[shown]);
  const change=useCallback((next,label)=>{setPicked([]);setPull(0);commit(next,label)},[commit]);

  /* stage */
  useEffect(()=>{
    const call=name=>(...a)=>live.current[name]?.(...a);
    try{stage.current=new Stage(host.current,{camera:c=>cube.current?.(c),hover:call("hover"),click:call("click"),down:call("down"),move:call("move"),up:call("up"),double:call("double"),drag:call("drag"),dragEnd:call("dragEnd")});window.formaStage=stage.current;setReady(true)}catch(e){console.warn("3D view is not available",e);setBroken(true)}
    return()=>{stage.current?.dispose();stage.current=null};
  },[]);
  useEffect(()=>{if(!ready)return;const fresh=seen.current!==(doc.name||"")&&!!scene;stage.current.setModel(scene,fresh);if(scene)seen.current=doc.name||"";setHover(null)},[scene,ready]);
  useView(stage,view,scene?.properties.bounds_mm,ready);
  useEffect(()=>{stage.current?.mark(mode==="measure"?ruler:picked,hover)},[picked,hover,ruler,mode,scene,ready]);

  /* faces that belong to the active step */
  const own=useMemo(()=>!scene||!active?[]:scene.faces.map((f,index)=>({kind:"face",index,item:f})).filter(q=>q.item.name.startsWith(active+"/")),[scene,active]);
  const choose=(id,add)=>{setActive(id);setPane("steps");if(!add)setPicked([]);setMode("select")};
  useEffect(()=>{if(active&&!picked.length&&mode==="select"&&stage.current&&scene)stage.current.mark(own,hover)},[own,hover,picked,mode]);

  /* arrows: pull a face, or move a step */
  const movable=feature&&!sketch&&mode==="select"&&feature.shape&&!feature.suppressed&&(feature.shape.type==="profile"||Array.isArray(feature.shape.at)||["box","cylinder","tube","sphere","cone"].includes(feature.shape.type))&&!(feature.shape.at||[]).some(M.isExpr);
  const plane=feature?.shape?.plane,frame=useMemo(()=>{
    if(!plane)return M.WORLD.XY;if(plane.origin&&plane.x)return plane;
    const f=scene?.faces.find(q=>q.name===plane.face);return f?.plane||null;
  },[plane,scene]);
  useEffect(()=>{
    const s=stage.current;if(!s||!scene)return;
    if(face&&face.item.type==="PLANE"&&!sketch&&(mode==="select"||mode==="pull"))s.setHandles([{id:"pull",at:face.item.center,dir:face.item.plane.normal,color:COLORS.select}]);
    else if(movable&&!picked.length&&frame&&own.length){
      const c=own.reduce((t,q)=>M.add(t,q.item.center),[0,0,0]).map(v=>v/own.length),y=M.cross(frame.normal,frame.x);
      s.setHandles([{id:"u",at:c,dir:frame.x,color:0xd1242f},{id:"v",at:c,dir:y,color:0x2f9e6e},...(feature.shape.type==="profile"?[]:[{id:"w",at:c,dir:frame.normal,color:0x1769c2}])]);
    }else s.setHandles([]);
    s.setGhost([]);
  },[face?.index,movable,picked.length,scene,sketch,mode,frame,own,ready]);
  const showPull=v=>{const s=stage.current;if(!face)return;s.moveHandles(["pull"],face.item.plane.normal.map(q=>q*v));s.setGhost(Math.abs(v)>1e-6?s.shifted(face.index,v,v>0?COLORS.add:COLORS.cut):[]);s.setNotes([{text:`${v>0?"+":""}${n1(v)} mm`,at:M.add(face.point||face.item.center,face.item.plane.normal,v)}])};
  const stepFor=()=>M.niceStep(stage.current.pixel({clone:()=>stage.current.controls.target.clone()})*4);
  const applyPull=v=>{stage.current?.setNotes([]);if(!v)return showPull(0);const r=M.pushPull(doc,face.item,v);if(r.error){setError(r.error);showPull(0);return}change(r.doc,"Pull face");if(r.kind==="step")setActive(r.id)};
  const shiftOf=(id,v)=>id==="u"?[v,0,0]:id==="v"?[0,v,0]:[0,0,v];

  /* actions with the mouse */
  live.current={
    hover:at=>{if(sketch||!at){setHover(null);return}const s=stage.current,q=s.pick(...at,{edges:mode!=="hole"&&mode!=="sketch"});setHover(h=>q&&h&&same(q,h)?h:q)},
    click:(x,y,e)=>{
      const s=stage.current,q=s.pick(x,y,{edges:mode!=="hole"&&mode!=="sketch"});
      if(mode==="measure"){setRuler(r=>!q?[]:r.length===2?[q]:[...r,q]);return}
      if(mode==="sketch"||mode==="hole"){
        if(q?.item.type!=="PLANE"){setError("Choose a flat face");return}
        setError("");if(mode==="sketch"){beginSketch({face:q.item.name},q.item.plane,q.item.loops);return}
        const c=M.snap(M.toPlane(q.item.plane,q.point),q.item.loops.flat(),stepFor(),0).at,depth=M.round(s.radius()*4,0),id=M.freshId(features,"Hole");
        change(M.addFeature(doc,{id,op:"cut",shape:{type:"profile",loops:[{center:c,radius:M.round(Math.max(M.niceStep(s.radius()/12),.5))}],height:Math.max(depth,1),reverse:true,plane:{face:q.item.name}}}),"Hole");setActive(id);setMode("select");return;
      }
      setActive(null);
      if(!q){setPicked([]);return}
      setPicked(p=>{const has=p.some(o=>same(o,q));return e.shiftKey||e.ctrlKey||e.metaKey?(has?p.filter(o=>!same(o,q)):[...p,q]):has&&p.length===1?[]:[q]});
    },
    double:(x,y)=>{if(sketch){if(sketch.pen.length>2)closePen();return}const q=stage.current.pick(x,y);if(!q)return;const names=q.item.name.split("|").map(t=>t.slice(0,t.indexOf("/"))),id=[...features].reverse().find(f=>names.includes(f.id))?.id;if(id)choose(id)},
    drag:(id,v,e)=>{
      const step=e.altKey?0:stepFor(),w=step?Math.round(v/step)*step:v;live.current.value=w;
      if(id==="pull"){showPull(w);return}
      const s=stage.current,d=shiftOf(id,w),y=M.cross(frame.normal,frame.x),world=M.add(M.add(frame.x.map(q=>q*d[0]),y,d[1]),frame.normal,d[2]);
      s.moveHandles(["u","v","w"],world);s.setGhost(own.map(q=>{const m=s.faceMesh(q.index,s.solidMaterial(feature.op==="cut"?COLORS.cut:COLORS.add,.5));m.position.set(...world);return m}));s.setNotes([{text:`${w>0?"+":""}${n1(w)} mm`,at:M.add(own[0].item.center,world)}]);
    },
    dragEnd:id=>{
      const w=live.current.value||0;live.current.value=0;stage.current.setNotes([]);
      if(id==="pull"){applyPull(w);return}
      if(Math.abs(w)<1e-9){stage.current.moveHandles(["u","v","w"],[0,0,0]);stage.current.setGhost([]);return}
      const d=shiftOf(id,w),s=feature.shape;
      if(s.type==="profile")commit(M.setShape(doc,feature.id,{loops:s.loops.map(l=>M.shiftLoop(l,d))}),"Move step");else commit(M.setShape(doc,feature.id,{at:(s.at||[0,0,0]).map((q,i)=>M.round(q+d[i]))}),"Move step");
    },
    down:(x,y,e)=>sketch?sketchDown(x,y,e):false,move:(x,y)=>sketch?(sketchMove(x,y),!!sketch.draft||sketch.grab!==null):false,up:(x,y,e,down)=>sketch?sketchUp(x,y,down):false,
  };

  /* sketch on a plane */
  function beginSketch(ref,plane,guides=[],loops=[],edit=null,height=null){
    const s=stage.current,all=guides.flat().concat(loops.flatMap(l=>M.loopPoints(l,4))),c=all.length?[0,1].map(k=>(Math.min(...all.map(p=>p[k]))+Math.max(...all.map(p=>p[k])))/2):[0,0],extent=all.length?Math.max(...[0,1].map(k=>Math.max(...all.map(p=>p[k]))-Math.min(...all.map(p=>p[k])))):60;
    setPicked([]);setActive(edit);setView(v=>({...v,parallel:true}));s.setProjection(true);
    setSketch({ref,plane,guides,loops,pen:[],draft:null,grab:null,tool:loops.length?"edit":"rect",edit,step:M.niceStep(extent/40),mode:edit?features.find(f=>f.id===edit).op:features.length?"cut":"base",height:height??M.round(Math.max(M.niceStep(extent/5),1)),cursor:null,chosen:null,...F.start("pull",{loops}),...(edit?F.formOf(features.find(f=>f.id===edit).shape,features.find(f=>f.id===edit).op):{})});
    s.goTo(new (s.controls.target.constructor)(...M.fromPlane(plane,c)),new (s.controls.target.constructor)(...plane.normal),new (s.controls.target.constructor)(...M.cross(plane.normal,plane.x)),extent*.75,s.radius()*2);setMode("select");
  }
  const spot=(x,y)=>{const s=stage.current,p=s.onPlane(x,y,sketch.plane);if(!p)return null;const targets=[...sketch.guides.flat().filter((_,i,a)=>a.length<200),...sketch.loops.flatMap((l,i)=>i===sketch.grab?.loop?[]:l.points||[l.center]),...sketch.pen,[0,0]];return M.snap(M.toPlane(sketch.plane,p),targets,sketch.step,s.pixel(s.controls.target)*9).at};
  function sketchDown(x,y,e){
    if(e.button!==0)return false;const p=spot(x,y);if(!p)return false;
    if(sketch.tool==="edit"){
      const s=stage.current,raw=M.toPlane(sketch.plane,s.onPlane(x,y,sketch.plane)),reach=s.pixel(s.controls.target)*10;let hit=null;
      sketch.loops.forEach((l,i)=>{(l.points||[]).forEach((q,k)=>{if(Math.hypot(q[0]-raw[0],q[1]-raw[1])<reach)hit={loop:i,point:k}});if(l.center){const d=Math.hypot(l.center[0]-raw[0],l.center[1]-raw[1]);if(d<reach)hit={loop:i,point:"center"};else if(Math.abs(d-l.radius)<reach)hit={loop:i,point:"radius"}}});
      if(!hit){const inside=sketch.loops.map((l,i)=>[l,i]).filter(([l])=>regionsOf([M.loopPoints(l),[raw,raw,raw]]).length===1).sort((a,b)=>M.loopArea(a[0])-M.loopArea(b[0]))[0];if(inside)hit={loop:inside[1],point:"all",from:p}}
      setSketch(k=>({...k,grab:hit,chosen:hit?hit.loop:null}));return !!hit;
    }
    if(sketch.tool==="line"){
      const first=sketch.pen[0];if(first&&sketch.pen.length>2&&Math.hypot(first[0]-p[0],first[1]-p[1])<1e-6)closePen();
      else setSketch(k=>k.pen.some(q=>q[0]===p[0]&&q[1]===p[1])?k:{...k,pen:[...k.pen,p]});
      return true;
    }
    setSketch(k=>({...k,draft:{from:p,to:p}}));return true;
  }
  function sketchMove(x,y){
    const p=spot(x,y);if(!p)return;
    setSketch(k=>{
      if(!k)return k;if(k.draft)return {...k,draft:{...k.draft,to:p},cursor:p};
      if(k.grab){const g=k.grab,l=k.loops[g.loop];let next;if(g.point==="all")next=M.shiftLoop(l,[p[0]-g.from[0],p[1]-g.from[1]]);else if(g.point==="center")next={...l,center:p};else if(g.point==="radius")next={...l,radius:Math.max(M.round(Math.hypot(p[0]-l.center[0],p[1]-l.center[1])),.01)};else{const r=M.asRectangle(l);next=r?M.rectangle(l.points[(g.point+2)%4],p):{points:l.points.map((q,i)=>i===g.point?p:q)};if(r&&(next.points[0][0]===next.points[2][0]||next.points[0][1]===next.points[2][1]))return k;if(r)return {...k,cursor:p,loops:k.loops.map((q,i)=>i===g.loop?next:q),grab:{...g,point:next.points.findIndex(q=>q[0]===p[0]&&q[1]===p[1])}}}return {...k,cursor:p,grab:g.point==="all"?{...g,from:p}:g,loops:k.loops.map((q,i)=>i===g.loop?next:q)}}
      return {...k,cursor:p};
    });
  }
  function sketchUp(x,y,down){
    if(sketch.grab){setSketch(k=>({...k,grab:null}));return true}
    if(!sketch.draft)return sketch.tool==="line";
    setSketch(k=>{const {from,to}=k.draft,l=k.tool==="rect"?M.rectangle(from,to):{center:from,radius:M.round(Math.hypot(to[0]-from[0],to[1]-from[1]))},ok=k.tool==="rect"?from[0]!==to[0]&&from[1]!==to[1]:l.radius>0;return {...k,draft:null,loops:ok?[...k.loops,l]:k.loops,chosen:ok?k.loops.length:k.chosen}});return true;
  }
  const closePen=()=>setSketch(k=>k.pen.length>2?{...k,loops:[...k.loops,{points:k.pen}],pen:[],chosen:k.loops.length}:k);
  useEffect(()=>{
    const s=stage.current;if(!s||!sketch)return;const {plane,loops,pen,draft,cursor}=sketch,W=(p,h=0)=>M.fromPlane(plane,p,h),out=[],notes=[];
    for(const g of sketch.guides)if(g.length>1)out.push(s.line(g.map(p=>W(p)),0x7d8b99,{closed:true,width:1.5}));
    const all=[...loops,...(draft&&(draft.from[0]!==draft.to[0]||draft.from[1]!==draft.to[1])?[sketch.tool==="rect"?M.rectangle(draft.from,draft.to):{center:draft.from,radius:Math.hypot(draft.to[0]-draft.from[0],draft.to[1]-draft.from[1])}]:[])];
    all.forEach((l,i)=>{
      const p=M.loopPoints(l,96),on=i===sketch.chosen||i>=loops.length;out.push(s.line(p.map(q=>W(q)),on?COLORS.select:COLORS.feed,{closed:true,width:on?3:2.5}));for(const q of l.points||[l.center])out.push(s.dot(W(q),on?COLORS.select:COLORS.feed,4));
      if(on){const r=M.asRectangle(l);if(r){notes.push({text:`${n1(r.w)}`,at:W([r.x+r.w/2,r.y])},{text:`${n1(r.h)}`,at:W([r.x+r.w,r.y+r.h/2])})}else if(l.radius)notes.push({text:`⌀ ${n1(2*l.radius)}`,at:W([l.center[0],l.center[1]+l.radius])})}
    });
    if(pen.length){const p=cursor?[...pen,cursor]:pen;if(p.length>1){out.push(s.line(p.map(q=>W(q)),COLORS.select,{width:2.5}));if(cursor)notes.push({text:n1(Math.hypot(cursor[0]-pen[pen.length-1][0],cursor[1]-pen[pen.length-1][1])),at:W([(cursor[0]+pen[pen.length-1][0])/2,(cursor[1]+pen[pen.length-1][1])/2])})}for(const q of pen)out.push(s.dot(W(q),COLORS.select,4))}
    if(cursor&&sketch.tool!=="edit")out.push(s.dot(W(cursor),COLORS.hover,4.500));
    for(const g of F.guides(sketch))out.push(s.line(g.map(q=>W(q,q[2])),sketch.form==="loft"?COLORS.add:COLORS.bad,{width:2.5}));
    if(sketch.form==="pull"&&all.length&&typeof sketch.height==="number"&&all.every(l=>l.points?M.loopArea(l)>0:l.radius>0)){try{out.push(...s.prism(plane,regionsOf(all.map(l=>M.loopPoints(l,48))),0,sketch.mode==="cut"?-sketch.height:sketch.height,sketch.mode==="cut"?COLORS.cut:COLORS.add))}catch{/* an outline that crosses itself has no preview; the service names the fault */}}
    s.setHandles([]);s.setGhost(out);s.setNotes(notes);
  },[sketch]);
  const leaveSketch=()=>{setSketch(null);stage.current?.setGhost([]);stage.current?.setNotes([]);setView(v=>({...v,parallel:false}));setTimeout(()=>stage.current?.fit("iso"),30)};
  const finishSketch=()=>{
    const k=sketch,shape=k.form!=="pull"?F.shapeOf(k):{type:"profile",loops:k.loops,height:k.height,...(k.mode==="cut"?{reverse:true}:{}),plane:k.ref};
    if(k.edit){const f=features.find(q=>q.id===k.edit);change(M.replaceFeature(doc,k.edit,{...f,op:f.op==="base"?"base":k.mode,shape}),"Edit sketch");setActive(k.edit)}
    else{const id=M.freshId(features,k.mode==="cut"?"Pocket":"Body");change(M.addFeature(doc,{id,op:features.length?k.mode:"base",shape}),"Sketch");setActive(id)}
    leaveSketch();
  };
  const editSketch=f=>{const p=f.shape.plane,q=p.face?scene?.faces.find(o=>o.name===p.face):null;if(p.face&&!q){setError(`The face ${p.face} is not in the model shown`);return}beginSketch(p,q?q.plane:p,q?q.loops:[],f.shape.loops,f.id,f.shape.height)};

  /* steps from buttons */
  const primitive=type=>{
    const r=scene?.properties.bounds_mm,k=r?M.niceStep(Math.max(...scene.properties.dimensions_mm)/4):20,at=r?[M.round((r[0][0]+r[1][0])/2,1),M.round((r[0][1]+r[1][1])/2,1),M.round(r[1][2])]:[0,0,0];
    const shape={box:{type,width:2*k,depth:2*k,height:k},cylinder:{type,radius:k/2,height:k},tube:{type,outer_radius:k/2,inner_radius:k/4,height:k},sphere:{type,radius:k/2},cone:{type,radius:k/2,top_radius:k/4,height:k}}[type],id=M.freshId(features,type[0].toUpperCase()+type.slice(1));
    change(M.addFeature(doc,{id,op:features.length?"add":"base",shape:{...shape,at}}),`Add ${type}`);setActive(id);
  };
  const pairs=()=>[...new Set(edges.map(e=>e.item.name))].map(n=>n.split("|"));
  const blend=op=>{const id=M.freshId(features,op==="fillet"?"Round":"Chamfer");change(M.addFeature(doc,{id,op,[op==="fillet"?"radius":"distance"]:size,edges:pairs()}),OPS[op]);setActive(id)};
  const hollow=()=>{const id=M.freshId(features,"Hollow");change(M.addFeature(doc,{id,op:"shell",thickness:size,open_faces:faces.map(f=>f.item.name)}),"Hollow");setActive(id)};
  const repeat=()=>{const id=M.freshId(features,"Pattern"),d=scene.properties.dimensions_mm;change(M.addFeature(doc,{id,op:"feature_pattern",source_feature:active,layout:"linear",count:3,pitch:[M.round(d[0]/5,1),0,0]}),"Pattern");setActive(id)};
  const mirror=()=>{const id=M.freshId(features,"Mirror");change(M.addFeature(doc,{id,op:"mirror",plane:"YZ",at:M.round(scene.properties.bounds_mm[1][0]),combine:true}),"Mirror");setActive(id)};
  const remove=id=>{const used=M.usersOf(doc,id);if(used.length){setError(`${id} is used by ${used.join(", ")}. Remove these steps first.`);return}if(doc.features[0].id===id&&features.length>1){setError("The base can only be removed when it is the last step");return}setActive(null);setStop(null);change(M.removeFeature(doc,id),"Remove step")};
  const exportAs=fmt=>busyTask(async()=>{const r=await fetch(`/api/export/${fmt}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(doc)});if(!r.ok)throw new Error((await r.json()).error||"Export failed");saveFile(await r.blob(),"",fileName(doc.name,fmt==="step"?"step":fmt))});
  const open=()=>busyTask(async()=>{const f=await askFile(".step,.stp,.iges,.igs,.brep,.json");if(!f)return;const d=await readPart(req,f);if(!Array.isArray(d.features))throw new Error("This project has no design steps");seen.current=null;setActive(null);setPicked([]);history.reset(M.withIds(d))});

  /* keys */
  useEffect(()=>{
    const key=e=>{
      if(/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName))return;const c=e.ctrlKey||e.metaKey,k=e.key.toLowerCase(),s=stage.current;
      if(c&&k==="z"){e.preventDefault();e.shiftKey?redo():undo()}else if(c&&k==="y"){e.preventDefault();redo()}else if(c&&k==="s"){e.preventDefault();onSave()}
      else if(c)return;
      else if(k==="escape"){if(sketch){if(sketch.pen.length)setSketch(q=>({...q,pen:[]}));else leaveSketch()}else{setMode("select");setPicked([]);setActive(null);setRuler([]);s?.setNotes([])}}
      else if(k==="enter"&&sketch){if(sketch.pen.length>2)closePen();else if(!F.lacks(sketch))finishSketch()}
      else if(k==="delete"||k==="backspace"){if(sketch){if(sketch.chosen!==null)setSketch(q=>({...q,loops:q.loops.filter((_,i)=>i!==q.chosen),chosen:null}))}else if(active)remove(active)}
      else if(k==="f")s?.fit();else if("0123456".includes(k))s?.fit(["iso","top","front","right","back","left","bottom"][Number(k)]);
      else if(k==="m"&&!sketch){setMode(mode==="measure"?"select":"measure");setRuler([])}else if(k==="s"&&!sketch)startSketch();else if(k==="h"&&!sketch)setMode("hole");
    };
    window.addEventListener("keydown",key);return()=>window.removeEventListener("keydown",key);
  });
  const startSketch=()=>{setActive(null);if(face?.item.type==="PLANE")beginSketch({face:face.item.name},face.item.plane,face.item.loops);else if(!features.length)beginSketch(M.WORLD.XY,M.WORLD.XY);else{setPicked([]);setMode("sketch")}};
  const reading=M.measure(...ruler.length===2?ruler:[ruler[0]]);
  useEffect(()=>{const s=stage.current;if(!s||sketch)return;if(mode==="measure"&&reading){s.setGhost([s.line([reading.from,reading.to],COLORS.bad,{width:2.500}),s.dot(reading.from,COLORS.bad,4),s.dot(reading.to,COLORS.bad,4)]);s.setNotes([{text:`${n1(reading.value,3)} ${reading.unit}`,at:reading.from.map((v,i)=>(v+reading.to[i])/2)}])}else if(mode==="measure"){s.setGhost([]);s.setNotes([])}},[ruler,mode]);
  const leaveMeasure=()=>{setRuler([]);stage.current?.setGhost([]);stage.current?.setNotes([])};

  const p=scene?.properties,hint=sketch?{rect:"Drag from corner to corner.",circle:"Drag from the centre outwards.",line:"Click corner after corner. Click the first corner again to close.",edit:"Drag a corner, a centre or a whole shape."}[sketch.tool]:mode==="sketch"?"Click the flat face to draw on.":mode==="hole"?"Click a flat face where the hole starts.":mode==="measure"?(ruler.length===1?"Click the second face, edge or point.":"Click two faces, edges or points."):face?"Drag the arrow to pull or push the face. Hold Alt for free steps.":feature&&movable?"Drag an arrow to move the step.":"Click a face or an edge. Shift adds to the selection. Double-click opens its step.";
  return <div className="studio">
    <div className="ribbon" role="toolbar" aria-label="Design tools">{tabs}
      <Group name="File"><Tool icon="open" label="Open" tip="Open a project, STEP, IGES or BREP file" onClick={open}/><Tool icon="save" label="Save" tip="Save a revision (Ctrl+S)" onClick={onSave}/><details className="menu"><summary className="tool"><Icon name="download"/><span>Export</span></summary><div>{["step","stl","iges","brep"].map(f=><button key={f} onClick={e=>{e.target.closest("details").open=false;exportAs(f)}}>{f.toUpperCase()}</button>)}<button onClick={e=>{e.target.closest("details").open=false;saveFile(JSON.stringify(doc,null,1),"application/json",fileName(doc.name,"json"))}}>Project file</button><button onClick={e=>{e.target.closest("details").open=false;fetch(stage.current.picture()).then(r=>r.blob()).then(b=>saveFile(b,"",fileName(doc.name,"png")))}}>Picture</button></div></details></Group>
      <Group name="History"><Tool small icon="undo" label="Undo" tip={history.canUndo?`Undo: ${history.canUndo} (Ctrl+Z)`:"Nothing to undo"} disabled={!history.canUndo||!!sketch} onClick={undo}/><Tool small icon="redo" label="Redo" tip={history.canRedo?`Redo: ${history.canRedo} (Ctrl+Y)`:"Nothing to redo"} disabled={!history.canRedo||!!sketch} onClick={redo}/></Group>
      <Group name="Create"><Tool icon="sketch" label="Sketch" tip="Draw on a face (S)" active={mode==="sketch"||!!sketch} disabled={!!sketch} onClick={startSketch}/><Tool icon="list" label="Describe" tip="Describe a part in words" active={wording} disabled={!!sketch} onClick={()=>{setChoosing(false);setFinding(false);setWording(!wording)}}/>{["box","cylinder","tube","sphere","cone"].map(t=><Tool key={t} icon={t} label={t[0].toUpperCase()+t.slice(1)} disabled={!!sketch} onClick={()=>primitive(t)}/>)}</Group>
      <Group name="Change"><Tool icon="hole" label="Hole" tip="Hole on a face (H)" active={mode==="hole"} disabled={!scene||!!sketch} onClick={()=>{setPicked([]);setActive(null);setMode(mode==="hole"?"select":"hole")}}/><Tool icon="fillet" label="Round" tip="Round the chosen edges" disabled={!edges.length} onClick={()=>blend("fillet")}/><Tool icon="chamfer" label="Chamfer" tip="Chamfer the chosen edges" disabled={!edges.length} onClick={()=>blend("chamfer")}/><Tool icon="shell" label="Hollow" tip="Hollow the body, open at the chosen faces" disabled={!faces.length} onClick={hollow}/><Tool icon="pattern" label="Pattern" tip="Repeat the chosen step" disabled={!feature||!["add","cut","feature_pattern"].includes(feature.op)} onClick={repeat}/><Tool icon="mirror" label="Mirror" disabled={!scene||!!sketch} onClick={mirror}/></Group>
      <Group name="Check"><Tool icon="measure" label="Measure" tip="Distances and angles (M)" active={mode==="measure"} disabled={!scene||!!sketch} onClick={()=>{leaveMeasure();setPicked([]);setActive(null);setMode(mode==="measure"?"select":"measure")}}/><Tool icon="pattern" label="Models" tip="Engineering models: core first, upgrade only if it is better" active={choosing} disabled={!!sketch} onClick={()=>{setWording(false);setFinding(false);setChoosing(!choosing)}}/><Tool icon="eye" label="Find" tip="Find holes, pockets and ribs, and similar parts" active={finding} disabled={!scene||!!sketch} onClick={()=>{setWording(false);setChoosing(false);setFinding(!finding)}}/></Group>
      {examples}
    </div>
    <aside className="left" aria-label="Design steps">
      <div className="tabs" role="tablist">{[["steps","Steps"],["values","Values"],["text","Text"]].map(([k,t])=><button key={k} role="tab" aria-selected={pane===k} onClick={()=>{setPane(k);if(k==="text")setJson(JSON.stringify(doc,null,2))}}>{t}</button>)}</div>
      {pane==="steps"&&<><ol className="steps">{features.map((f,i)=><li key={f.id} className={`${f.id===active?"on":""}${f.suppressed?" off":""}${stop!==null&&i>=stop?" later":""}${error.startsWith(`Step ${f.id}:`)?" fault":""}`}><button className="name" onClick={()=>choose(f.id)}><Icon name={ICONS[f.op]||SHAPES[f.shape?.type]||"box"} size={16}/><span>{f.id}<small>{OPS[f.op]||f.op}{f.shape?.type&&f.shape.type!=="profile"?` · ${f.shape.type}`:""}</small></span></button>{i>0&&<button aria-label={f.suppressed?`Switch ${f.id} on`:`Switch ${f.id} off`} title={f.suppressed?"Switch on":"Switch off"} onClick={()=>change(M.replaceFeature(doc,f.id,f.suppressed?(({suppressed,...r})=>r)(f):{...f,suppressed:true}),f.suppressed?"Switch step on":"Switch step off")}><Icon name={f.suppressed?"off":"eye"} size={15}/></button>}</li>)}</ol>
        {!features.length&&<p className="empty">Start with <b>Sketch</b> or a basic shape, or open a file.</p>}
        {features.length>1&&<label className="roll">Show the model up to step <input type="range" min="1" max={features.length} value={stop??features.length} onChange={e=>{const v=Number(e.target.value);setPicked([]);setStop(v===features.length?null:v)}}/><b>{stop??features.length} of {features.length}</b></label>}</>}
      {pane==="values"&&<Values doc={doc} change={change}/>}
      {pane==="text"&&<div className="json"><textarea spellCheck={false} aria-label="Project text" value={json} onChange={e=>setJson(e.target.value)}/><button className="primary" onClick={()=>{try{const d=JSON.parse(json);if(!Array.isArray(d.features))throw new Error("The text needs a list of features");change(M.withIds(d),"Edit text");setError("")}catch(e){setError(`Text not used: ${e.message}`)}}}>Use this text</button></div>}
    </aside>
    <div className={`stage ${sketch?"drawing":mode}`} ref={host}>
      {broken&&<NoStage/>}
      <ViewCube stage={stage} camera={cube}/><ViewBar stage={stage} view={view} setView={setView}/>
      {view.section&&p&&<SectionBar section={view.section} bounds={p.bounds_mm} onChange={s=>setView({...view,section:s})}/>}
      {sketch&&<div className="sketch-bar" role="toolbar" aria-label="Sketch tools">{[["rect","Rectangle"],["circle","Circle"],["line","Outline"],["edit","Change"]].map(([k,t])=><button key={k} aria-pressed={sketch.tool===k} onClick={()=>setSketch({...sketch,tool:k,pen:[]})}>{t}</button>)}<label>Grid <select aria-label="Grid step" value={sketch.step} onChange={e=>setSketch({...sketch,step:Number(e.target.value)})}>{[...new Set([0,.1,.5,1,2,5,10,sketch.step])].sort((a,b)=>a-b).map(v=><option key={v} value={v}>{v||"Free"}</option>)}</select></label></div>}
      {error&&<div className="fault" role="alert"><span>{error}</span><button aria-label="Close message" onClick={()=>setError("")}><Icon name="close" size={14}/></button></div>}
      <div className="hint-bar">{working?"Building the solid…":hint}</div>
    </div>
    <aside className="right" aria-label="Properties">
      {choosing?<ModelPanel req={req} busyTask={busyTask} onError={setError} close={()=>setChoosing(false)}/>:finding&&!sketch?<FindPanel req={req} part={findPart} close={()=>setFinding(false)} choose={names=>{setActive(null);setMode("select");setPicked(scene.faces.map((item,index)=>({kind:"face",index,item,point:item.center})).filter(q=>names.includes(q.item.name)))}} open={id=>busyTask(async()=>{const r=await req(`/api/projects/${id}`);seen.current=null;setFinding(false);setActive(null);change(M.withIds(r.data),"Open similar part")})}/>:wording&&!sketch?<WordsPanel req={req} doc={doc} part={partOf(doc)} close={()=>setWording(false)} use={d=>{setActive(null);setStop(null);if(d.name!==doc.name)seen.current=null;change(d,"Describe part")}}/>:sketch?<SketchPanel sketch={sketch} setSketch={setSketch} first={!features.length||features[0]?.id===sketch.edit} onPlane={v=>beginSketch(M.WORLD[v],M.WORLD[v],[],sketch.loops,sketch.edit,sketch.height)} onDone={finishSketch} onCancel={leaveSketch}/>:
      mode==="measure"?<section><h3>Measure</h3>{reading?<><p>{reading.what}</p><p className="big">{n1(reading.value,3)} {reading.unit}</p></>:<p className="muted">{hint}</p>}{ruler.length===1&&<Facts q={ruler[0]}/>}<button onClick={()=>{leaveMeasure();setMode("select")}}>Finish</button></section>:
      edges.length?<section><h3>{edges.length===1?"Edge":`${edges.length} edges`}</h3>{edges.length===1&&<Facts q={edges[0]}/>}{faces.length>0&&<p className="muted">Faces in the selection are not used here.</p>}<Num label="Size" value={size} min={.001} plain onChange={setSize}/><div className="row"><button className="primary" onClick={()=>blend("fillet")}>Round</button><button onClick={()=>blend("chamfer")}>Chamfer</button></div></section>:
      face?<section><h3>{faceTitle(face.item)}</h3><Facts q={face}/>{face.item.type==="PLANE"&&<><Num label="Pull (+) or push (−)" value={pull} plain onChange={v=>{setPull(v);showPull(v)}}/><div className="row"><button className="primary" disabled={!pull} onClick={()=>applyPull(pull)}>Apply</button><button onClick={startSketch}>Sketch here</button></div><hr/><Num label="Wall" value={size} min={.001} plain onChange={setSize}/><button onClick={hollow}>Hollow, open here</button></>}{face.item.type==="CYLINDER"&&<Num label="Diameter" value={M.round(face.item.radius*2)} min={.001} plain onChange={v=>{const d=M.changeRadius(doc,face.item,v/2);if(d)change(d,"Change diameter");else setError("Change this diameter in the step that made it")}}/>}<button onClick={()=>choose(face.item.name.slice(0,face.item.name.indexOf("/")))}>Open its step</button></section>:
      faces.length>1?<section><h3>{faces.length} faces</h3><p className="muted">Hollow the body and leave these faces open.</p><Num label="Wall" value={size} min={.001} plain onChange={setSize}/><button className="primary" onClick={hollow}>Hollow</button></section>:
      feature?<StepPanel key={feature.id} f={feature} size={scene?.properties.dimensions_mm} doc={doc} change={(d,l)=>commit(d,l)} remove={remove} move={k=>change(M.moveFeature(doc,feature.id,k),"Change order")} editSketch={editSketch} index={features.indexOf(feature)} last={features.length-1} rename={id=>{const from=feature.id;if(!id||features.some(f=>f.id===id)||/[|/\[\]:]/.test(id)){setError("Choose another name; / | : and brackets are not allowed");return}const swap=v=>typeof v==="string"?(v===from?id:v.startsWith(from+"/")?id+v.slice(from.length):v):Array.isArray(v)?v.map(swap):v&&typeof v==="object"?Object.fromEntries(Object.entries(v).map(([k,q])=>[k,["op","type","selector","layout"].includes(k)?q:swap(q)])):v;commit({...doc,features:doc.features.map(swap)},"Rename");setActive(id)}}/>:
      <section><h3>Part</h3><Text label="Name" value={doc.name||""} onChange={v=>{seen.current=v;commit({...doc,name:v},"Rename part")}}/>{p?<dl><dt>Size</dt><dd>{p.dimensions_mm.map(v=>n1(v)).join(" × ")} mm</dd><dt>Volume</dt><dd>{n1(p.volume_mm3)} mm³</dd><dt>Surface</dt><dd>{n1(p.area_mm2)} mm²</dd>{p.mass_kg!==undefined&&<><dt>Mass</dt><dd>{n1(p.mass_kg,4)} kg</dd></>}<dt>Faces, edges</dt><dd>{p.faces}, {p.edges}</dd><dt>Bodies</dt><dd>{p.solids}</dd></dl>:<p className="muted">No solid yet.</p>}<Pick label="Material" value={String(doc.density||"")} options={DENSITY.some(([v])=>v===String(doc.density||""))?DENSITY:[...DENSITY,[String(doc.density),`${doc.density} kg/m³`]]} onChange={v=>{const {density,...r}=doc;commit(v?{...r,density:Number(v)}:r,"Material")}}/>{revision&&<p className="muted">Saved as revision {revision.revision}</p>}</section>}
    </aside>
  </div>;
}
function Facts({q}){
  const i=q.item;
  return <dl>{q.kind==="face"?<><dt>Area</dt><dd>{n1(i.area)} mm²</dd>{i.radius&&<><dt>Diameter</dt><dd>{n1(2*i.radius,3)} mm</dd></>}{i.plane&&<><dt>Looks to</dt><dd>{i.plane.normal.map(v=>n1(v,2)).join(", ")}</dd></>}<dt>Name</dt><dd>{i.name}</dd></>:<><dt>Length</dt><dd>{n1(i.length,3)} mm</dd>{i.radius&&<><dt>Radius</dt><dd>{n1(i.radius,3)} mm</dd></>}<dt>Between</dt><dd>{i.name.split("|").join(" and ")}</dd></>}</dl>;
}
function SketchPanel({sketch:k,setSketch,onPlane,first,onDone,onCancel}){
  const l=k.chosen!==null?k.loops[k.chosen]:null,r=l&&M.asRectangle(l),put=v=>setSketch({...k,loops:k.loops.map((q,i)=>i===k.chosen?v:q)}),rect=(x,y,w,h)=>put(M.rectangle([x,y],[x+w,y+h]));
  return <section><h3>{k.edit?"Change sketch":"New sketch"}</h3>{!first&&<div className="seg" role="group" aria-label="Effect"><button aria-pressed={k.mode==="add"} onClick={()=>setSketch({...k,mode:"add"})}>Add material</button><button aria-pressed={k.mode==="cut"} onClick={()=>setSketch({...k,mode:"cut"})}>Cut material</button></div>}{first&&!k.ref.face&&<Pick label="Drawn on" value={Object.keys(M.WORLD).find(q=>JSON.stringify(M.WORLD[q].normal)===JSON.stringify(k.ref.normal))||"XY"} options={[["XY","Ground plane"],["XZ","Front plane"],["YZ","Side plane"]]} onChange={onPlane}/>}<FormFields {...{sketch:k,setSketch}}/>{k.form==="pull"&&<Num label={k.mode==="cut"?"Depth":"Height"} value={k.height} min={.001} onChange={v=>setSketch({...k,height:v})}/>}
    {l&&<><hr/><h4>{r?"Rectangle":l.radius?"Circle":`Outline, ${l.points.length} corners`}</h4>{r&&<div className="pair"><Num label="Left" value={r.x} plain onChange={v=>rect(v,r.y,r.w,r.h)}/><Num label="Bottom" value={r.y} plain onChange={v=>rect(r.x,v,r.w,r.h)}/><Num label="Width" value={r.w} min={.001} plain onChange={v=>rect(r.x,r.y,v,r.h)}/><Num label="Height" value={r.h} min={.001} plain onChange={v=>rect(r.x,r.y,r.w,v)}/></div>}{l.radius!==undefined&&<div className="pair"><Num label="Centre 1" value={l.center[0]} plain onChange={v=>put({...l,center:[v,l.center[1]]})}/><Num label="Centre 2" value={l.center[1]} plain onChange={v=>put({...l,center:[l.center[0],v]})}/><Num label="Diameter" value={M.round(2*l.radius)} min={.001} plain onChange={v=>put({...l,radius:v/2})}/></div>}{l.points&&!r&&<div className="pair">{l.points.slice(0,12).map((q,i)=><React.Fragment key={i}>{[0,1].map(a=><Num key={a} label={`${i+1} ${"XY"[a]}`} value={q[a]} plain onChange={v=>put({points:l.points.map((o,j)=>j===i?o.map((c,b)=>b===a?v:c):o)})}/>)}</React.Fragment>)}</div>}<button onClick={()=>setSketch({...k,loops:k.loops.filter((_,i)=>i!==k.chosen),chosen:null})}>Remove shape</button></>}
    <p className="muted">{F.lacks(k)||`${k.loops.length} closed ${k.loops.length===1?"shape":"shapes"}. A shape inside another one becomes a hole.`}</p><div className="row"><button className="primary" disabled={!!F.lacks(k)} onClick={onDone}>Finish sketch</button><button onClick={onCancel}>Cancel</button></div></section>;
}
function StepPanel({f,size,doc,change,remove,move,editSketch,index,last,rename}){
  const s=f.shape,put=(k,v,label="Change value")=>change(M.replaceFeature(doc,f.id,{...f,[k]:v}),label),shape=(k,v)=>change(M.setShape(doc,f.id,{[k]:v}),"Change value"),axes=(label,list,set,unit)=><div className="triple">{(list||[0,0,0]).map((v,i)=><Num key={i} label={`${label} ${"XYZ"[i]}`} value={v} unit={unit??"mm"} onChange={q=>set((list||[0,0,0]).map((o,j)=>j===i?q:o))}/>)}</div>;
  return <section><h3>{OPS[f.op]||f.op}</h3><Text label="Name" value={f.id} onChange={rename}/>{["add","cut","intersect"].includes(f.op)&&!s?.plane&&<Pick label="Effect" value={f.op} options={[["add","Add material"],["cut","Cut material"],["intersect","Keep the overlap"]]} onChange={v=>put("op",v,"Change effect")}/>}
    {s&&Object.entries(FIELD).filter(([k])=>k in s).map(([k,t])=><Num key={k} label={s.type==="profile"&&k==="height"&&f.op==="cut"?"Depth":t} value={s[k]} unit={k==="angle"?"°":"mm"} onChange={v=>shape(k,v)}/>)}
    {s&&!s.plane&&s.type!=="native"&&axes("At",s.at,v=>shape("at",v))}
    {F.DRAWN.includes(s?.type)&&<><p className="muted">{s.plane?.face?`Drawn on ${s.plane.face}; it follows this face.`:"Drawn on a fixed plane."}</p><button className="primary" onClick={()=>editSketch(f)}>Change sketch</button></>}
    {s&&["extrude","revolve","sweep","loft","polygon_loft"].includes(s.type)&&<p className="muted">Its points can be changed under Text.</p>}
    {!s&&f.op!=="feature_pattern"&&Object.entries(FIELD).filter(([k])=>k in f).map(([k,t])=><Num key={k} label={t} value={f[k]} unit={k==="angle"?"°":k==="count"?"":"mm"} onChange={v=>put(k,v)}/>)}
    {f.op==="translate"&&axes("Move",f.delta,v=>put("delta",v))}{f.op==="rotate"&&axes("Axis",f.axis,v=>put("axis",v),"")}{f.op==="pattern"&&axes("Step",f.delta,v=>put("delta",v))}
    {f.op==="feature_pattern"&&<PatternFields f={f} size={size||[60,40,20]} change={v=>change(M.replaceFeature(doc,f.id,v),"Change pattern")}/>}
    {f.op==="mirror"&&<Pick label="Plane" value={f.plane||"YZ"} options={[["YZ","YZ, left and right"],["XZ","XZ, front and back"],["XY","XY, top and bottom"]]} onChange={v=>put("plane",v)}/>}{f.op==="mirror"&&<Num label="Plane at" value={f.at??0} onChange={v=>put("at",v)}/>}
    {f.edges&&<p className="muted">{f.edges.length} edge {f.edges.length===1?"reference":"references"}: {f.edges.map(e=>e.join(" and ")).join("; ")}</p>}{f.open_faces&&<p className="muted">Open at {f.open_faces.join(", ")}</p>}{f.op==="push_pull"&&<p className="muted">Moves {f.face}</p>}
    <hr/><div className="row"><button disabled={index<2} aria-label="Earlier" title="Move earlier" onClick={()=>move(-1)}><Icon name="up" size={15}/></button><button disabled={index<1||index>=last} aria-label="Later" title="Move later" onClick={()=>move(1)}><Icon name="down" size={15}/></button><button className="danger" onClick={()=>remove(f.id)}><Icon name="trash" size={15}/> Remove</button></div></section>;
}
function Values({doc,change}){
  const rows=Object.entries(doc.parameters||{}),[name,setName]=useState("");
  const add=()=>{if(!/^[A-Za-z_]\w*$/.test(name)||(doc.parameters||{})[name]!==undefined)return;change({...doc,parameters:{...doc.parameters,[name]:10}},"Add value");setName("")};
  return <div className="values"><p className="muted">A field that starts with “=” can use these names, for example =width/2.</p>{rows.map(([k,v])=><div key={k} className="value"><Num label={k} value={v} unit="" onChange={q=>change({...doc,parameters:{...doc.parameters,[k]:q}},"Change value")}/><button aria-label={`Remove ${k}`} onClick={()=>{const {[k]:_,...r}=doc.parameters;change({...doc,parameters:r},"Remove value")}}><Icon name="trash" size={14}/></button></div>)}<div className="row"><input aria-label="New name" placeholder="new name" value={name} onChange={e=>setName(e.target.value)} onKeyDown={e=>{e.stopPropagation();if(e.key==="Enter")add()}}/><button onClick={add}>Add</button></div></div>;
}
