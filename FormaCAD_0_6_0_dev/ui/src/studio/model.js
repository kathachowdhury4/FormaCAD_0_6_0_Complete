/* Pure functions on the feature document. No drawing and no requests, so they can be tested alone. */
export const round=(v,d=4)=>{const k=10**d;return Math.round(v*k)/k+0};
export const isExpr=v=>v!==null&&typeof v==="object"&&"$expr" in v;
export const show=v=>isExpr(v)?"="+v.$expr:v===undefined||v===null?"":String(v);
/** Text of a field: a number, or a formula that starts with "=". Returns undefined while the text is not usable. */
export function readValue(text){
  const t=String(text).trim();
  if(t.startsWith("="))return t.length>1?{$expr:t.slice(1).trim()}:undefined;
  if(t===""||!Number.isFinite(Number(t)))return undefined;
  return Number(t);
}
export function freshId(features,stem){
  const used=new Set(features.map(f=>f.id));
  for(let n=1;;n++)if(!used.has(`${stem}${n}`))return `${stem}${n}`;
}
export const withIds=doc=>({...doc,features:(doc.features||[]).map((f,i)=>f.id?f:{...f,id:`F${i+1}`})});
export const replaceFeature=(doc,id,next)=>({...doc,features:doc.features.map(f=>f.id===id?next:f)});
export const setShape=(doc,id,values)=>{const f=doc.features.find(q=>q.id===id);return replaceFeature(doc,id,{...f,shape:{...f.shape,...values}})};
export const addFeature=(doc,f)=>({...doc,features:[...doc.features,f]});
/** Names of later steps that refer to a step by its faces or as a pattern source. */
export function usersOf(doc,id){
  const text=new RegExp(`"${id.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")}(/|")`);
  return doc.features.filter(f=>f.id!==id&&text.test(JSON.stringify({...f,id:undefined}))).map(f=>f.id);
}
export function removeFeature(doc,id){
  const f=doc.features.find(q=>q.id===id);
  if(!f)return doc;
  return {...doc,features:doc.features.filter(q=>q.id!==id)};
}
export function moveFeature(doc,id,step){
  const rows=[...doc.features],i=rows.findIndex(f=>f.id===id),j=i+step;
  if(i<1||j<1||j>=rows.length)return doc;
  [rows[i],rows[j]]=[rows[j],rows[i]];
  return {...doc,features:rows};
}

/* Push and pull: a face of a box, cylinder or extrusion changes the size of its own step.
   Any other flat face gets a separate step, so that nothing is guessed. */
const AXES={x:["width",0],y:["depth",1],z:["height",2]};
export function pushPull(doc,face,distance){
  const cut=face.name.indexOf("/"),id=face.name.slice(0,cut),role=face.name.slice(cut+1),f=doc.features.find(q=>q.id===id);
  const at=f?doc.features.indexOf(f):-1,moved=at>=0&&doc.features.slice(at+1).some(q=>["translate","rotate","mirror","pattern"].includes(q.op)&&!q.suppressed);
  const changed=doc.features.some(q=>q.op==="push_pull"&&q.face===face.name);
  const s=f?.shape;
  if(s&&!s.plane&&!moved&&!changed&&face.pieces===1){
    const m=/^([xyz])([+-])$/.exec(role);
    if(m&&(s.type==="box"||(m[1]==="z"&&["cylinder","tube","extrude"].includes(s.type)))){
      const [size,axis]=AXES[m[1]];
      if(typeof s[size]==="number"&&(s.at||[0,0,0]).every(v=>typeof v==="number")){
        const move=distance*Math.sign(face.plane.normal[axis]),next=round(m[2]==="+"?s[size]+move:s[size]-move);
        if(next<=0)return {error:"The face cannot move that far"};
        const values={[size]:next};
        if(m[2]==="-"){const p=[...(s.at||[0,0,0])];p[axis]=round(p[axis]+move);values.at=p}
        return {doc:setShape(doc,id,values),kind:"size",id};
      }
    }
  }
  const step=freshId(doc.features,"Move");
  return {doc:addFeature(doc,{id:step,op:"push_pull",face:face.name,distance:round(distance)}),kind:"step",id:step};
}
/** Radius change of a round face that belongs to a cylinder or to a circle of a profile. */
export function changeRadius(doc,face,radius){
  const cut=face.name.indexOf("/"),id=face.name.slice(0,cut),f=doc.features.find(q=>q.id===id),s=f?.shape;
  if(!s||!(radius>0))return null;
  if(s.type==="cylinder"&&typeof s.radius==="number")return setShape(doc,id,{radius:round(radius)});
  if(s.type==="profile"){
    const hit=s.loops.map((l,i)=>[l,i]).filter(([l])=>typeof l.radius==="number"&&Math.abs(l.radius-face.radius)<1e-3);
    if(hit.length===1)return setShape(doc,id,{loops:s.loops.map((l,i)=>i===hit[0][1]?{...l,radius:round(radius)}:l)});
  }
  return null;
}

/* Vectors and sketch planes */
export const add=(a,b,k=1)=>a.map((v,i)=>v+b[i]*k);
export const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
export const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
export const norm=a=>Math.hypot(...a);
export const toPlane=(plane,p)=>{const d=add(p,plane.origin,-1);return [dot(d,plane.x),dot(d,cross(plane.normal,plane.x))]};
export const fromPlane=(plane,[u,v],h=0)=>add(add(add(plane.origin,plane.x,u),cross(plane.normal,plane.x),v),plane.normal,h);
export const WORLD={XY:{origin:[0,0,0],normal:[0,0,1],x:[1,0,0]},XZ:{origin:[0,0,0],normal:[0,-1,0],x:[1,0,0]},YZ:{origin:[0,0,0],normal:[1,0,0],x:[0,1,0]}};

/* Sketch loops */
export const rectangle=(a,b)=>({points:[[Math.min(a[0],b[0]),Math.min(a[1],b[1])],[Math.max(a[0],b[0]),Math.min(a[1],b[1])],[Math.max(a[0],b[0]),Math.max(a[1],b[1])],[Math.min(a[0],b[0]),Math.max(a[1],b[1])]].map(p=>p.map(v=>round(v)))});
export function asRectangle(loop){
  const p=loop.points;
  if(!p||p.length!==4)return null;
  const xs=[...new Set(p.map(q=>q[0]))].sort((a,b)=>a-b),ys=[...new Set(p.map(q=>q[1]))].sort((a,b)=>a-b);
  return xs.length===2&&ys.length===2&&p.every((q,i)=>(q[0]===p[(i+1)%4][0])!==(q[1]===p[(i+1)%4][1]))?{x:xs[0],y:ys[0],w:round(xs[1]-xs[0]),h:round(ys[1]-ys[0])}:null;
}
export const loopPoints=(loop,n=64)=>loop.points||Array.from({length:n},(_,k)=>[loop.center[0]+loop.radius*Math.cos(2*Math.PI*k/n),loop.center[1]+loop.radius*Math.sin(2*Math.PI*k/n)]);
export const loopArea=loop=>{const p=loopPoints(loop);return Math.abs(p.reduce((s,a,i)=>{const b=p[(i+1)%p.length];return s+a[0]*b[1]-b[0]*a[1]},0)/2)};
export const shiftLoop=(l,[u,v])=>l.points?{points:l.points.map(p=>[round(p[0]+u),round(p[1]+v)])}:{...l,center:[round(l.center[0]+u),round(l.center[1]+v)]};
/** Nearest useful point: a given corner or centre first, then the grid. */
export function snap(p,targets,step,reach){
  let best=null,d=reach;
  for(const t of targets){const q=Math.hypot(t[0]-p[0],t[1]-p[1]);if(q<d){d=q;best=t}}
  if(best)return {at:[...best],on:"point"};
  return {at:step>0?p.map(v=>round(Math.round(v/step)*step)):p.map(v=>round(v)),on:step>0?"grid":"free"};
}
/** A step of 1, 2 or 5 times a power of ten that suits the size on screen. */
export function niceStep(size){const p=10**Math.floor(Math.log10(size)),f=size/p;return p*(f<1.5?1:f<3.5?2:f<7.5?5:10)}

/* Distances between two picked items */
export function measure(a,b){
  if(!b)return null;
  const flat=q=>q.kind==="face"&&q.item.type==="PLANE",round_=q=>q.kind==="face"&&q.item.type==="CYLINDER";
  if(flat(a)&&flat(b)){
    const n=a.item.plane.normal,m=b.item.plane.normal,c=Math.abs(dot(n,m));
    if(c>1-1e-9)return {what:"Distance between parallel faces",value:Math.abs(dot(add(b.item.plane.origin,a.item.plane.origin,-1),n)),unit:"mm",from:a.point,to:add(a.point,n,dot(add(b.item.plane.origin,a.point,-1),n))};
    return {what:"Angle between faces",value:Math.acos(Math.min(1,c))*180/Math.PI,unit:"°",from:a.point,to:b.point};
  }
  if(round_(a)&&round_(b)&&Math.abs(dot(a.item.axis,b.item.axis))>1-1e-9){
    const d=add(b.item.axis_at,a.item.axis_at,-1),along=dot(d,a.item.axis),off=add(d,a.item.axis,-along);
    return {what:"Distance between axes",value:norm(off),unit:"mm",from:a.item.axis_at,to:add(a.item.axis_at,off)};
  }
  return {what:"Distance between the picked points",value:norm(add(b.point,a.point,-1)),unit:"mm",from:a.point,to:b.point};
}
