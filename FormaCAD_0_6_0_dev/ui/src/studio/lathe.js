/* Turned material as two radii along the axis, and its picture. World x is the lathe axis z; the tool works above it. */
import {T,vec,COLORS} from "./stage.js";

const SEG=60;
/** Lowest and highest radius of a tool outline for each distance along the axis. Points are (z, radius). */
export function envelope(ring,step){
  const zs=ring.map(p=>p[0]),a=Math.min(...zs),b=Math.max(...zs),n=Math.max(2,Math.ceil((b-a)/step)+1),low=new Float64Array(n).fill(Infinity),high=new Float64Array(n).fill(-Infinity);
  for(let k=0;k<n;k++){
    const z=Math.min(a+k*step,b);
    ring.forEach((p,i)=>{const q=ring[(i+1)%ring.length],l=Math.min(p[0],q[0]),h=Math.max(p[0],q[0]);if(z<l-1e-9||z>h+1e-9)return;for(const r of h-l<1e-9?[p[1],q[1]]:[p[1]+(q[1]-p[1])*(z-p[0])/(q[0]-p[0])]){low[k]=Math.min(low[k],r);high[k]=Math.max(high[k],r)}});
  }
  return {from:a,step,low,high};
}
/** Points of a move from `a` in (radius, z). */
export function track(a,m){
  if(!m.arc)return [a,m.to];
  const c=m.arc.center,ang=p=>Math.atan2(p[0]-c[0],p[1]-c[1]);let t=ang(m.to)-ang(a);if(m.arc.clockwise&&t>0)t-=2*Math.PI;if(!m.arc.clockwise&&t<0)t+=2*Math.PI;
  const n=Math.max(2,Math.ceil(Math.abs(t)/.15)),r=Math.hypot(a[0]-c[0],a[1]-c[1]),s=ang(a);return Array.from({length:n+1},(_,k)=>k===0?a:k===n?m.to:[c[0]+r*Math.sin(s+t*k/n),c[1]+r*Math.cos(s+t*k/n)]);
}
export class LatheStock{
  constructor(job,cells=700){
    const b=job.blank;this.front=b.front_mm??1;this.back=job.chuck.z_mm-(b.clamped_mm??25);this.radius=b.diameter_mm/2;this.bore=(b.bore_mm||0)/2;
    this.n=cells;this.dz=(this.front-this.back)/cells;this.outer=new Float32Array(cells);this.inner=new Float32Array(cells);this.reset();
  }
  reset(){this.outer.fill(this.radius);this.inner.fill(this.bore)}
  /** Move a tool along a straight line. `inside` tools make the bore larger. */
  cut(a,b,env,inside){
    const {n,dz,back,outer,inner}=this,len=Math.hypot(b[0]-a[0],b[1]-a[1]),steps=Math.max(1,Math.ceil(len/dz*1.0));
    for(let s=0;s<=steps;s++){
      const r=a[0]+(b[0]-a[0])*s/steps,z=a[1]+(b[1]-a[1])*s/steps,first=Math.max(0,Math.ceil((z+env.from-back)/dz-.5)),last=Math.min(n-1,Math.floor((z+env.from+(env.low.length-1)*env.step-back)/dz-.5));
      for(let i=first;i<=last;i++){
        const k=Math.min(Math.round((back+(i+.5)*dz-z-env.from)/env.step),env.low.length-1);
        if(inside){const v=r+env.high[k];if(v>inner[i])inner[i]=Math.min(v,outer[i])}
        else{const v=Math.max(r+env.low[k],0);if(v<outer[i])outer[i]=Math.max(v,0)}
      }
    }
  }
  /** Thread flanks, drawn with the pitch. */
  thread(from,to,radius,pitch,inside){
    for(let i=0;i<this.n;i++){
      const z=this.back+(i+.5)*this.dz;if(z>from||z<to)continue;const q=((z-to)/pitch%1+1)%1,h=Math.abs(q-.5)*2*(pitch/2)*Math.sqrt(3);
      if(inside)this.inner[i]=Math.max(this.inner[i],radius-h);else this.outer[i]=Math.min(this.outer[i],radius+h);
    }
  }
}
/** Position at a time, with saved states so that a jump back is quick. */
export class LathePlayback{
  constructor(plan,job,stock){
    this.plan=plan;this.stock=stock;this.times=[0];for(const m of plan.moves)this.times.push(this.times[this.times.length-1]+m.seconds);this.length=this.times[this.times.length-1];
    this.kinds=Object.fromEntries(job.tools.map(t=>[t.id,t]));this.env=Object.fromEntries(Object.entries(plan.tool_shapes).map(([k,s])=>[k,envelope(s.cutting,stock.dz)]));
    this.done=0;this.saved=[{done:0}];this.every=Math.max(20,Math.ceil(plan.moves.length/24));
  }
  from(i){return i?this.plan.moves[i-1].to:this.plan.start}
  inside(id){const t=this.kinds[id];return t.kind==="boring"||t.kind==="drill"||!!t.inside}
  along(i,share){
    const p=track(this.from(i),this.plan.moves[i]);if(share>=1)return p;
    const d=[0];for(let k=1;k<p.length;k++)d.push(d[k-1]+Math.hypot(p[k][0]-p[k-1][0],p[k][1]-p[k-1][1]));const want=share*d[d.length-1],out=[p[0]];
    for(let k=1;k<p.length;k++){if(d[k]<want){out.push(p[k]);continue}const q=(want-d[k-1])/((d[k]-d[k-1])||1);out.push(p[k-1].map((v,j)=>v+(p[k][j]-v)*q));break}
    return out;
  }
  run(i,share){
    const m=this.plan.moves[i];if(m.kind==="rapid")return;const p=this.along(i,share),inside=this.inside(m.tool);
    if(m.kind==="thread"){this.stock.thread(p[0][1],p[p.length-1][1],p[0][0],m.feed,inside);return}
    for(let k=1;k<p.length;k++)this.stock.cut(p[k-1],p[k],this.env[m.tool],inside);
  }
  seek(t){
    const n=this.plan.moves.length;if(!n)return null;let a=0,b=n;if(t>=this.length)a=n-1;else while(b-a>1){const m=(a+b)>>1;if(this.times[m]<=t)a=m;else b=m}
    const d=this.times[a+1]-this.times[a],share=t>=this.length?1:d>0?(t-this.times[a])/d:1;
    if(a<this.done){const s=[...this.saved].reverse().find(q=>q.done<=a);if(s.outer){this.stock.outer.set(s.outer);this.stock.inner.set(s.inner)}else this.stock.reset();this.done=s.done}
    while(this.done<a){this.run(this.done,1);this.done++;if(this.done%this.every===0&&this.saved[this.saved.length-1].done<this.done)this.saved.push({done:this.done,outer:this.stock.outer.slice(),inner:this.stock.inner.slice()})}
    this.run(a,share);const p=this.along(a,share);return {index:a,at:p[p.length-1]};
  }
}
/** Turned body. `open` leaves a quarter out, so that the bore and the section can be seen. */
export class LatheView{
  constructor(stock,open=true){
    this.stock=stock;this.open=open;const {n}=stock,rows=2*n,arc=open?1.5*Math.PI:2*Math.PI,first=open?Math.PI/2:0,w=SEG+1;
    this.sin=[];this.cos=[];for(let s=0;s<w;s++){const a=first+arc*s/SEG;this.sin.push(Math.sin(a));this.cos.push(Math.cos(a))}
    const count=rows*w,index=[];this.count=count;this.at=new Float32Array((2*count+(open?2:0)*n*4)*3);
    for(const [base,flip] of [[0,false],[count,true]])for(let i=0;i<rows-1;i++)for(let s=0;s<SEG;s++){const k=base+i*w+s;flip?index.push(k,k+w,k+1,k+1,k+w,k+w+1):index.push(k,k+1,k+w,k+1,k+w+1,k+w)}
    // both ends
    for(let s=0;s<SEG;s++){index.push(s,count+s,s+1,s+1,count+s,count+s+1);const e=(rows-1)*w;index.push(e+s,e+s+1,count+e+s,e+s+1,count+e+s+1,count+e+s)}
    this.flat=2*count;const faces=[];if(open)for(let i=0;i<2*n;i++){const k=this.flat+i*4;faces.push(k,k+1,k+2,k,k+2,k+3)}
    const g=new T.BufferGeometry(),p=new T.BufferAttribute(this.at,3).setUsage(T.DynamicDrawUsage);g.setAttribute("position",p);g.setIndex([...index,...faces]);g.addGroup(0,index.length,0);g.addGroup(index.length,faces.length,1);
    this.mesh=new T.Mesh(g,[new T.MeshStandardMaterial({color:0xc4ccd4,metalness:.35,roughness:.45,flatShading:true,side:T.DoubleSide}),new T.MeshBasicMaterial({color:COLORS.stock,side:T.DoubleSide})]);this.mesh.frustumCulled=false;this.update();
  }
  update(){
    const {n,back,dz,outer,inner}=this.stock,w=SEG+1,{at,sin,cos,count}=this;
    for(let i=0;i<n;i++)for(let e=0;e<2;e++){
      const x=back+(i+e)*dz,row=2*i+e;
      for(const [base,r] of [[0,outer[i]],[count,Math.min(inner[i],outer[i])]])for(let s=0;s<w;s++){const k=(base+row*w+s)*3;at[k]=x;at[k+1]=-r*sin[s];at[k+2]=r*cos[s]}
    }
    if(this.open)for(let i=0;i<n;i++){
      const a=Math.min(inner[i],outer[i]),b=outer[i],x0=back+i*dz,x1=x0+dz;
      [[x0,0,a],[x1,0,a],[x1,0,b],[x0,0,b]].forEach((v,j)=>at.set(v,(this.flat+i*4+j)*3));[[x0,-a,0],[x1,-a,0],[x1,-b,0],[x0,-b,0]].forEach((v,j)=>at.set(v,(this.flat+(n+i)*4+j)*3));
    }
    this.mesh.geometry.attributes.position.needsUpdate=true;
  }
}
const slab=(ring,thick,material)=>{const s=new T.Shape(ring.map(p=>new T.Vector2(p[0],p[1]))),g=new T.ExtrudeGeometry(s,{depth:thick,bevelEnabled:false});g.translate(0,0,-thick/2);g.rotateX(Math.PI/2);return new T.Mesh(g,material)};
/** Insert and holder; the programmed point is at the origin. */
export function latheTool(shape,row){
  const g=new T.Group(),gold=new T.MeshStandardMaterial({color:0xe0b64a,metalness:.6,roughness:.35}),dark=new T.MeshStandardMaterial({color:0x4b5866,metalness:.4,roughness:.5});
  if(row.kind==="drill"){
    const r=row.diameter_mm/2,tip=r/Math.tan((row.tip_angle_deg||140)*Math.PI/360),f=row.flute_mm,part=(r1,r2,a,b,m)=>{const c=new T.Mesh(new T.CylinderGeometry(r2,r1,b-a,30),m);c.rotation.z=-Math.PI/2;c.position.x=(a+b)/2;g.add(c)};
    part(.001,r,0,tip,gold);part(r,r,tip,f,gold);part(r+8,r+8,f,f+50,dark);return g;
  }
  g.add(slab(shape.cutting,row.kind==="grooving"?3:4,gold));
  if(row.kind==="boring"){const d=row.bar_diameter_mm,reach=row.reach_mm,bar=new T.Mesh(new T.CylinderGeometry(d/2*.96,d/2*.96,reach-1.5,30),dark);bar.rotation.z=Math.PI/2;bar.position.set((reach+1.5)/2,0,-.4-d/2);g.add(bar);const block=new T.Mesh(new T.BoxGeometry(50,40,d+30),dark);block.position.set(reach+25,0,-d/2);g.add(block)}
  else for(const ring of shape.holder)g.add(slab(ring,row.kind==="grooving"?14:18,dark));
  return g;
}
/** Chuck body and three jaws. */
export function chuckBody(job){
  const g=new T.Group(),{z_mm:z,radius_mm:R,jaw_mm:J}=job.chuck,r=job.blank.diameter_mm/2,steel=new T.MeshStandardMaterial({color:0x7d8894,metalness:.5,roughness:.45}),jaw=new T.MeshStandardMaterial({color:0x5c6873,metalness:.45,roughness:.5});
  const body=new T.Mesh(new T.CylinderGeometry(R,R,45,64),steel);body.rotation.z=Math.PI/2;body.position.x=z-J-22.5;g.add(body);const back=new T.Mesh(new T.CylinderGeometry(R*.7,R*.7,40,48),steel);back.rotation.z=Math.PI/2;back.position.x=z-J-65;g.add(back);
  // the jaws stand clear of the open quarter in the picture
  for(const a of [Math.PI,Math.PI*1.62,Math.PI*.42].map(q=>q+.12)){const h=Math.max(R*.86-r,4),b=new T.Mesh(new T.BoxGeometry(J,Math.max(R*.28,8),h),jaw),m=(r+R*.86)/2;b.position.set(z-J/2,-m*Math.sin(a),m*Math.cos(a));b.rotation.x=a;g.add(b)}
  return g;
}
/** Paths in the plane of the tool. */
export function lathePaths(plan,active,bad){
  const at=[],color=[],c={rapid:new T.Color(COLORS.rapid),cut:new T.Color(COLORS.feed),thread:new T.Color(COLORS.plunge),bad:new T.Color(COLORS.bad),dim:new T.Color(0x9fb2c4)};let p=plan.start;
  plan.moves.forEach((m,i)=>{const q=bad.has(i)?c.bad:active!==null&&active!==m.operation?c.dim:c[m.kind],t=track(p,m);for(let k=1;k<t.length;k++){at.push(t[k-1][1],-.02,t[k-1][0],t[k][1],-.02,t[k][0]);color.push(q.r,q.g,q.b,q.r,q.g,q.b)}p=m.to});
  const g=new T.BufferGeometry();g.setAttribute("position",new T.Float32BufferAttribute(at,3));g.setAttribute("color",new T.Float32BufferAttribute(color,3));const l=new T.LineSegments(g,new T.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.95,depthTest:false}));l.renderOrder=4;l.frustumCulled=false;return l;
}
export {vec};
