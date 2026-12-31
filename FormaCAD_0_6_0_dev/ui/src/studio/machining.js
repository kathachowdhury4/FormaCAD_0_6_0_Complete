/* Objects of the machining view: stock surface, tool paths, cutter and clamps. */
import {T,vec,COLORS} from "./stage.js";
import {tipOf} from "./stock.js";

const SCALE=[[0xb3261e,-1],[0xe8a29b,-.12],[0xc9a86a,-.1],[0xc9a86a,.1],[0x9cc7e8,.3],[0x1f5f9e,1]].map(([c,v])=>[new T.Color(c),v]);
export function deviationColor(d,limit){
  const v=Math.max(-1,Math.min(1,d/limit));
  for(let i=1;i<SCALE.length;i++)if(v<=SCALE[i][1]){const [a,x]=SCALE[i-1],[b,y]=SCALE[i];return a.clone().lerp(b,(v-x)/(y-x))}
  return SCALE[SCALE.length-1][0];
}
/** Height map as a surface with side walls. Cells cut through to the bottom are left open. */
export class StockView{
  constructor(stock,clip){
    this.stock=stock;const {nx,ny,lo,hi,dx,dy}=stock,n=nx*ny,rim=2*(nx+ny);
    this.at=new Float32Array((n+rim*2)*3);this.color=new Float32Array((n+rim*2)*3);const index=[];
    for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){const k=i*ny+j;this.at[k*3]=i===0?lo[0]:i===nx-1?hi[0]:lo[0]+(i+.5)*dx;this.at[k*3+1]=j===0?lo[1]:j===ny-1?hi[1]:lo[1]+(j+.5)*dy}
    for(let i=0;i<nx-1;i++)for(let j=0;j<ny-1;j++){const k=i*ny+j;index.push(k,k+ny,k+1,k+1,k+ny,k+ny+1)}
    this.rim=[];for(let i=0;i<nx;i++)this.rim.push(i*ny);for(let j=0;j<ny;j++)this.rim.push((nx-1)*ny+j);for(let i=nx-1;i>=0;i--)this.rim.push(i*ny+ny-1);for(let j=ny-1;j>=0;j--)this.rim.push(j);
    this.rim.forEach((k,q)=>{const a=n+q*2,b=n+((q+1)%rim)*2;index.push(a,a+1,b,b,a+1,b+1)});
    const g=new T.BufferGeometry();g.setAttribute("position",new T.BufferAttribute(this.at,3).setUsage(T.DynamicDrawUsage));g.setAttribute("color",new T.BufferAttribute(this.color,3).setUsage(T.DynamicDrawUsage));g.setIndex(index);
    const bottom=new T.Plane(new T.Vector3(0,0,1),-(lo[2]+Math.max(1e-4,(hi[2]-lo[2])*1e-4)));
    this.mesh=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,flatShading:true,side:T.DoubleSide,roughness:.7,metalness:.1,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-2,clippingPlanes:[bottom,clip]}));this.mesh.frustumCulled=false;
    if(stock.low){
      // the lower side that an earlier setup has made
      const u=new T.BufferGeometry(),p=this.at.slice(0,n*3);for(let k=0;k<n;k++)p[k*3+2]=stock.low[k];u.setAttribute("position",new T.BufferAttribute(p,3));this.lowIndex=index.slice(0,(nx-1)*(ny-1)*6);u.setIndex(this.lowIndex.filter((_,q)=>{const t=Math.floor(q/3)*3;return [0,1,2].every(e=>stock.z[this.lowIndex[t+e]]>stock.low[this.lowIndex[t+e]]+1e-6)}));u.computeVertexNormals();
      const under=new T.Mesh(u,new T.MeshStandardMaterial({color:COLORS.stock,flatShading:true,side:T.DoubleSide,roughness:.7,metalness:.1,clippingPlanes:[bottom,clip]}));under.frustumCulled=false;this.mesh.add(under);this.under=u;
    }
    this.update();
  }
  /** See-through before the first cut, so that the part can be seen and clicked. */
  glass(on){for(const m of [this.mesh.material,...this.mesh.children.map(c=>c.material)]){if(m.transparent===on)continue;m.transparent=on;m.opacity=on?.28:1;m.depthWrite=!on;m.needsUpdate=true}}
  /** Copy the heights to the picture. With part heights the colour shows what is left (blue) or cut too deep (red).
      At a steep wall a cell may lie on either side, so the heights of its neighbours count as exact too. */
  update(part=null,limit=1){
    const {z,low,nx,ny,lo}=this.stock,n=nx*ny,base=new T.Color(COLORS.stock),side=this.under?.attributes.position;
    for(let k=0;k<n;k++){
      const gone=low&&z[k]<=low[k]+1e-5;this.at[k*3+2]=gone?lo[2]:z[k];if(side)side.array[k*3+2]=gone?lo[2]:low[k];const c=part?deviationColor(z[k]>part.high[k]?z[k]-part.high[k]:z[k]<part.low[k]?z[k]-part.low[k]:0,limit):base;this.color[k*3]=c.r;this.color[k*3+1]=c.g;this.color[k*3+2]=c.b}
    this.rim.forEach((k,q)=>{const a=(n+q*2)*3;for(const [o,h] of [[0,z[k]],[3,this.stock.low?Math.min(this.stock.low[k],z[k]):lo[2]]]){this.at[a+o]=this.at[k*3];this.at[a+o+1]=this.at[k*3+1];this.at[a+o+2]=h;this.color.set(this.color.subarray(k*3,k*3+3),a+o)}});
    if(side)side.needsUpdate=true;
    this.mesh.geometry.attributes.position.needsUpdate=true;this.mesh.geometry.attributes.color.needsUpdate=true;
  }
}
/** Part heights of the service sampled on the grid of the picture. */
export function sampleHeights(result,stock){
  const raw=atob(result.part_height),b=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)b[i]=raw.charCodeAt(i);
  const h=new Float32Array(b.buffer),[gx,gy]=result.grid,out=new Float32Array(stock.nx*stock.ny);
  for(let i=0;i<stock.nx;i++)for(let j=0;j<stock.ny;j++){const a=Math.min(gx-1,Math.floor((i+.5)*stock.dx/result.cell_mm)),c=Math.min(gy-1,Math.floor((j+.5)*stock.dy/result.cell_mm));out[i*stock.ny+j]=h[a*gy+c]}
  const {nx,ny}=stock,low=out.slice(),high=out.slice();
  for(let i=0;i<nx;i++)for(let j=0;j<ny;j++)for(let a=Math.max(i-1,0);a<=Math.min(i+1,nx-1);a++)for(let c=Math.max(j-1,0);c<=Math.min(j+1,ny-1);c++){const k=i*ny+j,v=out[a*ny+c];if(v<low[k])low[k]=v;if(v>high[k])high[k]=v}
  // the border of the picture lies on the edge of the stock, half a cell outside the last centre
  for(let i=0;i<nx;i++)for(const j of [0,ny-1])low[i*ny+j]=stock.lo[2];for(let j=0;j<ny;j++)for(const i of [0,nx-1])low[i*ny+j]=stock.lo[2];
  return {low,high};
}
/** All moves as coloured lines. `visible` tells which operations are shown. */
export function pathLines(plan,visible,active,bad){
  const at=[],color=[],c={rapid:new T.Color(COLORS.rapid),plunge:new T.Color(COLORS.plunge),feed:new T.Color(COLORS.feed),bad:new T.Color(COLORS.bad),dim:new T.Color(0x9fb2c4)};let p=plan.start;
  plan.moves.forEach((m,i)=>{
    if(visible(m.operation)){
      const down=Math.hypot(m.end[0]-p[0],m.end[1]-p[1])<1e-6;let q=bad.has(i)?c.bad:m.kind==="rapid"?c.rapid:down?c.plunge:c.feed;
      if(active!==null&&active!==m.operation&&!bad.has(i))q=c.dim;
      at.push(...p,...m.end);color.push(q.r,q.g,q.b,q.r,q.g,q.b);
    }
    p=m.end;
  });
  const g=new T.BufferGeometry();g.setAttribute("position",new T.Float32BufferAttribute(at,3));g.setAttribute("color",new T.Float32BufferAttribute(color,3));
  const l=new T.LineSegments(g,new T.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.9}));l.frustumCulled=false;return l;
}
/** Cutter, shank and holder; the tip is at the origin and the axis is z. */
export function toolBody(t){
  const g=new T.Group(),steel=new T.MeshStandardMaterial({color:0xdfe5ea,metalness:.7,roughness:.3}),gold=new T.MeshStandardMaterial({color:0xe0b64a,metalness:.6,roughness:.35}),dark=new T.MeshStandardMaterial({color:0x4b5866,metalness:.4,roughness:.5});
  const r=t.diameter_mm/2,flute=Math.min(t.flute_mm??t.length_mm,t.length_mm),tube=(r1,r2,z0,z1,m)=>{if(z1-z0<1e-6)return;const o=new T.Mesh(new T.CylinderGeometry(r2,r1,z1-z0,36),m);o.rotation.x=Math.PI/2;o.position.z=(z0+z1)/2;g.add(o)};
  if(t.kind==="ball_end"){const s=new T.Mesh(new T.SphereGeometry(r,30,16),gold);s.position.z=r;g.add(s);tube(r,r,r,Math.max(flute,r),gold)}
  else if(tipOf(t)){const q=tipOf(t),p=Math.min((r-q.radius)*q.rise,flute);tube(Math.max(q.radius,.001),r,0,p,gold);tube(r,r,p,flute,gold)}
  else if(t.kind==="tap"){tube(r*.8,r,0,Math.min(r,flute*.4),steel);for(let z=Math.min(r,flute*.4);z<flute-1e-6;z+=Math.max(flute/14,.4))tube(r*.86,r,z,Math.min(z+Math.max(flute/14,.4),flute),gold)}
  else if(t.kind==="drill"){const p=Math.min(r*.6,flute*.4);tube(.001,r,0,p,gold);tube(r,r,p,flute,gold)}
  else tube(r,r,0,flute,gold);
  tube(r*.98,r*.98,flute,t.length_mm,steel);const h=t.holder_radius_mm??r*1.5,H=t.holder_length_mm??40;tube(h*.82,h,t.length_mm,t.length_mm+H*.35,dark);tube(h,h,t.length_mm+H*.35,t.length_mm+H,dark);return g;
}
/** Solid of the service as a mesh, for example the material that stays. */
export function solidMesh(data,material){const g=new T.BufferGeometry();g.setAttribute("position",new T.BufferAttribute(data.points,3));g.setIndex(new T.BufferAttribute(data.index,1));const flat=g.toNonIndexed();flat.computeVertexNormals();g.dispose();const m=new T.Mesh(flat,material);m.frustumCulled=false;return m}
export function placeTool(body,at,axis){body.position.set(...at);body.quaternion.setFromUnitVectors(new T.Vector3(0,0,1),vec(axis).normalize())}
