/* Material removal on a height map, the same rule as the check of the service. */
export class Stock{
  /** `start` is the material that an earlier setup has left: {grid,top,bottom}. */
  constructor(lo,hi,cells=90000,start=null){
    this.lo=lo;this.hi=hi;this.start=start;
    const w=hi[0]-lo[0],d=hi[1]-lo[1];
    this.cell=Math.max(Math.sqrt(w*d/cells),Math.max(w,d)/420);
    this.nx=Math.max(2,Math.ceil(w/this.cell-1e-9));this.ny=Math.max(2,Math.ceil(d/this.cell-1e-9));
    if(start)[this.nx,this.ny]=start.grid;
    this.dx=w/this.nx;this.dy=d/this.ny;this.low=start?.bottom||null;
    this.z=new Float32Array(this.nx*this.ny);this.reset();
  }
  reset(){if(this.start)this.z.set(this.start.top);else this.z.fill(this.hi[2])}
  /** Cut one straight move from a to b. `tip` is {radius,rise} of a pointed tool. Returns the removed volume. */
  cut(a,b,radius,ball=false,tip=null){
    const {lo,nx,ny,dx,dy,z}=this,r2=radius*radius;
    if(Math.min(a[2],b[2])>=this.hi[2])return 0;
    const i0=Math.max(0,Math.floor((Math.min(a[0],b[0])-radius-lo[0])/dx)),i1=Math.min(nx-1,Math.ceil((Math.max(a[0],b[0])+radius-lo[0])/dx));
    const j0=Math.max(0,Math.floor((Math.min(a[1],b[1])-radius-lo[1])/dy)),j1=Math.min(ny-1,Math.ceil((Math.max(a[1],b[1])+radius-lo[1])/dy));
    const sx=b[0]-a[0],sy=b[1]-a[1],L=Math.hypot(sx,sy),slope=L>1e-9?(b[2]-a[2])/L:0,low=Math.min(a[2],b[2]),lean=slope/Math.sqrt(1+slope*slope);
    let gone=0;
    for(let i=i0;i<=i1;i++){
      const px=lo[0]+(i+.5)*dx-a[0];
      for(let j=j0;j<=j1;j++){
        const py=lo[1]+(j+.5)*dy-a[1];let h;
        if(L<1e-9){const g=px*px+py*py;if(g>r2)continue;h=low+(ball?radius-Math.sqrt(r2-g):0)}
        else{
          const s=(px*sx+py*sy)/L,q=(px*sy-py*sx)/L,side=q*q;
          if(side>r2)continue;
          const half=Math.sqrt(r2-side);
          if(s+half<0||s-half>L)continue;
          const first=Math.min(Math.max(s-half,0),L),last=Math.min(Math.max(s+half,0),L);
          if(ball){const t=Math.min(Math.max(s-half*lean,first),last);h=a[2]+slope*t+radius-Math.sqrt(Math.max(r2-side-(s-t)*(s-t),0))}
          else h=a[2]+slope*(slope>0?first:last);
        }
        if(tip){const s=L<1e-9?0:Math.min(Math.max((px*sx+py*sy)/(L*L),0),1),gap=Math.hypot(px-s*sx,py-s*sy);h=(L<1e-9?low:a[2]+s*(b[2]-a[2]))+Math.max(gap-tip.radius,0)*tip.rise}
        const k=i*ny+j;
        if(h<z[k]){gone+=z[k]-h;z[k]=h}
      }
    }
    return gone*dx*dy;
  }
}
/** Tilted ball tool: the ball and the shank above it, as spheres along the axis. The area above them is taken away. */
export function cutTilted(stock,a,b,u,v,radius){
  const {lo,hi,nx,ny,dx,dy,z}=stock,r2=radius*radius,len=Math.hypot(b[0]-a[0],b[1]-a[1],b[2]-a[2]),steps=Math.max(1,Math.ceil(len/Math.max(stock.cell,radius/6)));
  for(let s=0;s<=steps;s++){
    const k=s/steps,w=u.map((q,i)=>q+(v[i]-q)*k),n=Math.hypot(...w)||1,d=w.map(q=>q/n),tip=a.map((q,i)=>q+(b[i]-q)*k);
    for(let h=radius;h<400;h+=radius*.4){
      const c=tip.map((q,i)=>q+d[i]*h);if(c[2]-radius>=hi[2])break;
      const i0=Math.max(0,Math.floor((c[0]-radius-lo[0])/dx)),i1=Math.min(nx-1,Math.ceil((c[0]+radius-lo[0])/dx)),j0=Math.max(0,Math.floor((c[1]-radius-lo[1])/dy)),j1=Math.min(ny-1,Math.ceil((c[1]+radius-lo[1])/dy));
      for(let i=i0;i<=i1;i++){const px=lo[0]+(i+.5)*dx-c[0];for(let j=j0;j<=j1;j++){const py=lo[1]+(j+.5)*dy-c[1],g=px*px+py*py;if(g>r2)continue;const q=c[2]-Math.sqrt(r2-g),m=i*ny+j;if(q<z[m])z[m]=q}}
      if(d[2]>.9999)break;
    }
  }
}
/** Pointed end of a drill or a chamfer mill; null for a flat tool. */
export function tipOf(t){const a=t.tip_angle_deg??(t.kind==="chamfer_mill"?90:180);return a>=180?null:{radius:(t.tip_diameter_mm||0)/2,rise:1/Math.tan(a*Math.PI/360)}}
/** End time of each move in seconds, with the start at zero. */
export function timeline(start,moves){
  const t=new Float64Array(moves.length+1);let p=start;
  moves.forEach((m,i)=>{t[i+1]=t[i]+60*Math.hypot(m.end[0]-p[0],m.end[1]-p[1],m.end[2]-p[2])/m.feed;p=m.end});
  return t;
}
/** Move that runs at a time, and the share of it that is done. */
export function moveAt(times,t){
  let a=0,b=times.length-1;
  if(t>=times[b])return {index:Math.max(b-1,0),share:1};
  while(b-a>1){const m=(a+b)>>1;if(times[m]<=t)a=m;else b=m}
  const d=times[a+1]-times[a];
  return {index:a,share:d>0?(t-times[a])/d:1};
}
/** Playback with saved states, so that a jump back does not start from zero each time. */
export class Playback{
  /** `times` are the end times of the moves on a machine; without them the plain feed counts. */
  constructor(plan,tools,stock,times=null){
    this.plan=plan;this.tools=tools;this.stock=stock;this.times=times?Float64Array.from([0,...times]):timeline(plan.start,plan.moves);this.length=this.times[this.times.length-1]||0;
    this.done=0;this.saved=[{done:0,z:null}];this.every=Math.max(200,Math.ceil(plan.moves.length/24));
  }
  from(i){return i?this.plan.moves[i-1].end:this.plan.start}
  point({index,share}){const a=this.from(index),b=this.plan.moves[index]?.end||a;return a.map((v,k)=>v+(b[k]-v)*share)}
  axis({index,share}){
    const b=this.plan.moves[index]?.axis||[0,0,1],a=index&&this.plan.moves[index-1].axis||b,v=a.map((q,k)=>q+(b[k]-q)*share),n=Math.hypot(...v)||1;
    return v.map(q=>q/n);
  }
  /** Bring the material to the state at time t. */
  seek(t){
    const at=moveAt(this.times,t),{plan,stock}=this;
    if(!plan.moves.length)return at;
    if(at.index<this.done){
      const s=[...this.saved].reverse().find(q=>q.done<=at.index);
      if(s.z)stock.z.set(s.z);else stock.reset();
      this.done=s.done;
    }
    const one=(i,share)=>{
      const m=plan.moves[i],tool=this.tools[m.tool];
      if(m.kind!=="cut"||!tool||tool.kind==="tap")return;
      const a=this.from(i),b=share<1?a.map((v,k)=>v+(m.end[k]-v)*share):m.end;
      if(m.axis){const u=i&&plan.moves[i-1].axis||m.axis,v=share<1?u.map((q,k)=>q+(m.axis[k]-q)*share):m.axis;cutTilted(stock,a,b,u,v,tool.diameter_mm/2);return}
      stock.cut(a,b,tool.diameter_mm/2,tool.kind==="ball_end",tipOf(tool));
    };
    while(this.done<at.index){
      one(this.done,1);this.done++;
      if(this.done%this.every===0&&this.saved[this.saved.length-1].done<this.done)this.saved.push({done:this.done,z:stock.z.slice()});
    }
    one(at.index,at.share);
    return at;
  }
}
