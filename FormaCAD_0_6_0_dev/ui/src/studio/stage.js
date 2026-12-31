/* 3D stage of both products: drawing, camera, picking and drag arrows. It knows nothing about features or programs. */
import * as T from "three";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {LineSegments2} from "three/examples/jsm/lines/LineSegments2.js";
import {LineSegmentsGeometry} from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import {LineMaterial} from "three/examples/jsm/lines/LineMaterial.js";
import {niceStep} from "./model.js";

export const COLORS={part:0xb9c4cf,edge:0x22303c,hover:0x6fb1e8,select:0xf08a24,add:0x2f9e6e,cut:0xd1495b,stock:0xc9a86a,clamp:0x6b7a89,rapid:0xe0a100,plunge:0x8a4fd0,feed:0x1769c2,bad:0xd1242f};
export const bytes=text=>{const s=atob(text),b=new Uint8Array(s.length);for(let i=0;i<s.length;i++)b[i]=s.charCodeAt(i);return b.buffer};
const vec=a=>new T.Vector3(a[0],a[1],a[2]);
export const VIEWS={iso:[1,-1.25,.95],top:[0,0,1],bottom:[0,0,-1],front:[0,-1,0],back:[0,1,0],right:[1,0,0],left:[-1,0,0]};

export class Stage{
  constructor(host,on={}){
    this.host=host;this.on=on;this.scene=new T.Scene();
    this.renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true,stencil:false});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,2));this.renderer.localClippingEnabled=true;
    this.canvas=this.renderer.domElement;this.canvas.tabIndex=0;this.canvas.setAttribute("aria-label","3D model view");host.prepend(this.canvas);
    this.labels=document.createElement("div");this.labels.className="stage-labels";host.append(this.labels);
    this.eye=new T.PerspectiveCamera(32,1,.1,1e5);this.flat=new T.OrthographicCamera(-1,1,1,-1,-1e5,1e5);
    for(const c of [this.eye,this.flat]){c.up.set(0,0,1);c.position.set(120,-150,115)}
    this.camera=this.eye;
    this.controls=new OrbitControls(this.camera,this.canvas);Object.assign(this.controls,{enableDamping:false,zoomToCursor:true,rotateSpeed:.9,zoomSpeed:1.1});
    this.controls.mouseButtons={LEFT:T.MOUSE.ROTATE,MIDDLE:T.MOUSE.PAN,RIGHT:T.MOUSE.PAN};this.controls.addEventListener("change",()=>this.draw());
    this.scene.add(new T.HemisphereLight(0xffffff,0x8d99a6,1.7));this.sun=new T.DirectionalLight(0xffffff,1.9);this.scene.add(this.sun,this.sun.target);
    this.root=new T.Group();this.marks=new T.Group();this.ghost=new T.Group();this.arrows=new T.Group();this.extra=new T.Group();this.floor=new T.Group();
    this.scene.add(this.floor,this.root,this.extra,this.ghost,this.marks,this.arrows);
    this.bounds=new T.Box3(vec([-30,-30,0]),vec([30,30,30]));this.model=null;this.mode="shaded";this.section=null;this.notes=[];this.handles=[];this.lineMaterials=new Set();
    this.cut=new T.Plane(new T.Vector3(-1,0,0),1e9);this.ray=new T.Raycaster();this.showGrid=true;
    this.size=new ResizeObserver(()=>this.resize());this.size.observe(host);this.listen();this.resize();this.fit("iso",false);
  }
  dispose(){this.size.disconnect();cancelAnimationFrame(this.pending);this.stopTurn?.();for(const [t,f] of this.events)this.canvas.removeEventListener(t,f);this.controls.dispose();this.clear(this.scene);this.renderer.dispose();this.renderer.forceContextLoss?.();this.canvas.remove();this.labels.remove()}
  clear(group){for(const o of [...group.children]){this.clear(o);group.remove(o);o.geometry?.dispose();for(const m of [o.material].flat())if(m){this.lineMaterials.delete(m);m.dispose()}}}

  /* drawing on demand: nothing runs while nothing changes */
  draw(){if(!this.pending)this.pending=requestAnimationFrame(()=>{this.pending=0;this.paint()})}
  paint(){
    const d=this.camera.getWorldDirection(new T.Vector3());
    const side=new T.Vector3().crossVectors(d,this.camera.up).normalize();
    this.sun.position.copy(this.controls.target).addScaledVector(d,-100).addScaledVector(side,-45).addScaledVector(new T.Vector3().crossVectors(side,d),70);this.sun.target.position.copy(this.controls.target);
    if(this.camera===this.eye){const far=this.camera.position.distanceTo(this.controls.target)+this.radius()*6;this.eye.near=far/4000;this.eye.far=far*2;this.eye.updateProjectionMatrix()}
    this.scaleArrows();this.renderer.render(this.scene,this.camera);this.placeLabels();this.on.camera?.(this.camera);
  }
  resize(){
    const w=Math.max(this.host.clientWidth,50),h=Math.max(this.host.clientHeight,50);this.w=w;this.h=h;this.renderer.setSize(w,h,false);
    this.eye.aspect=w/h;this.eye.updateProjectionMatrix();const s=(this.flat.top-this.flat.bottom)/2;this.flat.left=-s*w/h;this.flat.right=s*w/h;this.flat.updateProjectionMatrix();
    for(const m of this.lineMaterials)m.resolution.set(w,h);this.draw();
  }
  radius(){return Math.max(this.bounds.getSize(new T.Vector3()).length()/2,1)}

  /* camera */
  /** Look at the whole model from a named side, a direction, or the present one. */
  fit(view=null,smooth=true,box=this.bounds){
    const dir=view?vec(Array.isArray(view)?view:VIEWS[view]).normalize():this.camera.position.clone().sub(this.controls.target).normalize();
    const up=Math.abs(dir.z)>.999?new T.Vector3(0,1,0):new T.Vector3(0,0,1),target=box.getCenter(new T.Vector3());
    const side=new T.Vector3().crossVectors(up,dir).normalize(),top=new T.Vector3().crossVectors(dir,side);let a=1e-3,b=1e-3,c=0;
    for(const x of [box.min.x,box.max.x])for(const y of [box.min.y,box.max.y])for(const z of [box.min.z,box.max.z]){const q=new T.Vector3(x,y,z).sub(target);a=Math.max(a,Math.abs(q.dot(side)));b=Math.max(b,Math.abs(q.dot(top)));c=Math.max(c,Math.abs(q.dot(dir)))}
    const half=Math.max(b,a*this.h/this.w)*1.16;this.goTo(target,dir,up,half,c,smooth);
  }
  goTo(target,dir,up,half,depth,smooth=true){
    this.stopTurn?.();
    const distance=half/Math.tan(this.eye.fov*Math.PI/360)+depth,from={p:this.camera.position.clone(),t:this.controls.target.clone(),h:(this.flat.top-this.flat.bottom)/2/this.flat.zoom};
    const lean=Math.abs(dir.z)>.999?new T.Vector3(0,-1e-4,0).applyAxisAngle(new T.Vector3(0,0,1),Math.atan2(up.x,up.y)*-1):new T.Vector3();
    const end=dir.clone().add(lean).normalize().multiplyScalar(distance).add(target);
    const set=k=>{
      const t=from.t.clone().lerp(target,k),a=from.p.clone().sub(from.t),b=end.clone().sub(target),r=a.length()+(b.length()-a.length())*k;
      const d=k>=1?b.normalize():a.normalize().lerp(b.normalize(),k).normalize();
      this.controls.target.copy(t);for(const c of [this.eye,this.flat]){c.up.set(0,0,1);c.position.copy(t).addScaledVector(d,r)}
      const h=from.h+(half-from.h)*k;Object.assign(this.flat,{top:h,bottom:-h,left:-h*this.w/this.h,right:h*this.w/this.h,zoom:1});this.flat.updateProjectionMatrix();
      this.controls.update();this.draw();
    };
    if(!smooth||matchMedia?.("(prefers-reduced-motion: reduce)").matches){set(1);return}
    const start=performance.now();let id=0;
    const step=now=>{const k=Math.min((now-start)/260,1);set(k*k*(3-2*k));if(k<1)id=requestAnimationFrame(step);else this.stopTurn=null};
    id=requestAnimationFrame(step);this.stopTurn=()=>{cancelAnimationFrame(id);this.stopTurn=null};
  }
  setProjection(parallel){
    const next=parallel?this.flat:this.eye;if(next===this.camera)return;
    const d=this.camera.position.clone().sub(this.controls.target),dir=d.clone().normalize();
    if(parallel){const h=d.length()*Math.tan(this.eye.fov*Math.PI/360);Object.assign(this.flat,{top:h,bottom:-h,left:-h*this.w/this.h,right:h*this.w/this.h,zoom:1});this.flat.updateProjectionMatrix();next.position.copy(this.camera.position)}
    else next.position.copy(this.controls.target).addScaledVector(dir,(this.flat.top-this.flat.bottom)/2/this.flat.zoom/Math.tan(this.eye.fov*Math.PI/360));
    this.camera=next;this.controls.object=next;this.controls.update();this.draw();
  }
  /** Millimetres that one screen pixel covers at a point. */
  pixel(at){
    if(this.camera===this.flat)return (this.flat.top-this.flat.bottom)/this.flat.zoom/this.h;
    return 2*Math.tan(this.eye.fov*Math.PI/360)*Math.max(at.clone().sub(this.camera.position).dot(this.camera.getWorldDirection(new T.Vector3())),1e-3)/this.h;
  }
  screen(p){const q=vec(p).project(this.camera);return [(q.x+1)/2*this.w,(1-q.y)/2*this.h,q.z]}

  /* model */
  lineMaterial(options){const m=new LineMaterial({resolution:new T.Vector2(this.w,this.h),clippingPlanes:[this.cut],...options});this.lineMaterials.add(m);return m}
  polylines(points,rows,options){
    const at=[];for(const r of rows)for(let i=r.first;i<r.first+r.count-1;i++)for(let k=0;k<6;k++)at.push(points[i*3+k]);
    if(!at.length)return null;
    const g=new LineSegmentsGeometry();g.setPositions(at);const line=new LineSegments2(g,this.lineMaterial(options));line.frustumCulled=false;return line;
  }
  /** Show a scene of the service. The camera stays unless `fit` is set. */
  setModel(data,fit=false){
    this.clear(this.root);this.clear(this.marks);this.model=null;this.hovered=null;
    if(data){
      const points=new Float32Array(bytes(data.vertices)),index=new Uint32Array(bytes(data.triangles)),lines=new Float32Array(bytes(data.lines)),g=new T.BufferGeometry();
      g.setAttribute("position",new T.BufferAttribute(points,3));g.setIndex(new T.BufferAttribute(index,1));g.computeVertexNormals();g.computeBoundingBox();
      const face=new T.MeshStandardMaterial({color:COLORS.part,metalness:.15,roughness:.55,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1,clippingPlanes:[this.cut]});
      // the inside is drawn in one flat colour, so a cut looks like solid material
      const inside=new T.MeshBasicMaterial({color:0xd98f57,side:T.BackSide,clippingPlanes:[this.cut]});
      this.body=new T.Mesh(g,face);this.back=new T.Mesh(g,inside);this.back.visible=false;this.edges=this.polylines(lines,data.edges,{color:COLORS.edge,linewidth:1.3});
      this.root.add(this.body,this.back);if(this.edges)this.root.add(this.edges);
      this.model={data,points,index,lines};this.bounds.copy(g.boundingBox);
    }
    this.setMode(this.mode);this.applySection();this.drawGrid();if(fit)this.fit("iso",false);this.draw();
  }
  setMode(mode){
    this.mode=mode;if(!this.model)return;
    const m=this.body.material;this.body.visible=mode!=="wire";m.transparent=mode==="glass";m.opacity=mode==="glass"?.32:1;m.depthWrite=mode!=="glass";m.needsUpdate=true;
    if(this.edges)this.edges.visible=mode!=="plain";this.back.visible=!!this.section&&mode!=="wire"&&mode!=="glass";this.draw();
  }
  setSection(s){this.section=s;this.applySection();this.draw()}
  applySection(){
    const s=this.section;
    if(!s)this.cut.set(new T.Vector3(-1,0,0),1e9);
    else{const n=new T.Vector3();n.setComponent("xyz".indexOf(s.axis),s.flip?1:-1);this.cut.set(n,s.flip?-s.at:s.at)}
    if(this.back)this.back.visible=!!s&&this.mode!=="wire"&&this.mode!=="glass";
  }
  setGrid(on){this.showGrid=on;this.drawGrid();this.draw()}
  drawGrid(){
    this.clear(this.floor);if(!this.showGrid)return;
    const s=this.bounds.getSize(new T.Vector3()),c=this.bounds.getCenter(new T.Vector3()),size=Math.max(s.x,s.y,10),step=niceStep(size/8),n=Math.ceil(size*1.1/step),x=Math.round(c.x/step)*step,y=Math.round(c.y/step)*step,z=this.bounds.min.z-this.radius()*.002,at=[],strong=[];
    for(let i=-n;i<=n;i++){const list=i%5?at:strong;list.push(x+i*step,y-n*step,z,x+i*step,y+n*step,z,x-n*step,y+i*step,z,x+n*step,y+i*step,z)}
    for(const [p,o] of [[at,.22],[strong,.45]]){const g=new T.BufferGeometry();g.setAttribute("position",new T.Float32BufferAttribute(p,3));this.floor.add(new T.LineSegments(g,new T.LineBasicMaterial({color:0x7d8b99,transparent:true,opacity:o,depthWrite:false})))}
    this.gridStep=step;
  }

  /* picking */
  rayAt(x,y){this.ray.setFromCamera(new T.Vector2(x/this.w*2-1,1-y/this.h*2),this.camera);return this.ray.ray}
  /** Face or edge below the pointer. An edge wins when it is within 6 pixels and not hidden. */
  pick(x,y,{edges=true,faces=true}={}){
    if(!this.model)return null;
    this.rayAt(x,y);const {data,lines}=this.model;let hit=null;
    if(this.body.visible||faces){const was=this.body.visible;this.body.visible=true;hit=this.ray.intersectObject(this.body,false).find(h=>this.cut.distanceToPoint(h.point)>=-1e-6)||null;this.body.visible=was}
    if(edges){
      let best=null,d=6;const a=new T.Vector3(),b=new T.Vector3();
      data.edges.forEach((e,n)=>{
        let last=null;
        for(let i=e.first;i<e.first+e.count;i++){
          a.fromArray(lines,i*3);const s=this.screen([a.x,a.y,a.z]);
          if(last){
            const ux=s[0]-last[0],uy=s[1]-last[1],L=ux*ux+uy*uy||1e-9,k=Math.min(Math.max(((x-last[0])*ux+(y-last[1])*uy)/L,0),1),q=Math.hypot(x-last[0]-ux*k,y-last[1]-uy*k);
            if(q<d){
              const p=b.clone().lerp(a,k),away=this.ray.ray.origin.distanceTo(p),tolerance=this.pixel(p)*10+this.radius()*.002;
              if(this.cut.distanceToPoint(p)>=-1e-6&&(!hit||this.mode==="wire"||this.mode==="glass"||away<=this.ray.ray.origin.distanceTo(hit.point)+tolerance)){d=q;best={kind:"edge",index:n,item:e,point:p.toArray()}}
            }
          }
          last=s;b.copy(a);
        }
      });
      if(best)return best;
    }
    if(!faces||!hit)return null;
    const n=data.faces.findIndex(f=>hit.faceIndex>=f.first&&hit.faceIndex<f.first+f.count);
    return n<0?null:{kind:"face",index:n,item:data.faces[n],point:hit.point.toArray(),normal:hit.face.normal.toArray()};
  }
  faceMesh(i,material){const f=this.model.data.faces[i],g=new T.BufferGeometry();g.setAttribute("position",this.body.geometry.getAttribute("position"));g.setAttribute("normal",this.body.geometry.getAttribute("normal"));g.setIndex(new T.BufferAttribute(this.model.index.slice(f.first*3,(f.first+f.count)*3),1));return new T.Mesh(g,material)}
  /** Colour the selected and the hovered items. */
  mark(selected,hovered){
    this.clear(this.marks);if(!this.model)return;
    const paint=(q,color,strong)=>{
      if(q.kind==="face"&&this.model.data.faces[q.index])this.marks.add(this.faceMesh(q.index,new T.MeshBasicMaterial({color,transparent:true,opacity:strong?.55:.38,side:T.DoubleSide,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1,clippingPlanes:[this.cut]})));
      if(q.kind==="edge"&&this.model.data.edges[q.index]){const l=this.polylines(this.model.lines,[this.model.data.edges[q.index]],{color,linewidth:strong?5:4,depthTest:false,transparent:true});if(l){l.renderOrder=5;this.marks.add(l)}}
    };
    for(const q of selected)paint(q,COLORS.select,true);
    if(hovered&&!selected.some(q=>q.kind===hovered.kind&&q.index===hovered.index))paint(hovered,COLORS.hover,false);
    this.draw();
  }
  /** Point where the pointer meets a plane {origin, normal}. */
  onPlane(x,y,plane){const p=new T.Vector3(),n=vec(plane.normal);return this.rayAt(x,y).intersectPlane(new T.Plane().setFromNormalAndCoplanarPoint(n,vec(plane.origin)),p)?p.toArray():null}

  /* drag arrows: each moves along one line */
  setHandles(list){
    this.clear(this.arrows);this.handles=list.map(h=>{
      const g=new T.Group(),m=new T.MeshBasicMaterial({color:h.color??COLORS.select,depthTest:false,transparent:true,opacity:.95}),shaft=new T.Mesh(new T.CylinderGeometry(.9,.9,30,12),m),head=new T.Mesh(new T.ConeGeometry(4,12,20),m),grip=new T.Mesh(new T.CylinderGeometry(8,8,50,8),new T.MeshBasicMaterial({visible:false}));
      shaft.position.y=20;head.position.y=40;grip.position.y=25;for(const o of [shaft,head])o.renderOrder=9;g.add(shaft,head,grip);g.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),vec(h.dir).normalize());g.position.copy(vec(h.at));this.arrows.add(g);return {...h,group:g,grip,material:m};
    });this.draw();
  }
  moveHandles(ids,shift){for(const h of this.handles)if(ids.includes(h.id))h.group.position.copy(vec(h.at)).add(vec(shift));this.draw()}
  scaleArrows(){for(const h of this.handles)h.group.scale.setScalar(this.pixel(h.group.position)*1.35)}
  handleAt(x,y){this.arrows.updateMatrixWorld(true);this.rayAt(x,y);let best=null,d=Infinity;for(const h of this.handles){const q=this.ray.intersectObject(h.grip,false)[0];if(q&&q.distance<d){d=q.distance;best=h}}return best}
  /** Position along the line of an arrow that is closest to the pointer ray. */
  along(h,x,y){
    const r=this.rayAt(x,y),u=vec(h.dir).normalize(),w=vec(h.at).sub(r.origin),b=u.dot(r.direction),den=1-b*b;
    if(den<1e-4)return null;
    return (b*w.dot(r.direction)-w.dot(u))/den;
  }

  /* pointer */
  listen(){
    let down=null,grab=null;this.events=[];
    const at=e=>{const b=this.canvas.getBoundingClientRect();return [e.clientX-b.left,e.clientY-b.top]},on=(t,f,o)=>{this.canvas.addEventListener(t,f,o);this.events.push([t,f])};
    on("pointerdown",e=>{
      const [x,y]=at(e);this.stopTurn?.();this.canvas.focus({preventScroll:true});down={x,y,button:e.button,moved:false};
      if(e.button===0){
        const h=this.handleAt(x,y);
        if(h){grab={h,start:this.along(h,x,y)??0,value:0};this.controls.enabled=false;this.canvas.setPointerCapture(e.pointerId);this.on.dragStart?.(h.id);e.stopImmediatePropagation();return}
        if(this.on.down?.(x,y,e)){this.controls.enabled=false;this.canvas.setPointerCapture(e.pointerId);e.stopImmediatePropagation()}
      }
    },{capture:true});
    on("pointermove",e=>{
      const [x,y]=at(e);
      if(down&&Math.hypot(x-down.x,y-down.y)>4)down.moved=true;
      if(grab){const v=this.along(grab.h,x,y);if(v!==null){grab.value=v-grab.start;this.on.drag?.(grab.h.id,grab.value,e)}return}
      if(this.on.move?.(x,y,e,down))return;
      if(down)return;
      const h=this.handles.length?this.handleAt(x,y):null;this.canvas.style.cursor=h?"grab":"";
      this.on.hover?.(h?null:[x,y]);
    });
    const up=e=>{
      const [x,y]=at(e),click=down&&!down.moved&&down.button===0;
      if(grab){const {h,value}=grab;grab=null;down=null;this.controls.enabled=true;this.on.dragEnd?.(h.id,value,e);return}
      const taken=this.on.up?.(x,y,e,down);this.controls.enabled=true;down=null;
      if(click&&!taken&&e.type==="pointerup")this.on.click?.(x,y,e);
    };
    on("pointerup",up);on("pointercancel",up);on("pointerleave",()=>{if(!down)this.on.hover?.(null)});on("dblclick",e=>this.on.double?.(...at(e),e));on("contextmenu",e=>e.preventDefault());
  }

  /* previews */
  setGhost(objects){this.clear(this.ghost);for(const o of objects||[])this.ghost.add(o);this.draw()}
  solidMaterial(color,opacity=.45){return new T.MeshStandardMaterial({color,transparent:opacity<1,opacity,side:T.DoubleSide,depthWrite:opacity>=1,roughness:.6})}
  line(points,color,{width=2,closed=false,over=true,dashed=false}={}){
    const at=[],p=closed?[...points,points[0]]:points;for(let i=1;i<p.length;i++)at.push(...p[i-1],...p[i]);
    const g=new LineSegmentsGeometry();g.setPositions(at.length?at:[0,0,0,0,0,0]);const m=this.lineMaterial({color,linewidth:width,depthTest:!over,transparent:true,dashed,dashSize:3,gapSize:2});const l=new LineSegments2(g,m);if(dashed)l.computeLineDistances();l.renderOrder=over?6:1;l.frustumCulled=false;return l;
  }
  arrow(from,to,color){const a=vec(from),d=vec(to).sub(a),L=d.length()||1,m=new T.MeshStandardMaterial({color,roughness:.6}),turn=new T.Quaternion().setFromUnitVectors(new T.Vector3(0,1,0),d.clone().normalize()),make=(g,at)=>{const o=new T.Mesh(g,m);o.quaternion.copy(turn);o.position.copy(a).addScaledVector(d,at);return o};return [make(new T.CylinderGeometry(L*.025,L*.025,L*.72,12),.36),make(new T.ConeGeometry(L*.08,L*.28,20),.86)]}
  dot(p,color,pixels=5){const m=new T.Mesh(new T.SphereGeometry(1,16,12),new T.MeshBasicMaterial({color,depthTest:false,transparent:true}));m.position.copy(vec(p));m.scale.setScalar(this.pixel(m.position)*pixels);m.renderOrder=8;return m}
  box(lo,hi,material){const s=hi.map((v,i)=>Math.max(v-lo[i],1e-6)),m=new T.Mesh(new T.BoxGeometry(...s),material);m.position.set(...lo.map((v,i)=>v+s[i]/2));return m}
  frame(lo,hi,color,opacity=.6){const s=hi.map((v,i)=>Math.max(v-lo[i],1e-6)),l=new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(...s)),new T.LineBasicMaterial({color,transparent:true,opacity}));l.position.set(...lo.map((v,i)=>v+s[i]/2));return l}
  /** Prism over sketch loops: regions of [outline, holes] in a plane, from height a to b. */
  prism(plane,regions,a,b,color){
    const y=new T.Vector3().crossVectors(vec(plane.normal),vec(plane.x)),place=new T.Matrix4().makeBasis(vec(plane.x),y,vec(plane.normal)).setPosition(vec(plane.origin));
    return regions.map(([outline,holes])=>{
      const path=p=>p.map(q=>new T.Vector2(q[0],q[1])),s=new T.Shape(path(outline));s.holes=holes.map(h=>new T.Path(path(h)));
      const g=new T.ExtrudeGeometry(s,{depth:Math.max(Math.abs(b-a),1e-4),bevelEnabled:false});g.translate(0,0,Math.min(a,b));g.applyMatrix4(place);return new T.Mesh(g,this.solidMaterial(color));
    });
  }
  /** Face of the model moved along its normal, with the band between both places. */
  shifted(i,distance,color){
    const f=this.model.data.faces[i],m=this.faceMesh(i,this.solidMaterial(color,.6)),n=f.plane.normal;m.position.set(...n.map(v=>v*distance));
    const out=[m],y=new T.Vector3().crossVectors(vec(n),vec(f.plane.x)).toArray(),at=[],P=(q,h)=>f.plane.origin.map((v,k)=>v+f.plane.x[k]*q[0]+y[k]*q[1]+n[k]*h);
    for(const loop of f.loops)loop.forEach((q,k)=>{const r=loop[(k+1)%loop.length];at.push(...P(q,0),...P(r,0),...P(r,distance),...P(q,0),...P(r,distance),...P(q,distance))});
    const g=new T.BufferGeometry();g.setAttribute("position",new T.Float32BufferAttribute(at,3));g.computeVertexNormals();out.push(new T.Mesh(g,this.solidMaterial(color,.3)));return out;
  }

  /* words in the view */
  setNotes(notes){this.notes=notes||[];this.labels.replaceChildren(...this.notes.map(n=>{const d=document.createElement("div");d.className="stage-note "+(n.tone||"");d.textContent=n.text;return d}));this.placeLabels()}
  placeLabels(){this.notes.forEach((n,i)=>{const [x,y,z]=this.screen(n.at),d=this.labels.children[i];if(d){d.style.transform=`translate(${Math.round(x)}px,${Math.round(y)}px) translate(-50%,-130%)`;d.style.display=z>1?"none":""}})}
  picture(){this.paint();return this.canvas.toDataURL("image/png")}
}

/** Prepare loops for drawing: which outline holds which holes. */
export function regionsOf(loops){
  const inside=(p,poly)=>{let c=false;for(let i=0,j=poly.length-1;i<poly.length;j=i++){const a=poly[i],b=poly[j];if((a[1]>p[1])!==(b[1]>p[1])&&p[0]<(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0])c=!c}return c};
  const depth=loops.map((l,i)=>loops.filter((o,j)=>j!==i&&inside(l[0],o)).length);
  return loops.flatMap((l,i)=>depth[i]%2?[]:[[l,loops.filter((o,j)=>j!==i&&depth[j]===depth[i]+1&&inside(o[0],l))]]);
}
export {T,vec};
