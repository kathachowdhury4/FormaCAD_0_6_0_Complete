/* Stage for many placed parts. Each different part is stored once and drawn as instances, so thousands stay fluent. */
import {Stage,COLORS,T,bytes,vec} from "./stage.js";

const PAINT=[0xb9c4cf,0x9db8cf,0xc9bda4,0xa9c4b0,0xc4aeb9,0xaab0c8,0xc7c7a6,0xa5c3c6];
const rad=Math.PI/180;
/** Matrix of a place {at, turn}: position in mm and rotation vector in degrees. */
export function matrixOf(place,shift=null){
  const r=vec(place.turn||[0,0,0]),a=r.length()*rad,p=vec(place.at||[0,0,0]);if(shift)p.add(vec(shift));
  return new T.Matrix4().compose(p,new T.Quaternion().setFromAxisAngle(a?r.normalize():new T.Vector3(0,0,1),a),new T.Vector3(1,1,1));
}
/** Lines drawn as instances: the renderer needs only the instance matrix, as for a mesh. */
class InstancedLines extends T.LineSegments{
  constructor(geometry,material,matrix,count){super(geometry,material);this.isInstancedMesh=true;this.instanceMatrix=matrix;this.instanceColor=null;this.morphTexture=null;this.count=count;this.frustumCulled=false}
}

export class AssemblyStage extends Stage{
  /** Geometry of one part from a scene of the service. */
  part(scene){
    const points=new Float32Array(bytes(scene.vertices)),index=new Uint32Array(bytes(scene.triangles)),lines=new Float32Array(bytes(scene.lines)),g=new T.BufferGeometry(),at=[];
    g.setAttribute("position",new T.BufferAttribute(points,3));g.setIndex(new T.BufferAttribute(index,1));g.computeVertexNormals();g.computeBoundingBox();g.computeBoundingSphere();
    for(const r of scene.edges)for(let i=r.first;i<r.first+r.count-1;i++)for(let k=0;k<6;k++)at.push(lines[i*3+k]);
    const e=new T.BufferGeometry();e.setAttribute("position",new T.Float32BufferAttribute(at,3));
    return {scene,points,index,lines,body:g,edges:e};
  }
  /** Show placed parts: components [{id, part, at, turn}] and scenes by part name. */
  setAssembly(components,scenes,fit=false){
    this.setModel(null);this.groups=[];this.items=new Map();this.shifts=null;this.placed=false;
    const rows=new Map();for(const c of components)if(scenes[c.part])rows.set(c.part,[...(rows.get(c.part)||[]),c]);
    let color=0;
    for(const [key,list] of rows){
      const part=this.part(scenes[key]),face=new T.MeshStandardMaterial({color:0xffffff,metalness:.15,roughness:.55,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1,clippingPlanes:[this.cut]});
      const inside=new T.MeshBasicMaterial({color:0xd98f57,side:T.BackSide,clippingPlanes:[this.cut]}),mesh=new T.InstancedMesh(part.body,face,list.length),back=new T.InstancedMesh(part.body,inside,list.length);
      back.instanceMatrix=mesh.instanceMatrix;back.visible=false;const edges=new InstancedLines(part.edges,new T.LineBasicMaterial({color:COLORS.edge,clippingPlanes:[this.cut]}),mesh.instanceMatrix,list.length);
      mesh.frustumCulled=back.frustumCulled=false;mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      const group={key,part,mesh,back,edges,ids:list.map(c=>c.id),paint:new T.Color(PAINT[color++%PAINT.length])};this.groups.push(group);this.root.add(mesh,back,edges);
      list.forEach((c,index)=>{this.items.set(c.id,{group,index,place:{at:c.at||[0,0,0],turn:c.turn||[0,0,0]}});mesh.setColorAt(index,group.paint)});
    }
    this.setPlaces({});this.setMode(this.mode);this.applySection();if(fit)this.fit("iso",false);
  }
  /** Move parts; `places` holds only the changed ones. */
  setPlaces(places,shifts=this.shifts,factor=this.factor||0){
    const all=!this.placed||shifts!==this.shifts||factor!==this.factor,dirty=new Set();this.placed=true;this.shifts=shifts;this.factor=factor;
    for(const [id,p] of Object.entries(places)){const q=this.items.get(id);if(q)q.place=p}
    for(const [id,q] of this.items){if(all||places[id]){const s=shifts?.[id];q.group.mesh.setMatrixAt(q.index,matrixOf(q.place,s&&factor?s.map(v=>v*factor):null));dirty.add(q.group)}}
    for(const g of dirty){g.mesh.instanceMatrix.needsUpdate=true;g.mesh.boundingSphere=null}
    this.measure();this.drawGrid();this.draw();
  }
  measure(){
    this.bounds.makeEmpty();const m=new T.Matrix4(),b=new T.Box3();
    for(const g of this.groups||[])for(let i=0;i<g.ids.length;i++){g.mesh.getMatrixAt(i,m);this.bounds.union(b.copy(g.part.body.boundingBox).applyMatrix4(m))}
    if(this.bounds.isEmpty())this.bounds.set(vec([-30,-30,0]),vec([30,30,30]));
  }
  matrix(id){const q=this.items?.get(id),m=new T.Matrix4();if(q)q.group.mesh.getMatrixAt(q.index,m);return m}
  /** Colour whole parts: {id: colour}. */
  tint(colors){
    for(const g of this.groups||[]){g.ids.forEach((id,i)=>g.mesh.setColorAt(i,colors[id]!==undefined?new T.Color(colors[id]):g.paint));if(g.mesh.instanceColor)g.mesh.instanceColor.needsUpdate=true}
    this.draw();
  }
  setMode(mode){
    this.mode=mode;
    for(const g of this.groups||[]){
      const m=g.mesh.material;g.mesh.visible=mode!=="wire";m.transparent=mode==="glass";m.opacity=mode==="glass"?.32:1;m.depthWrite=mode!=="glass";m.needsUpdate=true;g.edges.visible=mode!=="plain";g.back.visible=!!this.section&&mode!=="wire"&&mode!=="glass";
    }
    this.draw();
  }
  applySection(){super.applySection();for(const g of this.groups||[])g.back.visible=!!this.section&&this.mode!=="wire"&&this.mode!=="glass"}
  /** Part, face or edge below the pointer. */
  pick(x,y,{edges=true}={}){
    this.rayAt(x,y);let best=null;
    for(const g of this.groups||[]){const was=g.mesh.visible;g.mesh.visible=true;const h=this.ray.intersectObject(g.mesh,false).find(q=>this.cut.distanceToPoint(q.point)>=-1e-6);g.mesh.visible=was;if(h&&(!best||h.distance<best.h.distance))best={g,h}}
    if(!best)return null;
    const {g,h}=best,component=g.ids[h.instanceId],data=g.part.scene,local=h.point.clone().applyMatrix4(this.matrix(component).invert()).toArray(),base={component,part:g.key,point:h.point.toArray(),local};
    if(edges){const e=this.edgeNear(g,component,x,y,h.point);if(e)return {...base,...e}}
    const n=data.faces.findIndex(f=>h.faceIndex>=f.first&&h.faceIndex<f.first+f.count);
    return n<0?null:{...base,kind:"face",index:n,item:data.faces[n]};
  }
  edgeNear(g,component,x,y,hit){
    const m=this.matrix(component),a=new T.Vector3(),b=new T.Vector3(),near=this.ray.ray.origin.distanceTo(hit),slack=this.pixel(hit)*10+this.radius()*.002;let d=6,best=null;
    g.part.scene.edges.forEach((e,index)=>{
      let last=null;
      for(let i=e.first;i<e.first+e.count;i++){
        a.fromArray(g.part.lines,i*3).applyMatrix4(m);const s=this.screen(a.toArray());
        if(last){
          const ux=s[0]-last[0],uy=s[1]-last[1],L=ux*ux+uy*uy||1e-9,k=Math.min(Math.max(((x-last[0])*ux+(y-last[1])*uy)/L,0),1),q=Math.hypot(x-last[0]-ux*k,y-last[1]-uy*k);
          if(q<d&&this.ray.ray.origin.distanceTo(b.clone().lerp(a,k))<=near+slack){d=q;best={kind:"edge",index,item:e}}
        }
        last=s;b.copy(a);
      }
    });
    return best;
  }
  /** Colour chosen faces and edges of placed parts. */
  markPicks(picks){
    this.clear(this.marks);
    for(const {pick,color} of picks){
      const q=this.items?.get(pick.component);if(!q)continue;const part=q.group.part,m=this.matrix(pick.component);let o;
      if(pick.kind==="face"){
        const f=part.scene.faces[pick.index],g=new T.BufferGeometry();if(!f)continue;g.setAttribute("position",part.body.getAttribute("position").clone());g.setIndex(new T.BufferAttribute(part.index.slice(f.first*3,(f.first+f.count)*3),1));
        o=new T.Mesh(g,new T.MeshBasicMaterial({color,transparent:true,opacity:.6,side:T.DoubleSide,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1,clippingPlanes:[this.cut]}));
      }else{const e=part.scene.edges[pick.index];if(!e)continue;o=this.polylines(part.lines,[e],{color,linewidth:5,depthTest:false,transparent:true});o.renderOrder=5}
      o.applyMatrix4(m);this.marks.add(o);
    }
    this.draw();
  }
  /** Lines from the present place to the exploded one. */
  trails(shifts,factor){
    if(!factor){this.setGhost([]);return}const out=[],centre=new T.Vector3();let n=0;
    for(const [id,q] of this.items){const s=shifts[id];if(!s||Math.hypot(...s)*factor<1e-6||n++>300)continue;q.group.part.body.boundingBox.getCenter(centre);const from=centre.clone().applyMatrix4(matrixOf(q.place)).toArray();out.push(this.line([from,from.map((v,i)=>v+s[i]*factor)],0x7d8b99,{width:1.2,over:false}))}
    this.setGhost(out);
  }
}
