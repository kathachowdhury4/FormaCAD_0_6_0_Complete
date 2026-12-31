/* Machine in the 3D view: bodies on their axes, the work on the table, and the reachable tool directions. */
import {T} from "./stage.js";

const LOOK={fixed:0x8b97a3,tilt:0x6f8296,table:0x9aa7b3,head:0x55636f},M4=()=>new T.Matrix4();
const floats=t=>{const s=atob(t),b=new Uint8Array(s.length);for(let i=0;i<s.length;i++)b[i]=s.charCodeAt(i);return new Float32Array(b.buffer)};
const turnAt=(axis,deg,h)=>M4().makeTranslation(0,0,h).multiply(M4().makeRotationAxis(new T.Vector3(...axis),deg*Math.PI/180)).multiply(M4().makeTranslation(0,0,-h));
/** Place of cradle and table and the lean of the tool, from the rotary axes; the same rule as the service. */
export function placesOf(machine,q){
  const h=machine.axis_height_mm,I=M4(),up=new T.Vector3(0,0,1);
  if(!machine.rotary)return {tilt:I,table:I,tool:up};
  if(machine.rotary==="A"){const m=turnAt([1,0,0],q[0],h);return {tilt:I,table:m,tool:up}}
  const spin=M4().makeRotationZ(q[0]*Math.PI/180);
  if(machine.tilting_head)return {tilt:I,table:spin,tool:up.applyAxisAngle(new T.Vector3(0,1,0),q[1]*Math.PI/180)};
  const tilt=turnAt(machine.rotary==="table_BC"?[0,1,0]:[1,0,0],q[1],h);return {tilt,table:tilt.clone().multiply(spin),tool:up};
}
export class MachineRun{
  constructor(result){
    this.result=result;this.width=result.machine.axes.length;this.values=floats(result.axis_values);this.times=floats(result.times);
    const b=result.to_base,s=result.shift;this.seat=M4().makeTranslation(...s).multiply(M4().set(...b[0],0,...b[1],0,...b[2],0,0,0,0,1));
  }
  /** Axis positions during a move. */
  at(index,share){
    const w=this.width,b=index*w,a=Math.max(index-1,0)*w;return Array.from({length:w},(_,k)=>this.values[a+k]+(this.values[b+k]-this.values[a+k])*share);
  }
}
/** Meshes of the machine. */
export class MachineBodies{
  constructor(result){
    this.group=new T.Group();this.parts={};
    for(const [name,rows] of Object.entries(result.bodies)){
      const g=this.parts[name]=new T.Group(),m=new T.MeshStandardMaterial({color:LOOK[name],metalness:.35,roughness:.55,transparent:name==="head"||name==="fixed",opacity:name==="head"?.55:name==="fixed"?.8:1});
      for(const r of rows){
        let o;if(r.kind==="box"){const s=r.hi.map((v,i)=>v-r.lo[i]);o=new T.Mesh(new T.BoxGeometry(...s),m);o.position.set(...r.lo.map((v,i)=>v+s[i]/2))}
        else{o=new T.Mesh(new T.CylinderGeometry(r.radius,r.radius,r.hi[2]-r.lo[2],56),m);o.rotation.x=Math.PI/2;o.position.z=(r.lo[2]+r.hi[2])/2}
        g.add(o);const e=new T.LineSegments(new T.EdgesGeometry(o.geometry,30),new T.LineBasicMaterial({color:0x33424f,transparent:true,opacity:.5}));e.position.copy(o.position);e.rotation.copy(o.rotation);g.add(e);
      }
      g.matrixAutoUpdate=name==="head"||name==="fixed";this.group.add(g);
    }
  }
  update(places,nose){this.parts.tilt.matrix.copy(places.tilt);this.parts.table.matrix.copy(places.table);const h=this.parts.head;h.position.copy(nose);h.quaternion.setFromUnitVectors(new T.Vector3(0,0,1),places.tool)}
}
/** Points of a dome around the part: green where the tool can come from, grey where it cannot. */
export function dome(rows,center,radius,seat){
  const at=[],color=[],good=new T.Color(0x2f9e6e),none=new T.Color(0xb9c4cd),back=seat?new T.Matrix4().extractRotation(seat).invert():null;
  for(const r of rows){const d=new T.Vector3(...r.direction);if(back)d.applyMatrix4(back);at.push(center[0]+d.x*radius,center[1]+d.y*radius,center[2]+d.z*radius);const c=r.reached?good:none;color.push(c.r,c.g,c.b)}
  const g=new T.BufferGeometry();g.setAttribute("position",new T.Float32BufferAttribute(at,3));g.setAttribute("color",new T.Float32BufferAttribute(color,3));const p=new T.Points(g,new T.PointsMaterial({size:7,sizeAttenuation:false,vertexColors:true,transparent:true,opacity:.85}));p.frustumCulled=false;return p;
}
