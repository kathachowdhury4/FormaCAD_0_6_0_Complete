/* Stage that can also show a calculated field on the surface: colour, movement, animation and probe. */
import {Stage,T,bytes} from "./stage.js";
import {SCALES} from "./result.js";

const floats=text=>new Float32Array(bytes(text));
export class ResultStage extends Stage{
  /** Load the surface of a calculation. */
  setResult(field){
    this.dropResult();if(!field)return;
    const g=new T.BufferGeometry(),base=floats(field.vertices),index=new Uint32Array(bytes(field.triangles));
    g.setAttribute("position",new T.BufferAttribute(base.slice(),3));g.setAttribute("uv",new T.BufferAttribute(new Float32Array(base.length/3*2),2));g.setIndex(new T.BufferAttribute(index,1));g.computeVertexNormals();
    const count=new Map();for(let i=0;i<index.length;i+=3)for(const [a,b] of [[0,1],[1,2],[2,0]]){const p=index[i+a],q=index[i+b],k=p<q?p*4294967+q:q*4294967+p;count.set(k,count.has(k)?null:[p,q])}
    const rim=[...count.values()].filter(Boolean).flat(),e=new T.BufferGeometry();e.setAttribute("position",new T.BufferAttribute(new Float32Array(rim.length*3),3));
    const material=new T.MeshStandardMaterial({roughness:.75,metalness:0,side:T.DoubleSide,clippingPlanes:[this.cut],polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});
    this.result={field,base,index,rim,group:new T.Group(),mesh:new T.Mesh(g,material),lines:new T.LineSegments(e,new T.LineBasicMaterial({color:0x22303c,clippingPlanes:[this.cut]})),values:{stress:field.stress&&floats(field.stress),temperature:field.temperature&&floats(field.temperature),move:field.movement&&floats(field.movement)}};
    const m=this.result.values.move;if(m){const size=new Float32Array(m.length/3);for(let i=0;i<size.length;i++)size[i]=Math.hypot(m[3*i],m[3*i+1],m[3*i+2]);this.result.values.movement=size}
    this.result.lines.frustumCulled=this.result.mesh.frustumCulled=false;this.result.group.add(this.result.mesh,this.result.lines);this.scene.add(this.result.group);
  }
  dropResult(){this.play(false);if(this.result){this.clear(this.result.group);this.scene.remove(this.result.group);this.texture?.dispose();this.texture=null;this.result=null}this.root.visible=true;this.draw()}
  /** Colour by a named quantity between two values. */
  paintField(name,low,high){
    const r=this.result;if(!r)return;const v=r.values[name==="safety"?"stress":name],uv=r.mesh.geometry.getAttribute("uv"),span=high-low||1;if(!v)return;
    for(let i=0;i<v.length;i++)uv.setXY(i,Math.min(Math.max((v[i]-low)/span,.002),.998),.5);uv.needsUpdate=true;
    this.texture?.dispose();const data=new Uint8Array(1024);for(let i=0;i<256;i++)data.set([...SCALES[name==="safety"?"safety":name==="temperature"?"heat":"size"]((i+.5)/256),255],i*4);
    this.texture=new T.DataTexture(data,256,1);this.texture.colorSpace=T.SRGBColorSpace;this.texture.magFilter=this.texture.minFilter=T.LinearFilter;this.texture.needsUpdate=true;r.mesh.material.map=this.texture;r.mesh.material.needsUpdate=true;r.shown=name;this.root.visible=false;this.draw();
  }
  /** Shape with the movement shown `factor` times larger. */
  bend(factor){
    const r=this.result;if(!r)return;const p=r.mesh.geometry.getAttribute("position"),l=r.lines.geometry.getAttribute("position"),m=r.values.move;
    for(let i=0;i<p.array.length;i++)p.array[i]=r.base[i]+(m?m[i]*factor:0);
    r.rim.forEach((q,k)=>{l.array[3*k]=p.array[3*q];l.array[3*k+1]=p.array[3*q+1];l.array[3*k+2]=p.array[3*q+2]});p.needsUpdate=l.needsUpdate=true;r.factor=factor;r.mesh.geometry.boundingSphere=null;this.draw();
  }
  /** Swing between the free and the loaded shape. */
  play(on,factor=0){
    cancelAnimationFrame(this.swing);this.swing=0;if(!on){if(this.result)this.bend(factor);return}
    const start=performance.now(),step=now=>{this.bend(factor*(1-Math.cos((now-start)/700))/2);this.swing=requestAnimationFrame(step)};this.swing=requestAnimationFrame(step);
  }
  /** Value of the shown quantity below the pointer. */
  probe(x,y){
    const r=this.result;if(!r||!this.root||this.root.visible)return null;this.rayAt(x,y);const h=this.ray.intersectObject(r.mesh,false).find(q=>this.cut.distanceToPoint(q.point)>=-1e-6);if(!h)return null;
    const p=r.mesh.geometry.getAttribute("position"),[a,b,c]=[h.face.a,h.face.b,h.face.c],at=i=>new T.Vector3().fromBufferAttribute(p,i),w=T.Triangle.getBarycoord(h.point,at(a),at(b),at(c),new T.Vector3()),mix=v=>v[a]*w.x+v[b]*w.y+v[c]*w.z;
    return {at:h.point.toArray(),...Object.fromEntries(["stress","movement","temperature"].filter(k=>r.values[k]).map(k=>[k,mix(r.values[k])]))};
  }
  showPart(on){if(this.result)this.result.group.visible=!on;this.root.visible=on||!this.result;this.draw()}
  dispose(){cancelAnimationFrame(this.swing);super.dispose()}
}
