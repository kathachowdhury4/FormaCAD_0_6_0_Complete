"""Synthetic client cases: every case runs real workflows, checks them against formulas written here, and changes the design if a check fails."""
import json,math,random,time,hashlib,copy
class Case:
    def __init__(s,ops,product,number,family,client,country,sector,seed):
        s.ops=ops;s.product=product;s.r=random.Random(seed);s.d=dict(number=number,product=product,family=family,client=client,country=country,sector=sector,seed=seed,brief=[],runs=[],checks=[],changes=[],results=[],pictures=[],errors=[])
    def brief(s,*a):s.d["brief"]+=[list(q) for q in a]
    def run(s,op,params,why=""):
        t=time.time();e=None;q=None
        try:q=s.ops.execute(s.product,op,params)
        except Exception as x:e=f"{type(x).__name__}: {str(x)[:200]}"
        s.d["runs"].append(dict(op=op,why=why,seconds=round(time.time()-t,4),error=e,input_sha256=hashlib.sha256(json.dumps(params,sort_keys=True,default=str).encode()).hexdigest()));s.last=(op,params)
        if e:raise RuntimeError(op+": "+e)
        return q
    def refuse(s,op,params,text):
        """a request that must be refused"""
        t=time.time();e=None
        try:s.ops.execute(s.product,op,params)
        except Exception as x:e=str(x)[:160]
        s.d["runs"].append(dict(op=op,why="wrong request, must be refused",seconds=round(time.time()-t,4),error=None,refused=e));s.flag(text,e is not None,"refused" if e else "accepted")
    def near(s,name,value,expected,tol=1e-3,unit=""):
        s.d["checks"].append(dict(kind="independent",name=name,value=float(value),target=float(expected),tol=tol,unit=unit,ok=bool(abs(value-expected)<=tol*max(abs(expected),1e-12))))
    def most(s,name,value,limit,unit=""):s.d["checks"].append(dict(kind="requirement",name=name,value=float(value),target=float(limit),rule="max",unit=unit,ok=bool(value<=limit*(1+1e-9))));return value<=limit*(1+1e-9)
    def least(s,name,value,limit,unit=""):s.d["checks"].append(dict(kind="requirement",name=name,value=float(value),target=float(limit),rule="min",unit=unit,ok=bool(value>=limit*(1-1e-9))));return value>=limit*(1-1e-9)
    def flag(s,name,ok,text=""):s.d["checks"].append(dict(kind="requirement",name=name,text=text or ("yes" if ok else "no"),ok=bool(ok)))
    def change(s,text):s.d["changes"].append(text)
    def result(s,*a):s.d["results"]+=[[k,(round(v,6) if isinstance(v,float) else v),u] for k,v,u in a]
    def picture(s,kind,title,**k):s.d["pictures"].append(dict(kind=kind,title=title,**k))
    def finish(s):
        bad=[c for c in s.d["checks"] if not c["ok"]];s.d["outcome"]="ERROR" if s.d["errors"] else "BRIEF NOT MET" if bad else "MET AFTER CHANGES" if s.d["changes"] else "MET FIRST TIME";return s.d
def box(w,d,h,at=None,id="B",op="base"):return {"id":id,"op":op,"shape":{"type":"box","width":w,"depth":d,"height":h,**({"at":at} if at else {})}}
def cyl(r,h,at=None,id="H",op="cut"):return {"id":id,"op":op,"shape":{"type":"cylinder","radius":r,"height":h,**({"at":at} if at else {})}}
def doc(*f):return {"features":list(f)}
def rect(w,h,x=0,y=0):return [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
def circle(r,x=0,y=0,n=48):return [[x+r*math.cos(2*math.pi*i/n),y+r*math.sin(2*math.pi*i/n)] for i in range(n+1)]
def close(p):return p+[p[0]]
PRE="Aster Birch Cobalt Delmar Eastgate Fenwick Granite Harbour Indigo Juniper Kestrel Larkspur Meridian Northway Orchard Pinnacle Quarry Riverton Summit Tamarind Umber Vantage Westbrook Yarrow Zenith".split()
POST={"cad":"Machines Fabrication Structures Engineering Equipment Automation Systems Works Instruments Mobility".split(),"cam":"Precision Machining Tooling Components Aerospace Dies Castings Gears Medical Turning".split()}
SEC={"cad":["Machine building","Steel construction","Process plant","Rail vehicles","Energy equipment","Medical equipment","Packaging machines","Marine equipment","Electrical cabinets","Farm machinery"],"cam":["Aerospace parts","Automotive parts","Mould and die","Medical parts","Energy parts","Hydraulics","Electronics housings","Rail parts","General machining","Tool making"]}
def fingerprint(x):
    """SHA-256 of a result with numbers rounded to 7 digits, so that harmless rounding does not count as a change"""
    def g(v):
        if isinstance(v,bool) or v is None or isinstance(v,str):return v
        if isinstance(v,(int,float)):return 0.0 if abs(v)<1e-9 else float(f"{float(v):.6e}")
        if isinstance(v,dict):return {k:g(q) for k,q in v.items() if not (k in ("step_base64","dxf_base64","source_sha256") or k=="sha256" and ("instances" in v or "step_base64" in v))} # files hold the time of writing; the hash of the program text changes with its layout
        return [g(q) for q in v]
    return hashlib.sha256(json.dumps(g(x),sort_keys=True).encode()).hexdigest()
