"""python run_cases.py cad|cam out.jsonl first last [workers]"""
import sys,json,os,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=Path(os.environ.get("FORMA_ROOT",H.parents[1]));sys.path[:0]=[str(H),str(ROOT)]
import engine
def one(a):
    product,n=a
    import logging;logging.disable(50)
    from workbench import operations as O
    M=__import__(product+"_cases");j=n-1;x=M.plan()[j];fam,fn,k,country=x[:4]
    client=f"{engine.PRE[(j*7+k)%25]} {engine.POST[product][(j//3+k)%10]} {n:03d} (fictional)"
    c=engine.Case(O,product,n,fam,client,country,engine.SEC[product][(j+k)%10],7000+n)
    if len(x)>4:c.d["machine"]=x[4]
    try:fn(c,k)
    except Exception as e:c.d["errors"].append(f"{type(e).__name__}: {str(e)[:300]}");c.d["trace"]=traceback.format_exc()[-900:]
    c.finish();
    ids=[o.id for o in O.OPS if product in o.products];B=json.loads((H/"reference.json").read_text()) if (H/"reference.json").exists() else {}
    for t in range(2):
        i=ids[(2*j+t)%len(ids)];q=dict(op=i,ok=False)
        try:
            x=O.execute(product,i,O.example(product,i));f=engine.fingerprint(x);q.update(ok=True,fingerprint=f,same=B.get(i)==f if i in B else None)
        except Exception as e:q["error"]=str(e)[:200]
        c.d.setdefault("reference",[]).append(q)
    return c.d
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    p,out,a,b=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);w=int(sys.argv[5]) if len(sys.argv)>5 else 2;n={}
    with open(out,"w") as f,ProcessPoolExecutor(w) as ex:
        for d in ex.map(one,[(p,i) for i in range(a,b+1)]):f.write(json.dumps(d,default=str)+"\n");f.flush();n[d["outcome"]]=n.get(d["outcome"],0)+1
    print(n)
