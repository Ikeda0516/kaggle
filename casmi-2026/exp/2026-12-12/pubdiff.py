# 12-12: neontune vs neon (both with pc+net) on the box and ev250, and a simulation of the Public difference on 125 molecules.
import json,random
d=json.load(open("/home/yuma/kg/casmi/work/endgame/rrdump_1212.json"))
random.seed(0)
def dif(rows): return [r["rr"]["s531neontunepc+net"]-r["rr"]["s531neonpc+net"] for r in rows]
box=dif([r for r in d if r["set"]!="ev250"]); ev=dif([r for r in d if r["set"]=="ev250"])
for n,x in (("box",box),("ev250",ev)):
    m=sum(x)/len(x); print(n,len(x),"mean %.4f"%m,"moved",sum(a!=0 for a in x),"up",sum(a>0 for a in x),"down",sum(a<0 for a in x), "largest losses",sorted(x)[:5],"gains",sorted(x)[-5:])
for c1 in (0,0.3,0.6,1):
    for flip in (0,0.5):
        s=[]
        for _ in range(20000):
            t=0
            for _ in range(125):
                a=random.choice(ev if random.random()<c1 else box)
                if a and random.random()<flip: a=-a
                t+=a
            s.append(t/125)
        s.sort(); lo=sum(v<=-0.0020 for v in s)/len(s); near=sum(-0.0040<=v<=-0.0020 for v in s)/len(s)
        sd=(sum(v*v for v in s)/len(s)-(sum(s)/len(s))**2)**.5
        print("c1",c1,"flip",flip,"mean %.4f sd %.4f P(diff<=-0.002) %.3f P(-0.004..-0.002) %.3f"%(sum(s)/len(s),sd,lo,near))
