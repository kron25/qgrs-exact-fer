import json,math,collections
D=json.load(open("exact7.json"))
g=collections.defaultdict(list)
for r in D:
    fe=int(r["fe"])
    if fe<10: continue
    key=(r["kind"],r["code"],r["channel"],r["L"],r["scramble"])
    g[key].append((float(r["ebn0"]),fe,r["sim"]/r["exact"],(r["sim"]/r["exact"]-1)*math.sqrt(fe)))
allr=[];big=[];zs=[]
for k,v in sorted(g.items()):
    rs=[x[2] for x in v]; allr+=rs; big+=[x[2] for x in v if x[1]>1000]; zs+=[x[3] for x in v]
    print(k,"pts",len(v),"ratio %.3f-%.3f"%(min(rs),max(rs)),"max|z| %.1f"%max(abs(x[3]) for x in v))
print("all",len(allr),"%.3f-%.3f"%(min(allr),max(allr)),"| >1000FE",len(big),"%.3f-%.3f"%(min(big),max(big)),"| |z|>2:",sum(abs(z)>2 for z in zs),"|z|>3:",sum(abs(z)>3 for z in zs))
