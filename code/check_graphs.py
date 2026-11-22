"""Brute-force check of |Q0(G)| = 2^n * sum_{U subset V} 2^{c(G[U])} for general interaction graphs, and of the bounds 2*4^n-2^n <= |Q0(G)| <= 6^n."""
import itertools, numpy as np
from collections import Counter
def comps(n, edges, U):
    seen=set(); c=0
    adj={j:[] for j in range(n)}
    for a,b in edges: adj[a].append(b); adj[b].append(a)
    for s in U:
        if s in seen: continue
        c+=1; st=[s]; seen.add(s)
        while st:
            v=st.pop()
            for w in adj[v]:
                if w in U and w not in seen: seen.add(w); st.append(w)
    return c
def formula(n, edges):
    tot=0
    for r in range(n+1):
        for U in itertools.combinations(range(n), r): tot+=2**comps(n,edges,set(U))
    return 2**n*tot
def brute(n, edges):
    G=np.array(list(itertools.product([1,-1],repeat=n)))
    E=np.array(edges) if edges else np.zeros((0,2),int)
    ZZ=G[:,E[:,0]]*G[:,E[:,1]] if len(edges) else np.zeros((len(G),0),int)
    lin=(G[:,None,:]-G[None,:,:]).reshape(-1,n); bnd=(ZZ[:,None,:]-ZZ[None,:,:]).reshape(len(lin),len(edges))
    key=np.concatenate([lin,bnd],1).astype(np.int8); neg=-key
    cnt=Counter(k.tobytes() for k in key)
    return sum(cnt.get(neg[i].tobytes(),0) for i in range(len(key)))
path=lambda n:[(j,j+1) for j in range(n-1)]
cyc=lambda n:path(n)+[(n-1,0)]
star=lambda n:[(0,j) for j in range(1,n)]
comp=lambda n:[(a,b) for a in range(n) for b in range(a+1,n)]
cases=[("path",4,path(4)),("path",5,path(5)),("cycle",4,cyc(4)),("cycle",5,cyc(5)),("star",5,star(5)),("complete",4,comp(4)),("complete",5,comp(5)),
       ("empty",4,[]),("triangle+pendant",4,[(0,1),(1,2),(0,2),(2,3)]),("two disjoint edges",4,[(0,1),(2,3)]),("path P3 + isolated",4,[(0,1),(1,2)])]
allok=True
for name,n,E in cases:
    b,f=brute(n,E),formula(n,E); lo=2*4**n-2**n; hi=6**n
    ok=(b==f) and lo<=b<=hi; allok&=ok
    print(f"{name:20s} n={n} |E|={len(E):2d}  brute={b:7d} formula={f:7d} bounds [{lo},{hi}] ok={ok}")
print("ALL OK" if allok else "MISMATCH")
