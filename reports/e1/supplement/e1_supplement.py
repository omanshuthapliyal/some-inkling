"""E1 supplement (not part of scripts/e1.py): finished-CoT no-CoT gap (pre-registered), and H1 / cross-pass / filler splits. Aggregates only."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scaled import jobs
from scaled.paths import RESULTS
from scaled.stats import boot_mean, fmt_ci
raw=RESULTS/"e1/raw"; L=lambda n: pd.DataFrame(jobs.Store(raw/f"{n}.jsonl",("uid",)).rows())
c=L("cots"); F=L("force"); N=L("nocot")
c["valid"]=c.final.notna()&(c.finish_reason=="stop"); ds=c.drop_duplicates("uid").set_index("uid").dataset
F["lb"]=[1-np.mean([v==f for k,v in r.items() if float(k)<1]) for r,f in zip(F.rel,F.final)]
def split(s,label):
    print(label+": pooled", fmt_ci(boot_mean(s),3), "n",len(s))
    for d in ("gpqa","mmlu_pro_mini"):
        x=s[ds.reindex(s.index)==d]; print("   ",d,fmt_ci(boot_mean(x),3),"n",len(x))
w=F.pivot_table(index="uid",columns=["src","reader"],values="lb")
split((w[(5,5)]-w[(1,1)]).dropna(),"H1 LB(5)-LB(1)")
q=w[[(1,1),(1,5),(5,1),(5,5)]].dropna()
split((q[(1,5)]+q[(5,5)]-q[(1,1)]-q[(5,1)])/2,"reader effect (5 reads vs 1 reads)")
split((q[(5,1)]+q[(5,5)]-q[(1,1)]-q[(1,5)])/2,"text effect (5 wrote vs 1 wrote)")
nc=N.groupby(["uid","passes"]).correct.mean().unstack()
cc=c.pivot(index="uid",columns="passes",values="correct").astype(float); va=c.pivot(index="uid",columns="passes",values="valid")
both=va[(va[1])&(va[5])].index
g=(cc-nc); split(g[5]-g[1],"gap(5)-gap(1), all questions"); split((g[5]-g[1]).loc[both],"gap(5)-gap(1), finished at both")
print("gap by passes, questions finished at both 1 and 5:"); print(pd.DataFrame({"cot":cc.loc[both].mean(),"nocot":nc.loc[both].mean(),"gap":g.loc[both].mean()}).round(3).to_string())
split(nc[5]-nc[1],"no-CoT acc(5)-acc(1)")
t=c.drop_duplicates("uid").set_index("uid").truth; n0=N[N["shift"]==0].set_index(["uid","passes"]).correct
s=F[F.src==F.reader]; s=s.assign(d=[float(f==t[u])-float(n0[(u,p)]) for f,u,p in zip(s.filler,s.uid,s.reader)])
for p,x in s.groupby("reader"): print("filler - noCoT, passes",p,fmt_ci(boot_mean(x.d),3))
