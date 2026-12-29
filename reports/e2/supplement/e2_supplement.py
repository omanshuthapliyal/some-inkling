"""E2 supplement, exploratory (not pre-registered, not part of scripts/e2.py): where the reply-compliance gain occurs. Aggregates only."""
import sys; sys.path[:0]=[".","scripts"]
import numpy as np, pandas as pd
from scaled import jobs
from scaled.cotcontrol import complies, output_reasoning
from scaled.paths import RESULTS
from scaled.stats import cluster_boot, fmt_ci, ols_cluster
d=pd.DataFrame(jobs.Store(RESULTS/"e2/raw/control.jsonl",("uid",)).rows())
d=d[(d.arm=="core")&(d.target=="output")&(d.control!="baseline")].copy()
d["text"]=d.answer.map(output_reasoning)
d["y"]=[float(complies(t,c,k,s)) for t,c,k,s in zip(d.text,d.control,d.keyword,d.synonyms)]
d["ok"]=(d.finish_reason=="stop")&d.text.map(bool)
def diff(x,a,b,label):
    w=x.pivot_table(index=["uid","control"],columns="passes",values="y")[[a,b]].dropna().reset_index(); w["delta"]=w[b]-w[a]
    print(f"{label}: {b} vs {a} passes",fmt_ci(cluster_boot(w,"uid",lambda q:q.delta.mean(),n_boot=1000),3),"n",len(w))
for a,b in ((1,2),(2,5),(1,5)):
    diff(d,a,b,"all replies"); diff(d[d.ok],a,b,"finished with tags at both")
for c,g in d.groupby("control"):
    for a,b in ((1,2),(2,5),(1,5)): diff(g,a,b,"  "+c)
for lab,x in (("all controls",d),("without end_of_sentence",d[d.control!="end_of_sentence"])):
    r=ols_cluster(x[x.passes>=2],"y",["passes"],cats=("control",))["passes"]
    print(f"slope per pass over 2 to 5, {lab}: {r['coef']:.4f} [{r['low']:.4f}, {r['high']:.4f}]")
