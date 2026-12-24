# scripted check of the challenge scenes and new skills with known goals
import sys,numpy as np,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from robot_agent.sim import *
from robot_agent.skills import Skills
from robot_agent.hybrid import Runner
from robot_agent.agent import Trace
def f(j):
    t,st,k=j;configure_libero()
    try: w=World(Scenario("libero_10",t,st,sensor="camera",challenge=k,wording="test"))
    except RuntimeError as e: return j,None,str(e),[]
    s=Skills(w,True);tr=Trace();r=Runner(s,tr,clear=True);r.look();W=[]
    if k=="weigh":
        for n in sorted(w._challenge.expected)+[n for n in ("milk_1","orange_juice_1","alphabet_soup_1","tomato_sauce_1") if w._env.sim.model.body_mass[w._env.sim.model.body_name2id(w._env.objects_dict[n].root_body)]==.04]:
            a=r.pick(n); W.append(a.data.get("weight_g",a.code)); r.release(n,"put_down",{})
    for n in sorted(w._challenge.expected):
        if r.pick(n).ok: r.release(n,"place",dict(target="basket_1"))
    for _ in range(10): w.step([0]*6+[-1])
    ok=w._success(); i=w.instruction; w.close(); return j,ok,i,W,[(c["tool"],"/".join(c["arguments"].values()),c["code"],c["data"].get("blocked_by")) for c in tr.calls]
if __name__=="__main__":
    J=[(t,s,k) for t in (0,1) for s in range(30,40) for k in ("semantic","blocked","weigh","fallback","change")]
    K=Counter()
    with ProcessPoolExecutor(40) as p:
        for r in p.map(f,J):
            K[r[0][2],r[1]]+=1
            if not r[1]: print(*r)
    print(K)
