import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
# Figure: closed-form delay-limit stability boundary c*(a,d) vs. exact discrete edge, and exact iteration counts (e1_results.jsonl from delayed_quadratic.py).
from scipy.optimize import brentq
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
def cstar(a,d):
    th=lambda w: w-np.arctan(d/w)-np.arctan(a*w)
    ws=np.linspace(1e-6,6,20000); v=th(ws); k=np.where(np.diff(np.sign(v))>0)[0][0]
    w=brentq(th,ws[k],ws[k+1]); return w*np.sqrt(w*w+d*d)/np.sqrt(1+a*a*w*w)
def rho(tau,a,d,c):
    al=a*tau; be=1-d/tau; el=c/tau**2
    p=np.zeros(tau+3); p[0]=1; p[1]=-(1+be); p[2]=be   # z^tau (z^2-(1+b)z+b)
    p[-2]+=el*(1+al); p[-1]+=-el*al
    return np.abs(np.roots(p)).max()
def edge(tau,a,d):
    lo,hi=1e-4,5.0
    for _ in range(50):
        m=(lo+hi)/2; (lo,hi)=(m,hi) if rho(tau,a,d,m)<1 else (lo,m)
    return lo
fig,ax=plt.subplots(1,2,figsize=(7.0,2.6))
A=np.linspace(0,4,161); cols=["#1f77b4","#ff7f0e","#2ca02c","#d62728"]
for d,cl in zip([0.02,0.1,0.5,1.0],cols):
    ax[0].plot(A,[cstar(a,d) for a in A],color=cl,lw=1.4,label=f"$d={d}$")
    for a in [0,0.5,1,1.5,2,3,4]:
        ax[0].plot(a,edge(32,a,d),"o",ms=3,color=cl,mfc="none")
Ad=np.linspace(1.0001,4,200); ph=[brentq(lambda w: w-np.arctan(a*w),1e-3,np.pi/2) for a in Ad]
ax[0].plot(Ad,[p*p/np.sqrt(1+a*a*p*p) for a,p in zip(Ad,ph)],"k--",lw=1,label="$d\\to0$ limit")
ax[0].axvline(1.725,color="gray",lw=0.6,ls=":"); ax[0].set_xlabel("forecast horizon $a=\\alpha/\\tau$"); ax[0].set_ylabel("$c^\\star(a,d)=\\tau^2\\eta L$ at stability edge")
ax[0].set_title("(a) closed-form boundary (lines) vs. exact $\\tau=32$ (circles)",fontsize=8); ax[0].legend(fontsize=7,frameon=False,loc="upper right")
R=[json.loads(l) for l in open("e1_results.jsonl")]
mk={1:"o",2:"s",4:"^",8:"D"}
for m,cl,nm in [("hb","#d62728","delayed HB"),("fhb","#1f77b4","FoMo-HB")]:
    for t in [1,2,4,8]:
        xs=sorted([r for r in R if r["method"]==m and r["tau"]==t],key=lambda r:r["kappa"])
        ax[1].loglog([r["kappa"] for r in xs],[r["iters"]/t for r in xs],marker=mk[t],color=cl,ms=3.5,lw=1,label=f"{nm}, $\\tau={t}$" if t in (1,8) else None,alpha=0.5+0.0625*t)
K=np.logspace(1,4,20)
ax[1].loglog(K,1.349*np.sqrt(K),"k--",lw=1,label="$1.349\\sqrt{\\kappa}$ (theory)")
ax[1].loglog(K,K/np.pi,"k:",lw=1,label="$\\kappa/\\pi$ (HB lower bound)")
ax[1].set_xlabel("condition number $\\kappa$"); ax[1].set_ylabel("iterations / $\\tau$"); ax[1].set_title("(b) exact spectral iteration counts",fontsize=8)
ax[1].legend(fontsize=6.5,frameon=False)
plt.tight_layout(); plt.savefig("figs/fig_theory.pdf"); plt.savefig("figs/fig_theory.png",dpi=200)
