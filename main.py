import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from options import bs_price, greeks, mc_price, implied_vol
S,K,T,r,sigma=100.0,100.0,1.0,0.05,0.20
out={}
for kind in ("call","put"):
    bs=bs_price(S,K,T,r,sigma,kind); mc,se=mc_price(S,K,T,r,sigma,kind)
    out[kind]=dict(bs=round(bs,4),mc=round(mc,4),mc_se=round(se,4),
                   abs_err=round(abs(mc-bs),4),greeks={k:round(v,4) for k,v in greeks(S,K,T,r,sigma,kind).items()})
# put-call parity check
out["parity_residual"]=abs((bs_price(S,K,T,r,sigma,"call")-bs_price(S,K,T,r,sigma,"put"))-(S-K*np.exp(-r*T)))
# implied vol round-trip across strikes (synthetic smile)
ivs=[]
for Kk in range(80,125,5):
    true_iv=0.20+0.0008*(Kk-100)**2/10
    p=bs_price(S,Kk,T,r,true_iv,"call"); rec=implied_vol(p,S,Kk,T,r,"call")
    ivs.append((Kk,round(true_iv,4),round(rec,6)))
out["iv_max_abs_err"]=max(abs(a-b) for _,a,b in ivs)
# convergence
ns=[1_000,5_000,20_000,100_000,500_000]; errs=[]; ses=[]
bs=bs_price(S,K,T,r,sigma,"call")
for n in ns:
    mc,se=mc_price(S,K,T,r,sigma,"call",n=n); errs.append(abs(mc-bs)); ses.append(se)
out["convergence"]=[dict(n=n,abs_err=round(e,4),se=round(s,4)) for n,e,s in zip(ns,errs,ses)]
fig,ax=plt.subplots(1,3,figsize=(15,4))
ax[0].loglog(ns,errs,"o-",label="|MC-BS|"); ax[0].loglog(ns,ses,"s--",label="std error")
ax[0].set_xlabel("paths"); ax[0].set_ylabel("error"); ax[0].set_title("MC convergence"); ax[0].legend(); ax[0].grid(True,which="both",alpha=.3)
spots=np.linspace(60,140,200)
ax[1].plot(spots,[bs_price(s,K,T,r,sigma,"call") for s in spots],label="call")
ax[1].plot(spots,[bs_price(s,K,T,r,sigma,"put") for s in spots],label="put")
ax[1].axvline(K,color="grey",ls=":"); ax[1].set_xlabel("spot"); ax[1].set_ylabel("price"); ax[1].set_title("BS price vs spot"); ax[1].legend(); ax[1].grid(alpha=.3)
ax[2].plot([i[0] for i in ivs],[i[1]*100 for i in ivs],"o-",label="true IV %")
ax[2].plot([i[0] for i in ivs],[i[2]*100 for i in ivs],"x",ms=10,label="recovered IV %")
ax[2].set_xlabel("strike"); ax[2].set_ylabel("implied vol %"); ax[2].set_title("IV solver round-trip (synthetic smile)"); ax[2].legend(); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig("results.png",dpi=130)
json.dump(out,open("metrics.json","w"),indent=2); print(json.dumps(out,indent=2))
