"""Black-Scholes + Monte Carlo European option pricing, Greeks, implied vol."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

def _d1d2(S,K,T,r,sigma):
    d1=(np.log(S/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    return d1, d1-sigma*np.sqrt(T)

def bs_price(S,K,T,r,sigma,kind="call"):
    if T<=0: return max(S-K,0.0) if kind=="call" else max(K-S,0.0)
    d1,d2=_d1d2(S,K,T,r,sigma)
    if kind=="call": return S*norm.cdf(d1)-K*np.exp(-r*T)*norm.cdf(d2)
    return K*np.exp(-r*T)*norm.cdf(-d2)-S*norm.cdf(-d1)

def greeks(S,K,T,r,sigma,kind="call"):
    d1,d2=_d1d2(S,K,T,r,sigma); pdf=norm.pdf(d1); disc=np.exp(-r*T)
    delta=norm.cdf(d1) if kind=="call" else norm.cdf(d1)-1
    gamma=pdf/(S*sigma*np.sqrt(T))
    vega=S*pdf*np.sqrt(T)/100.0                      # per 1 vol point
    theta=(-(S*pdf*sigma)/(2*np.sqrt(T))
           - (r*K*disc*norm.cdf(d2) if kind=="call" else -r*K*disc*norm.cdf(-d2)))/365.0
    rho=(K*T*disc*norm.cdf(d2) if kind=="call" else -K*T*disc*norm.cdf(-d2))/100.0
    return dict(delta=float(delta),gamma=float(gamma),vega=float(vega),
                theta=float(theta),rho=float(rho))

def mc_price(S,K,T,r,sigma,kind="call",n=200_000,seed=42,antithetic=True):
    """Monte Carlo with antithetic variates; returns (price, std_error)."""
    rng=np.random.default_rng(seed)
    z=rng.standard_normal(n//2 if antithetic else n)
    if antithetic: z=np.concatenate([z,-z])
    ST=S*np.exp((r-0.5*sigma**2)*T+sigma*np.sqrt(T)*z)
    payoff=np.maximum(ST-K,0) if kind=="call" else np.maximum(K-ST,0)
    disc=np.exp(-r*T)
    return float(disc*payoff.mean()), float(disc*payoff.std(ddof=1)/np.sqrt(len(payoff)))

def implied_vol(price,S,K,T,r,kind="call"):
    lo,hi=1e-6,5.0
    f=lambda s: bs_price(S,K,T,r,s,kind)-price
    if f(lo)*f(hi)>0: raise ValueError("price outside no-arbitrage bounds")
    return float(brentq(f,lo,hi,xtol=1e-12))
