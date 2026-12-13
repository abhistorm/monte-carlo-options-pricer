import numpy as np, pytest
from options import bs_price, greeks, mc_price, implied_vol
S,K,T,r,sig=100.,100.,1.,0.05,0.20
def test_call_known_value(): assert bs_price(S,K,T,r,sig,"call")==pytest.approx(10.4506,abs=1e-3)
def test_put_known_value(): assert bs_price(S,K,T,r,sig,"put")==pytest.approx(5.5735,abs=1e-3)
def test_put_call_parity():
    assert bs_price(S,K,T,r,sig,"call")-bs_price(S,K,T,r,sig,"put")==pytest.approx(S-K*np.exp(-r*T),abs=1e-10)
def test_expiry_payoff():
    assert bs_price(120,K,0,r,sig,"call")==20 and bs_price(80,K,0,r,sig,"put")==20
def test_deep_itm_otm():
    assert bs_price(200,K,T,r,sig,"call")>99 and bs_price(50,K,T,r,sig,"call")<0.1
def test_delta_bounds():
    assert 0<greeks(S,K,T,r,sig,"call")["delta"]<1 and -1<greeks(S,K,T,r,sig,"put")["delta"]<0
def test_gamma_vega_positive():
    g=greeks(S,K,T,r,sig); assert g["gamma"]>0 and g["vega"]>0 and g["theta"]<0
def test_greeks_finite_difference():
    h=1e-4; fd=(bs_price(S+h,K,T,r,sig)-bs_price(S-h,K,T,r,sig))/(2*h)
    assert greeks(S,K,T,r,sig)["delta"]==pytest.approx(fd,abs=1e-5)
def test_mc_close_to_bs():
    mc,se=mc_price(S,K,T,r,sig,"call",n=400_000)
    assert abs(mc-bs_price(S,K,T,r,sig,"call"))<4*se
def test_mc_put_close_to_bs():
    mc,se=mc_price(S,K,T,r,sig,"put",n=400_000)
    assert abs(mc-bs_price(S,K,T,r,sig,"put"))<4*se
def test_antithetic_reduces_se():
    _,se_a=mc_price(S,K,T,r,sig,n=100_000,antithetic=True)
    _,se_p=mc_price(S,K,T,r,sig,n=100_000,antithetic=False)
    assert se_a<se_p
def test_iv_roundtrip():
    for Kk in (80,95,100,110,130):
        p=bs_price(S,Kk,T,r,0.27,"call"); assert implied_vol(p,S,Kk,T,r,"call")==pytest.approx(0.27,abs=1e-8)
def test_iv_rejects_arbitrage_price():
    with pytest.raises(ValueError): implied_vol(0.01,S,80,T,r,"call")
def test_price_increases_with_vol():
    assert bs_price(S,K,T,r,0.3)>bs_price(S,K,T,r,0.1)
def test_mc_seed_reproducible():
    assert mc_price(S,K,T,r,sig,n=10_000)[0]==mc_price(S,K,T,r,sig,n=10_000)[0]
