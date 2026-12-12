"""Item #7: reliability-vs-relatedness trade-off of a surrogate. Units have injury rate lam ~ Gamma(shape a_l, mean m)
and fatality share p ~ Beta with mean pbar and concentration kappa (independent of lam). Target = next-period fatal rate lam*p.
Rules: rank by own fatal history (Yf ~ Poi(T lam p)) vs by injury history (Yn ~ Poi(T lam)). Expected capture (ties split)
is computed from E[lam p | count] by Monte Carlo with many units. Low kappa = fatality share varies a lot = weak relatedness."""
import numpy as np, json
rng = np.random.default_rng(20261211)

def cap(score, target, k):
    o = np.argsort(-score, kind='stable'); s = score[o]; t = target[o]; N = len(s); n_take = int(k * N)
    thr = s[n_take - 1]; above = s > thr; tie = s == thr
    need = n_take - above.sum(); share = need / tie.sum()
    return (t[above].sum() + share * t[tie].sum()) / target.sum()

N, k, m, a_l, pbar = 400_000, 0.10, 1.0, 0.8, 0.01   # injury mean 1/unit-year (Japan-like mesh scale), 1% fatal share
out = []
for kappa in [2, 5, 20, 100, 1000]:          # Beta concentration: relatedness of injuries to fatalities
    for T in [1, 3, 5, 10]:
        lam = rng.gamma(a_l, m / a_l, N); p = rng.beta(pbar * kappa, (1 - pbar) * kappa, N); tgt = lam * p
        Yn = rng.poisson(T * lam); Yf = rng.binomial(Yn, p)
        Cceil = np.sort(tgt)[::-1][: int(k * N)].sum() / tgt.sum()
        r = dict(kappa=kappa, T=T, ceiling=Cceil, own_fatal=cap(Yf.astype(float), tgt, k), injury=cap(Yn.astype(float), tgt, k),
                 corr_lam_target=float(np.corrcoef(lam, tgt)[0, 1]))
        out.append(r); print(f'kappa {kappa:5d} T {T:2d}  corr(lam, lam*p) {r["corr_lam_target"]:.2f}  ceiling {Cceil:.3f}  '
                            f'fatal-history {r["own_fatal"]:.3f}  injury-history {r["injury"]:.3f}  winner {"injury" if r["injury"] > r["own_fatal"] else "fatal"}')
json.dump(out, open('theory/surrogate_tradeoff_sim.json', 'w'), indent=1)
