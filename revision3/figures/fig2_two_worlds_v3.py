"""Figure 2: two latent distributions in the 95% profile-likelihood set (Japan, T=5, k=10%, pmax=10%).
(a) concentration of the fatal-crash rate; (b) observed vs implied fatal share of injury crashes by injury count."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import poisson
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 10})
R = ''
al, ap, wmin = np.load(R + 'ident/cert_world_jp_gap_min_pmax0.1_full_afix_q3.841.npy')
_, _, wmax = np.load(R + 'ident/cert_world_jp_gap_max_pmax0.1_full_afix_q3.841.npy')
SRC = 'data_root/'
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
key = ms.set_index(['iy', 'ix']).index
h = cm[cm.year.isin(range(2019, 2024))].groupby(['iy', 'ix'])[['n', 'fatal']].sum().reindex(key, fill_value=0)
T = 5; r = al * ap
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
cols = {'min': '#2b6cb0', 'max': '#c0392b'}
for nm, w, lab in [('min', wmin, 'Distribution 1'), ('max', wmax, 'Distribution 2')]:
    o = np.argsort(-r); cw = np.cumsum(w[o]); cr = np.cumsum(w[o] * r[o]) / (w @ r)
    x = np.concatenate([[1e-5], cw]); y = np.concatenate([[0], cr])
    C = np.interp(0.10, x, y)
    ax[0].plot(x * 100, y * 100, color=cols[nm], lw=1.6, label=f'{lab}: $C$ = {C*100:.1f}%')
ax[0].axvline(10, color='0.5', ls='--', lw=0.8); ax[0].set_xscale('log'); ax[0].set_xlim(0.01, 100); ax[0].set_ylim(0, 100)
ax[0].set_xlabel('Top share of units (%)'); ax[0].set_ylabel('Share of fatal-crash rate (%)'); ax[0].legend(frameon=False, fontsize=7, loc='upper left')
ax[0].set_title('(a) Concentration of fatal risk', fontsize=10)
# (b) fatal share of injury crashes by injury-count class
bins = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 529)]
lab_b = ['1', '2', '3-4', '5-9', '10-19', '20-49', '50+']
obs, imp = [], {'min': [], 'max': []}; Y, F = h.n.to_numpy(), h.fatal.to_numpy()
for lo, hi in bins:
    sel = (Y >= lo) & (Y <= hi); obs.append(F[sel].sum() / Y[sel].sum())
    ys = np.arange(lo, hi + 1); pm = poisson.pmf(ys[:, None], T * al[None, :])
    for nm, w in [('min', wmin), ('max', wmax)]:
        imp[nm].append(((pm * (ys[:, None] * ap[None, :])) @ w).sum() / ((pm * ys[:, None]) @ w).sum())
xx = np.arange(len(bins))
ax[1].plot(xx, np.array(obs) * 100, 'ko', ms=5, label='Observed')
ax[1].plot(xx, np.array(imp['min']) * 100, '-', color=cols['min'], lw=1.4, label='Distribution 1')
ax[1].plot(xx, np.array(imp['max']) * 100, '--', color=cols['max'], lw=1.4, label='Distribution 2')
ax[1].set_xticks(xx); ax[1].set_xticklabels(lab_b, rotation=45); ax[1].set_xlabel('Injury crashes in 2019-2023')
ax[1].set_ylabel('Fatal share of injury crashes (%)'); ax[1].legend(frameon=False, fontsize=7); ax[1].set_title('(b) Fit to the observed history', fontsize=10)
# (c) mean and standard deviation of the fatal share within bands of the injury-crash rate (weights w * lambda)
bands = [(0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, 1e9)]; blab = ['<.03', '.03-.1', '.1-.3', '.3-1', '1-3', '3+']
for off, (nm, w, lab) in zip([-0.12, 0.12], [('min', wmin, 'Distribution 1'), ('max', wmax, 'Distribution 2')]):
    mu, sd = [], []
    for lo, hi in bands:
        j = (al >= lo) & (al < hi); ww = w[j] * al[j]
        e1 = (ww * ap[j]).sum() / ww.sum(); e2 = (ww * ap[j] ** 2).sum() / ww.sum()
        mu.append(e1 * 100); sd.append(np.sqrt(max(e2 - e1 ** 2, 0)) * 100)
    ax[2].errorbar(np.arange(len(bands)) + off, mu, yerr=[np.minimum(sd, mu), sd], fmt='o' if nm == 'min' else 's', color=cols[nm], ms=4, lw=1.2, capsize=2, label=lab)
    print(nm, 'mean', np.round(mu, 2), 'sd', np.round(sd, 2))
ax[2].set_xticks(np.arange(len(bands))); ax[2].set_xticklabels(blab, rotation=45)
ax[2].set_xlabel('Injury-crash rate $\\lambda$ (per year)'); ax[2].set_ylabel('Fatal share $p$ (%), mean $\\pm$ SD')
ax[2].legend(frameon=False, fontsize=7); ax[2].set_title('(c) Fatal share given the rate', fontsize=10)
for a in ax: a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('figures/fig2_two_worlds_v3.pdf'); fig.savefig('figures/fig2_two_worlds_v3.png', dpi=200)
print('obs', np.round(np.array(obs) * 100, 2)); print('min', np.round(np.array(imp['min']) * 100, 2)); print('max', np.round(np.array(imp['max']) * 100, 2))
# numbers quoted in the text
for nm, w in [('min', wmin), ('max', wmax)]:
    print(nm, 'max |implied - observed| (pt)', np.round(np.max(np.abs(np.array(imp[nm]) - np.array(obs))) * 100, 3))
    o = np.argsort(-r); cw = np.cumsum(w[o]); sel = (cw > 0.05) & (cw - w[o] < 0.20)
    lo_rate = (al[o] >= 0.03) & (al[o] < 0.3)
    print(nm, 'share of units ranked top 5-20% with rate 0.03-0.3:', round(float((w[o] * sel * lo_rate).sum() / (w[o] * sel).sum()), 3))
