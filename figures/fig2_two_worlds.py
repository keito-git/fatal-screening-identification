"""Figure 2 (v4): two latent distributions at the ends of the 95% profile-likelihood set
(Japan, T=5, k=10%, pmax=10%, corrected rule shares).
(a) share of the fatal-crash rate held by the top share of units, with the ceiling C at k = 10% marked;
(b) observed and implied fatal share of injury crashes by injury-count class;
(c) rate-weighted mean and SD of the fatal share within bands of the injury-crash rate.
Style follows figures4papers: thick left/bottom axes, no top/right spines, edged markers and bars,
fixed colours (Distribution 1 blue, Distribution 2 red, observed black), one shared legend below the panels.
Run from the repository root: python figures/fig2_two_worlds_v4.py OUT_DIR
"""
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import poisson

mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
                     'mathtext.bf': 'Times New Roman:bold', 'pdf.fonttype': 42, 'font.size': 9,
                     'axes.linewidth': 1.1, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
                     'xtick.major.size': 3, 'ytick.major.size': 3})
OUT = sys.argv[1] if len(sys.argv) > 1 else 'figures'
SRC = 'data_root/jp_mesh/'
C1, C2, INK = '#2b6cb0', '#c0392b', '#222222'
K = 0.10
al, ap, w1 = np.load('ident/cert_world_jp_gap_min_pmax0.1_full_afix_q3.841.npy')
_, _, w2 = np.load('ident/cert_world_jp_gap_max_pmax0.1_full_afix_q3.841.npy')
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
h = cm[cm.year.isin(range(2019, 2024))].groupby(['iy', 'ix'])[['n', 'fatal']].sum().reindex(
    ms.set_index(['iy', 'ix']).index, fill_value=0)
T = 5; r = al * ap


def ceiling(w, k):
    o = np.argsort(-r); cw = np.cumsum(w[o]); j = np.searchsorted(cw, k)
    top = (w[o][:j] * r[o][:j]).sum() + (k - (cw[j - 1] if j > 0 else 0)) * r[o][j]
    return top / (w @ r)


def style(a):
    a.spines[['top', 'right']].set_visible(False)
    a.tick_params(labelsize=8.5)


fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.55), gridspec_kw=dict(width_ratios=[1.05, 1, 1]))
# (a) concentration of the fatal-crash rate
for w, c, ls in [(w1, C1, '-'), (w2, C2, '--')]:
    o = np.argsort(-r); cw = np.cumsum(w[o]); cr = np.cumsum(w[o] * r[o]) / (w @ r)
    x = np.concatenate([[1e-4], cw]); y = np.concatenate([[0], cr])
    ax[0].plot(x * 100, y * 100, color=c, lw=1.6, ls=ls)
    C = ceiling(w, K)
    ax[0].plot(K * 100, C * 100, 'o', ms=5, color=c, mec=INK, mew=0.6, zorder=5)
    print('C', round(C * 100, 2))
ax[0].axvline(K * 100, color='0.55', ls=':', lw=0.9, zorder=0)
ax[0].text(0.013, 90, '$C$ = 82.7%', ha='left', va='center', fontsize=8.3, color=C2)
ax[0].text(0.013, 79, '$C$ = 68.7%', ha='left', va='center', fontsize=8.3, color=C1)
ax[0].text(K * 100 * 1.12, 6, '$k=10\\%$', fontsize=8.5, color=INK)
ax[0].set_xscale('log'); ax[0].set_xlim(0.01, 100); ax[0].set_ylim(0, 102)
ax[0].set_xticks([0.01, 0.1, 1, 10, 100]); ax[0].set_xticklabels(['0.01', '0.1', '1', '10', '100'])
ax[0].set_xlabel('Top share of units (%)'); ax[0].set_ylabel('Share of fatal-crash rate (%)')
ax[0].set_title('(a) Concentration of fatal risk', fontsize=9.5)
# (b) fit to the observed history
bins = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 529)]
lab_b = ['1', '2', '3–4', '5–9', '10–19', '20–49', '50+']
Y, F = h.n.to_numpy(), h.fatal.to_numpy(); obs, imp = [], {1: [], 2: []}
for lo, hi in bins:
    sel = (Y >= lo) & (Y <= hi); obs.append(F[sel].sum() / Y[sel].sum())
    ys = np.arange(lo, hi + 1); pm = poisson.pmf(ys[:, None], T * al[None, :])
    for key, w in [(1, w1), (2, w2)]:
        imp[key].append(((pm * (ys[:, None] * ap[None, :])) @ w).sum() / ((pm * ys[:, None]) @ w).sum())
xx = np.arange(len(bins))
ax[1].plot(xx, np.array(imp[1]) * 100, '-', color=C1, lw=1.6, zorder=2)
ax[1].plot(xx, np.array(imp[2]) * 100, '--', color=C2, lw=1.6, zorder=3)
ax[1].plot(xx, np.array(obs) * 100, 'o', ms=5.5, mfc='white', mec=INK, mew=1.1, zorder=4)
ax[1].set_xticks(xx); ax[1].set_xticklabels(lab_b, rotation=45, ha='right', rotation_mode='anchor')
ax[1].set_xlabel('Injury crashes in 2019–2023'); ax[1].set_ylabel('Fatal share of injury crashes (%)')
ax[1].set_ylim(0, 5.2); ax[1].set_title('(b) Fit to the observed history', fontsize=9.5)
print('obs', np.round(np.array(obs) * 100, 2), 'd1', np.round(np.array(imp[1]) * 100, 2),
      'd2', np.round(np.array(imp[2]) * 100, 2))
# (c) fatal share given the rate
bands = [(0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, 1e9)]
blab = ['<0.03', '0.03–0.1', '0.1–0.3', '0.3–1', '1–3', '3+']
for off, key, w, c in [(-0.19, 1, w1, C1), (0.19, 2, w2, C2)]:
    mu, sd = [], []
    for lo, hi in bands:
        j = (al >= lo) & (al < hi); ww = w[j] * al[j]
        e1 = (ww * ap[j]).sum() / ww.sum(); e2 = (ww * ap[j] ** 2).sum() / ww.sum()
        mu.append(e1 * 100); sd.append(np.sqrt(max(e2 - e1 ** 2, 0)) * 100)
    mu, sd = np.array(mu), np.array(sd)
    ax[2].bar(np.arange(len(bands)) + off, mu, 0.36, color=c, edgecolor=INK, lw=0.6, alpha=0.9,
              yerr=[np.minimum(sd, mu), sd], error_kw=dict(ecolor=INK, elinewidth=0.9, capsize=2, capthick=0.9))
    print(key, 'mean', np.round(mu, 2), 'sd', np.round(sd, 2))
ax[2].set_xticks(np.arange(len(bands))); ax[2].set_xticklabels(blab, rotation=45, ha='right', rotation_mode='anchor', fontsize=7.5)
ax[2].set_xlabel('Injury-crash rate $\\lambda$ (per year)'); ax[2].set_ylabel('Fatal share $p$ (%)')
ax[2].set_ylim(0, 11.5); ax[2].set_title('(c) Fatal share given the rate', fontsize=9.5)
for a in ax:
    style(a)
handles = [Line2D([], [], color=C1, lw=1.6, label='$G_{\\min}$'),
           Line2D([], [], color=C2, lw=1.6, ls='--', label='$G_{\\max}$'),
           Line2D([], [], ls='', marker='o', ms=5.5, mfc='white', mec=INK, mew=1.1, label='Observed'),
           Line2D([], [], color=INK, lw=0.9, marker='_', ms=6, label='Mean $\\pm$ SD in (c)')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0),
           handlelength=2.2, columnspacing=1.6)
fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.2)
fig.savefig(f'{OUT}/fig2_two_worlds.pdf'); fig.savefig(f'{OUT}/fig2_two_worlds.png', dpi=260)
