"""Figure 1: overview of the analysis (concept flow, no results)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "stix", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis('off')
def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 2.6, title, ha='center', va='top', fontsize=9.5, weight='bold')
    ax.text(x + w / 2, y + h - 7.6, body, ha='center', va='top', fontsize=8.2, linespacing=1.35)
def arr(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=11, lw=1.1, color='0.25'))
box(1, 12, 20, 22, 'Crash history', 'Injury count $Y_i$\nFatal count $F_i$\nover $T$ years\nfor $N$ units', '#f2f2f2', '0.4')
box(26, 12, 21, 22, 'Latent-rate model', 'Rate $\\lambda_i$, fatal share $p_i$\n$(\\lambda_i,p_i)\\sim G$\n$Y\\sim$ Poisson\n$F\\mid Y\\sim$ Binomial', '#f2f2f2', '0.4')
box(52, 30, 46, 12.5, '(1) Current $A$ and best history-based $B$', 'Robbins-type identity: both are functionals of the\nhistory distribution $\\rightarrow$ estimate of $A$, bound on $B-A$', '#e3edf7', '#2b6cb0')
box(52, 15.5, 46, 12.5, '(2) Ceiling $C$ and potential $C-A$', 'NPMLE of $G$ and profile-likelihood set\n$\\rightarrow$ ranges of $C$, $C-A$ and $C-B$ over well-fitting $G$', '#f9e4e1', '#c0392b')
box(52, 1, 46, 12.5, '(3) Data to tell distributions apart', 'Expected LR statistic between the two\nextreme distributions for longer histories', '#eeeeee', '0.35')
arr(21.8, 23, 25.2, 23)
for y in [36.2, 21.7, 7.2]: arr(47.8, 23, 51.2, y)
fig.savefig('figures/fig1_overview.pdf', bbox_inches='tight'); fig.savefig('figures/fig1_overview.png', dpi=200, bbox_inches='tight')
