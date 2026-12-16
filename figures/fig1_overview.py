"""Figure 1 (v2): overview of the analysis.

Layout follows the accepted overview figure of the earlier traffic paper (framed panels, a real-data mesh
window, small schematic plots, black text, Times New Roman).
  (a) real data: a 7 km x 7 km window of 500-m meshes with 2019-2023 injury and fatal crashes, and the
      national history table n_yf; the latent-rate model that generates the history.
  (b) current performance A and the best history-based capture B (Proposition 1 and the bound on B - A).
  (c) ceiling C over the distributions that fit the history (profile-likelihood set W_q).
  (d) history length needed to tell the extreme distributions apart (expected likelihood-ratio statistic).
Panels (b)-(d) are schematic and carry no result values.
Run from the manuscript root: python figures/src/fig1_overview_v2.py
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
                     'mathtext.bf': 'Times New Roman:bold', 'mathtext.cal': 'STIXNonUnicode:italic',
                     'pdf.fonttype': 42})
SRC = 'data_root/jp_mesh/'
INK, FRAME, LINE = '#222222', '#8A8A8A', '#9A9A9A'
C1, C2, C_FAT, C_SEL = '#2b6cb0', '#c0392b', '#EE6677', '#C6D7EA'
FS, FSS, FT = 8.0, 7.3, 9.0
WIN = (606 * 14, 1561 * 14, 14)      # (iy0, ix0, size) of the example window, as in the earlier paper


def arrow(ax, x0, y0, x1, y1, lw=1.0, c=INK, ms=9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, lw=lw, color=c,
                                 shrinkA=0, shrinkB=0, zorder=6))


def panel(ax, x, y, w, h, letter, title):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=FRAME, lw=0.9, zorder=1))
    ax.text(x + 0.07, y + h - 0.07, f'({letter}) {title}', fontsize=FT, fontweight='bold', color=INK, va='top')


def small_axes(fig, W, H, x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    for sp in ['top', 'right']:
        a.spines[sp].set_visible(False)
    for sp in ['left', 'bottom']:
        a.spines[sp].set_linewidth(0.7)
    a.set_xticks([]); a.set_yticks([]); a.patch.set_alpha(0)
    return a


def load():
    cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet')
    ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
    key = ms.set_index(['iy', 'ix']).index
    h = cm[cm.year.isin(range(2019, 2024))].groupby(['iy', 'ix'])[['n', 'fatal']].sum().reindex(key, fill_value=0)
    return h.reset_index()


def main():
    W, H = 6.3, 3.97
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()
    h = load()
    L, R, gap = 0.03, W - 0.03, 0.24
    ha_ = 1.60
    ya = H - 0.03 - ha_
    yb, hb = 0.03, ya - gap - 0.03
    panel(ax, L, ya, R - L, ha_, 'a', 'Crash history and the latent-rate model')
    cwid = (R - L - 2 * 0.10) / 3
    xs = [L, L + cwid + 0.10, L + 2 * (cwid + 0.10)]
    panel(ax, xs[0], yb, cwid, hb, 'b', 'Current and best capture')
    panel(ax, xs[1], yb, cwid, hb, 'c', 'Range of the ceiling')
    panel(ax, xs[2], yb, cwid, hb, 'd', 'History length needed')

    # ---------------- (a) ----------------
    top = ya + ha_ - 0.26
    iy0, ix0, s = WIN
    w = h[(h.iy >= iy0) & (h.iy < iy0 + s) & (h.ix >= ix0) & (h.ix < ix0 + s)]
    g = 1.12; gx = L + 0.12; gy = top - g - 0.02
    wa = fig.add_axes([gx / W, gy / H, g / W, g / H]); wa.set_xlim(0, s); wa.set_ylim(0, s); wa.set_aspect('equal')
    wa.set_xticks([]); wa.set_yticks([])
    for sp in wa.spines.values():
        sp.set_color(INK); sp.set_linewidth(0.8)
    cmap = mpl.colormaps['Greys']
    for yy, xx, n, f in zip(w.iy - iy0, w.ix - ix0, w.n, w.fatal):
        fc = 'white' if n == 0 else cmap(0.18 + 0.62 * min(np.log1p(n) / np.log1p(30), 1))
        wa.add_patch(Rectangle((xx, yy), 1, 1, fc=fc, ec='#C8C8C8', lw=0.3))
        if f > 0:
            wa.add_patch(plt.Circle((xx + 0.5, yy + 0.5), 0.33, fc=C_FAT, ec=INK, lw=0.5, zorder=4))
    ax.text(gx + g / 2, gy - 0.05, '500-m meshes, 2019–2023', fontsize=FSS, color=INK, ha='center', va='top')
    # legend of the window
    lx = gx + g + 0.08
    for j, (v, t) in enumerate([(1, '1'), (5, '5'), (30, '30+')]):
        c = cmap(0.18 + 0.62 * min(np.log1p(v) / np.log1p(30), 1))
        ax.add_patch(Rectangle((lx, top - 0.42 - j * 0.15), 0.10, 0.10, fc=c, ec='#C8C8C8', lw=0.3))
        ax.text(lx + 0.14, top - 0.37 - j * 0.15, t, fontsize=FSS, color=INK, va='center')
    ax.text(lx, top - 0.02, 'injury\ncrashes $Y_i$', fontsize=FSS, color=INK, va='top', linespacing=1.0)
    ax.add_patch(plt.Circle((lx + 0.05, top - 0.95), 0.05, fc=C_FAT, ec=INK, lw=0.5))
    ax.text(lx + 0.14, top - 0.95, 'fatal crash\n($F_i>0$)', fontsize=FSS, color=INK, va='center', linespacing=1.0)

    # history table n_yf (all 1,044,435 meshes)
    ymax, fmax = 8, 2
    Y, F = h.n.to_numpy(), h.fatal.to_numpy()
    tab = np.zeros((fmax + 1, ymax + 1))
    for yv in range(ymax + 1):
        sel = (Y >= yv) if yv == ymax else (Y == yv)
        for fv in range(fmax + 1):
            tab[fv, yv] = ((F >= fv) if fv == fmax else (F == fv))[sel].sum()
    tx = lx + 1.20
    arrow(ax, lx + 0.66, gy + g / 2, tx - 0.34, gy + g / 2)
    ax.text((lx + 0.66 + tx - 0.34) / 2, gy + g / 2 + 0.05, 'count', fontsize=FSS, color=INK, ha='center',
            va='bottom', style='italic')
    tw, th = 1.40, 0.62
    ty = gy + 0.36
    ta = fig.add_axes([tx / W, ty / H, tw / W, th / H])
    share = np.where(tab > 0, np.log10(np.maximum(tab, 1) / len(Y)), np.nan)
    ta.imshow(share, origin='lower', aspect='auto', cmap='Blues', vmin=-7, vmax=0, extent=(-0.5, ymax + 0.5, -0.5,
                                                                                         fmax + 0.5))
    for fv in range(fmax + 1):
        for yv in range(ymax + 1):
            if tab[fv, yv] == 0:
                ta.add_patch(Rectangle((yv - 0.5, fv - 0.5), 1, 1, fc='white', ec='none'))
    ta.set_xticks(range(ymax + 1)); ta.set_xticklabels([str(v) for v in range(ymax)] + [f'{ymax}+'], fontsize=6.6)
    ta.set_yticks(range(fmax + 1)); ta.set_yticklabels(['0', '1', '2+'], fontsize=6.6)
    ta.tick_params(length=1.5, width=0.5, pad=1.5)
    for sp in ta.spines.values():
        sp.set_linewidth(0.6)
    ta.set_xlabel('injury crashes $y$', fontsize=FSS, labelpad=1.5)
    ta.set_ylabel('fatal $f$', fontsize=FSS, labelpad=1.5)
    ax.text(tx + tw / 2, ty + th + 0.06, 'History table $n_{yf}$ (all meshes)', fontsize=FS, color=INK,
            ha='center', va='bottom', fontweight='bold')
    ax.text(tx + tw / 2, gy - 0.05, 'darker: more meshes (log scale)', fontsize=FSS, color=INK, ha='center',
            va='top')

    # latent-rate model
    mx = tx + tw + 0.62
    arrow(ax, mx - 0.06, gy + g / 2, tx + tw + 0.08, gy + g / 2)
    ax.text((mx - 0.06 + tx + tw + 0.08) / 2, gy + g / 2 + 0.05, 'generates', fontsize=FSS, color=INK, ha='center',
            va='bottom', style='italic')
    ax.text(mx, top - 0.02, 'Latent-rate model', fontsize=FS, color=INK, fontweight='bold', va='top')
    eqs = [r'$(\lambda_i, p_i) \sim G$', r'$Y_i \sim \mathrm{Poisson}(T\lambda_i)$',
           r'$F_i \mid Y_i \sim \mathrm{Binomial}(Y_i, p_i)$', r'$Z_i \sim \mathrm{Poisson}(\lambda_i p_i)$']
    for j, t in enumerate(eqs):
        ax.text(mx, top - 0.30 - j * 0.20, t, fontsize=FS, color=INK, va='center')
    ax.text(mx, top - 1.05, '$Z_i$: fatal crashes in the next year\n$G$: unknown, no shape assumed',
            fontsize=FSS, color=INK, va='top', linespacing=1.15)

    # ---------------- (b) current A and best B ----------------
    def number_line(x0, x1, y, marks, bracket=None, range_=None):
        ax.plot([x0, x1], [y, y], color=INK, lw=0.8, zorder=3, solid_capstyle='butt')
        for xv in [x0, x1]:
            ax.plot([xv, xv], [y - 0.03, y + 0.03], color=INK, lw=0.8)
        ax.text(x0, y - 0.06, '0', fontsize=FSS, ha='center', va='top', color=INK)
        ax.text(x1, y - 0.06, '100%', fontsize=FSS, ha='center', va='top', color=INK)
        if range_ is not None:
            ra, rb, c = range_
            ax.add_patch(Rectangle((ra, y - 0.045), rb - ra, 0.09, fc=c, ec='none', alpha=0.35, zorder=2))
        for xv, lab, c in marks:
            ax.plot(xv, y, 'o', ms=4.2, color=c, mec=INK, mew=0.5, zorder=5)
            ax.text(xv, y + 0.07, lab, fontsize=FS, ha='center', va='bottom', color=INK)
        if bracket is not None:
            ba, bb, lab = bracket
            yy = y - 0.15
            ax.plot([ba, ba, bb, bb], [yy + 0.04, yy, yy, yy + 0.04], color=INK, lw=0.7)
            ax.text((ba + bb) / 2, yy - 0.04, lab, fontsize=FSS, ha='center', va='top', color=INK)

    x0 = xs[0]; top = yb + hb - 0.30
    ax.text(x0 + 0.10, top - 0.02, 'Robbins-type identity', fontsize=FS, fontweight='bold', va='top')
    cs = 0.15; gx0 = x0 + 0.24; gy0 = top - 0.27 - 3 * cs
    for fv in range(3):
        for yv in range(5):
            fc = C_SEL if (yv, fv) == (2, 0) else ('#F6CDD3' if (yv, fv) == (3, 1) else 'white')
            ax.add_patch(Rectangle((gx0 + yv * cs, gy0 + fv * cs), cs, cs, fc=fc, ec='#B0B0B0', lw=0.5, zorder=3))
    ax.add_patch(FancyArrowPatch((gx0 + 3.5 * cs, gy0 + 1.5 * cs), (gx0 + 2.5 * cs, gy0 + 0.5 * cs),
                                 connectionstyle='arc3,rad=-0.5', arrowstyle='-|>', mutation_scale=6, lw=0.8,
                                 color=INK, zorder=6, shrinkA=2, shrinkB=2))
    ax.text(gx0 + 2.5 * cs, gy0 - 0.04, '$y$', fontsize=FSS, ha='center', va='top')
    ax.text(gx0 - 0.04, gy0 + 1.5 * cs, '$f$', fontsize=FSS, ha='right', va='center')
    ex = gx0 + 5 * cs + 0.10
    ax.text(ex, gy0 + 1.5 * cs, r'$\mu_{yf} = \dfrac{(f+1)\,P_{y+1,f+1}}{T}$', fontsize=FS, va='center')
    # rules
    ry = gy0 - 0.23
    ax.text(x0 + 0.10, ry, 'current rule $s(y)$: top $k$ by $y$', fontsize=FSS, va='center')
    ax.text(x0 + 0.10, ry - 0.16, 'best rule: top $k$ by $\\mu_{yf}/P_{yf}$', fontsize=FSS, va='center')
    nl0, nl1 = x0 + 0.20, x0 + cwid - 0.20
    nly = yb + 0.36
    pa, pb = nl0 + 0.62 * (nl1 - nl0), nl0 + 0.72 * (nl1 - nl0)
    number_line(nl0, nl1, nly, [(pa, '$\\widehat{A}$', C_SEL), (pb, '$B$', '#7FA3CC')],
                bracket=(pa, pb, '$B-A$: upper bound over $\\mathcal{W}_q$'))

    # ---------------- (c) ceiling over fitting distributions ----------------
    x0 = xs[1]
    rng = np.random.default_rng(3)
    lam = np.exp(rng.uniform(np.log(0.02), np.log(3), 16))
    p1 = np.full_like(lam, 0.04) + rng.normal(0, 0.004, len(lam))          # fatal share spread evenly
    p2 = np.where(rng.random(len(lam)) < 0.3, 0.12, 0.01)                   # a few units with a high share
    wts = rng.uniform(0.3, 1.0, len(lam))
    pw, ph = 0.70, 0.62
    for j, (pp, c, lab) in enumerate([(p1, C1, '$G_{\\min}$'), (p2, C2, '$G_{\\max}$')]):
        px = x0 + 0.24 + j * (pw + 0.22); py = top - ph - 0.05
        a = small_axes(fig, W, H, px, py, pw, ph)
        a.scatter(np.log(lam), pp, s=14 * wts, color=c, alpha=0.85, lw=0)
        a.set_xlim(np.log(0.015), np.log(4)); a.set_ylim(-0.005, 0.15)
        a.set_xlabel('rate $\\lambda$', fontsize=FSS, labelpad=1); a.set_ylabel('share $p$', fontsize=FSS, labelpad=1)
        ax.text(px + pw / 2, py + ph + 0.04, lab, fontsize=FS, color=c, ha='center', va='bottom', fontweight='bold')
    fy = top - 0.92
    ax.text(x0 + cwid / 2, fy, 'both in $\\mathcal{W}_q$: they fit $n_{yf}$ equally well', fontsize=FSS,
            ha='center', va='center')
    ax.text(x0 + cwid / 2, fy - 0.16, 'ceiling $C$: top $k$ by $r = \\lambda p$', fontsize=FSS, ha='center',
            va='center')
    nl0, nl1 = x0 + 0.20, x0 + cwid - 0.20
    pa, c1, c2 = nl0 + 0.62 * (nl1 - nl0), nl0 + 0.70 * (nl1 - nl0), nl0 + 0.86 * (nl1 - nl0)
    number_line(nl0, nl1, nly, [(pa, '$A$', C_SEL), (c1, '$C$', C1), (c2, '$C$', C2)],
                bracket=(c1, c2, 'range of $C$ and $C-A$'), range_=(c1, c2, '#BBBBBB'))

    # ---------------- (d) data needed ----------------
    x0 = xs[2]
    bx, bw, bh = x0 + 0.36, cwid - 0.52, 0.90
    by = yb + 0.40
    a = small_axes(fig, W, H, bx, by, bw, bh)
    Tp = np.array([5, 10, 20])
    # schematic heights that follow the pattern of the results: near q at T' = 5, far above at 10 and 20
    v1, v2 = [1.15, 5.2, 7.0], [1.7, 4.2, 6.5]
    for j in range(3):
        a.bar(j - 0.17, v1[j], 0.30, color=C1, edgecolor=INK, lw=0.5)
        a.bar(j + 0.17, v2[j], 0.30, color=C2, edgecolor=INK, lw=0.5)
    a.axhline(1.4, color=INK, lw=0.8, ls='--')
    a.set_xlim(-0.6, 2.6); a.set_ylim(0, 7.6)
    a.set_xticks(range(3)); a.set_xticklabels([f"$T'={t}$" for t in Tp], fontsize=FSS)
    a.tick_params(axis='x', length=0, pad=2)
    a.set_ylabel('LR statistic', fontsize=FSS, labelpad=1)
    a.text(-0.55, 1.6, '$q = 3.84$', fontsize=FSS, va='bottom')
    ax.text(x0 + 0.10, top - 0.02, 'expected history of $T\'$ years', fontsize=FSS, va='top')
    ax.text(x0 + 0.10, top - 0.19, 'under $\\widehat{G}$, compared with $G_{\\min}$, $G_{\\max}$', fontsize=FSS, va='top')
    ax.text(x0 + cwid / 2, yb + 0.12, 'above $q$: the history excludes it', fontsize=FSS, ha='center',
            va='center')
    for j, (c, t) in enumerate([(C1, '$G_{\\min}$'), (C2, '$G_{\\max}$')]):
        ax.add_patch(Rectangle((bx + 0.08 + j * 0.42, by + bh - 0.10), 0.08, 0.08, fc=c, ec=INK, lw=0.4))
        ax.text(bx + 0.19 + j * 0.42, by + bh - 0.06, t, fontsize=FSS, va='center')

    # arrows from (a) to (b)-(d)
    for x in xs:
        arrow(ax, x + cwid / 2, ya, x + cwid / 2, yb + hb, lw=1.4, ms=11)
    fig.savefig('figures/fig1_overview.pdf'); fig.savefig('figures/fig1_overview.png', dpi=260)


if __name__ == '__main__':
    main()
