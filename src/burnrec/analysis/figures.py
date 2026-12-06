"""
src/burnrec/analysis/figures.py
Remaining paper figures. Saves PNG + PDF (PDF for LaTeX). Local, no GEE.
  shap_beeswarm  : SHAP with DIRECTION (colour = predictor value) -- main
                   importance figure (magnitude + sign in one panel).
  deltaR2_bar    : nested delta-R2 per block (how much each theme adds).
  pred_vs_obs    : out-of-fold predicted vs observed (model-fit figure).
  shap_interaction_bar : top pairwise SHAP interactions (APPENDIX; shows the
                   strongest interactions are weak & aridity-related).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from burnrec.analysis.style import CB, PRIMARY, REF, ACCENT
 
PRETTY = {"dNBR": "Burn severity", "NDVI_pre": "Pre-fire NDVI", "pdsi_recovery": "PDSI recovery",
          "pdsi_establish": "PDSI establishment", "aridity_p_pet": "Aridity (P/PET)",
          "elevation": "Elevation", "slope": "Slope", "northness": "Northness",
          "eastness": "Eastness", "is_resprouter": "Resprouter", "origin_native": "Origin: native",
          "origin_agroforestry": "Origin: agroforestry", "dist_edge_m": "Dist. to fire edge",
          "log_fire_ha": "log Fire size"}
 
 
def _save(fig, out):
    fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)
 
 
def shap_beeswarm(rf, X, out, n_sub=2000, seed=0):
    import shap
    Xs = X.sample(min(n_sub, len(X)), random_state=seed)
    sv = shap.TreeExplainer(rf).shap_values(Xs)
    shap.summary_plot(sv, Xs.rename(columns=PRETTY), show=False, max_display=14,
                      color_bar_label="Predictor value")
    fig = plt.gcf(); fig.set_size_inches(6.5, 4.8)
    plt.xlabel("SHAP value (impact on predicted R80P)")
    _save(fig, out)
 
 
def deltaR2_bar(nested_df, out, full_r2=None):
    labels = ["+ " + b if i else b for i, b in enumerate(nested_df["+block"])]
    fig, a = plt.subplots(figsize=(6.2, 4))
    a.bar(range(len(labels)), nested_df["dR2"], color=PRIMARY, edgecolor="white")
    a.axhline(0, color="#444", lw=.7)
    a.set_xticks(range(len(labels))); a.set_xticklabels(labels, rotation=25, ha="right")
    a.set_ylabel(r"$\Delta R^2$ added (LOFO)")
    for i, v in enumerate(nested_df["dR2"]):
        a.text(i, max(v, 0) + 0.004, f"{v:+.3f}", ha="center", fontsize=7.5)
    if full_r2 is not None:
        a.text(0.98, 0.95, f"full-model LOFO $R^2$ = {full_r2:.2f}",
               transform=a.transAxes, ha="right", fontsize=9)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    _save(fig, out)
 
 
def pred_vs_obs(y, oof, out, r2=None):
    from sklearn.metrics import r2_score
    r2 = r2_score(y, oof) if r2 is None else r2
    fig, a = plt.subplots(figsize=(4.6, 4.6))
    a.scatter(y, oof, s=4, alpha=.15, color=PRIMARY, lw=0)
    lim = [min(np.min(y), np.min(oof)), max(np.max(y), np.max(oof))]
    a.plot(lim, lim, color=REF, lw=1.2, ls="--")
    a.set_xlabel("Observed R80P (NDVI)"); a.set_ylabel("Predicted R80P (out-of-fold)")
    a.text(0.05, 0.92, f"LOFO $R^2$ = {r2:.2f}", transform=a.transAxes, fontsize=10)
    a.set_aspect("equal")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    _save(fig, out)
 
 
def shap_interaction_bar(rf, X, out, n_sub=300, top=10, seed=0):
    import shap
    Xs = X.sample(min(n_sub, len(X)), random_state=seed)
    svi = shap.TreeExplainer(rf).shap_interaction_values(Xs)
    names = [PRETTY.get(c, c) for c in X.columns]; F = len(names)
    inter = np.abs(svi).mean(0); np.fill_diagonal(inter, 0)
    pairs = sorted([(names[i], names[j], inter[i, j])
                    for i in range(F) for j in range(i + 1, F)], key=lambda x: -x[2])[:top]
    lab = [f"{a} \u00d7 {b}" for a, b, _ in pairs][::-1]
    val = [v for *_, v in pairs][::-1]
    fig, a = plt.subplots(figsize=(5.5, 4))
    a.barh(lab, val, color=ACCENT); a.set_xlabel("Mean |SHAP interaction|")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    _save(fig, out)
    return pd.DataFrame(pairs, columns=["feat_a", "feat_b", "mean_abs_interaction"])
 
 
#def metric_schematic(d, out):
#    """Data-anchored schematic of the recovery metrics (Vpre/Vpost/Vrec/R80P/RRI).
#    Idealized trajectory shape; levels = real mean NDVI_pre/post/rec."""
#    import numpy as np, matplotlib.pyplot as plt
#    Vpre, Vpost, Vrec = d.NDVI_pre.mean(), d.NDVI_post.mean(), d.NDVI_rec.mean()
#    R80 = 0.8 * Vpre
#    xs = np.array([-1, 0, 1, 2, 3, 4, 5])
#    traj = np.array([Vpre, Vpre, Vpost, Vpost + 0.45 * (Vrec - Vpost), Vrec - 0.05, Vrec, Vrec + 0.02])
#    xx = np.linspace(-1, 5, 200); yy = np.interp(xx, xs, traj)
#    fig, ax = plt.subplots(figsize=(7.2, 4.3))
#    ax.plot(xx, yy, color="#333", lw=2, zorder=5)
#    ax.scatter([-1, 1], [Vpre, Vpost], color="#333", zorder=6, s=30)
#    ax.axvspan(3, 5, color="#55A868", alpha=.12, zorder=1)
#    ax.text(4, Vrec + 0.07, "recovery window\n(yr 3\u20135)", ha="center", va="bottom",
#            fontsize=8, color="#2f6b45")
#    for yv, lab, col in [(Vpre, "$V_{pre}$", "#4C72B0"),
#                         (R80, "$0.8\\,V_{pre}$ (R80P=1)", "#C44E52"),
#                         (Vpost, "$V_{post}$", "#8172B3")]:
#        ax.axhline(yv, ls=":", color=col, lw=1.4, zorder=2)
#        ax.text(5.1, yv, lab, va="center", fontsize=8.5, color=col)
#    ax.scatter([4], [Vrec], color="#55A868", s=45, zorder=7, edgecolor="white")
#    ax.annotate("$V_{rec}$", (4, Vrec), (2.2, Vrec + 0.11), fontsize=9, color="#2f6b45",
#                arrowprops=dict(arrowstyle="->", color="#2f6b45"))
#    ax.annotate("", (0.2, Vpost), (0.2, Vpre), arrowprops=dict(arrowstyle="<->", color="#666"))
#    ax.text(0.02, (Vpre + Vpost) / 2, "RRI", ha="right", va="center", fontsize=8, color="#555")
#    ax.axvline(0, color="#aaa", ls="--", lw=1)
#    ax.text(0, Vpre + 0.02, "fire", ha="center", fontsize=8, color="#888")
#    ax.set_xlabel("Years relative to fire"); ax.set_ylabel("NDVI")
#    ax.set_xlim(-1.3, 6.9); ax.set_ylim(Vpost - 0.05, Vpre + 0.2)
#    ax.set_xticks(xs); ax.set_xticklabels(["pre", "0", "1", "2", "3", "4", "5"])
#    for s in ("top", "right"):
#        ax.spines[s].set_visible(False)
#    _save(fig, out)



def metric_schematic(d, out):
    """Publication-style schematic of NDVI recovery metrics.

    Vpre  = mean pre-fire NDVI
    Vpost = mean post-fire NDVI
    Vrec  = mean NDVI during post-fire years 3-5

    R80P  = 0.8 * Vpre threshold.
    RRI   = relative recovery: the recovered portion relative to
            the total fire-induced loss.

    The trajectory is schematic and is not intended to represent
    individual observations.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # ------------------------------------------------------------------
    # DATA-ANCHORED LEVELS
    # ------------------------------------------------------------------
    Vpre = float(d.NDVI_pre.mean())
    Vpost = float(d.NDVI_post.mean())
    Vrec = float(d.NDVI_rec.mean())

    R80 = 0.8 * Vpre

    # ------------------------------------------------------------------
    # SCHEMATIC TRAJECTORY
    # ------------------------------------------------------------------
    knots_x = np.array([-1, 0, 1, 2, 3, 4, 5], dtype=float)

    # years 3-5 symmetric around Vrec, so their mean is exactly Vrec
    dw = min(0.2 * (Vrec - Vpost), 0.6 * max(Vpre - Vrec, 0.0))
    knots_y = np.array([
        Vpre,
        Vpre,
        Vpost,
        Vpost + 0.5 * (Vrec - dw - Vpost),
        Vrec - dw,
        Vrec,
        Vrec + dw,
    ])

    xx = np.linspace(-1, 5, 800)
    yy = np.interp(xx, knots_x, knots_y)

    # ------------------------------------------------------------------
    # R80P CROSSING
    # ------------------------------------------------------------------
    recovery_mask = xx >= 1
    xr = xx[recovery_mask]
    yr = yy[recovery_mask]

    r80_reached = R80 > Vpost and R80 <= yr.max()

    if r80_reached:
        x_r80 = float(np.interp(R80, yr, xr))
    else:
        x_r80 = None

    # ------------------------------------------------------------------
    # FIGURE
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.4, 4.7))

    # ------------------------------------------------------------------
    # RECOVERY WINDOW
    # ------------------------------------------------------------------
    ax.axvspan(
        3,
        5,
        color=CB["green"],
        alpha=0.075,
        zorder=0,
    )

    # ------------------------------------------------------------------
    # MAIN TRAJECTORY
    # ------------------------------------------------------------------
    ax.plot(
        xx,
        yy,
        color="#333333",
        lw=2.4,
        solid_capstyle="round",
        zorder=5,
    )

    ax.scatter(
    -1,
    Vpre,
    s=48,
    color=CB["blue"],
    edgecolor="white",
    linewidth=1.0,
    zorder=10,
    )
    ax.scatter(1, Vpost, s=48, color=CB["purple"], edgecolor="white", linewidth=1.0,
               zorder=10)                                  # V_post: first post-fire season
    ax.scatter([3, 5], [Vrec - dw, Vrec + dw], s=30, facecolor="white",
               edgecolor=CB["green"], linewidth=1.2, zorder=10)   # years averaged into V_rec

    # ------------------------------------------------------------------
    # REFERENCE LEVELS
    # ------------------------------------------------------------------
    line_end = 0.84

    for y, color, lw in [
        (Vpre, CB["blue"], 1.0),
        (Vpost, CB["purple"], 1.0),
        (Vrec, CB["green"], 1.0),
        (R80, CB["vermil"], 0.95),
    ]:
        ax.axhline(
            y,
            xmin=0,
            xmax=line_end,
            color=color,
            lw=lw,
            ls=(0, (2, 3)),
            zorder=1,
        )

    # ------------------------------------------------------------------
    # RIGHT-SIDE LEVEL LABELS
    # ------------------------------------------------------------------
    label_x = 5.18

    for y, label, color, size in [
        (Vpre,  r"$V_{pre}$",       CB["blue"], 9.5),
        (R80,   r"$0.8\,V_{pre}$", CB["vermil"], 8.8),
        (Vrec,  r"$V_{rec}$",       CB["green"], 9.5),
        (Vpost, r"$V_{post}$",      CB["purple"], 9.5),
    ]:
        ax.text(
            label_x,
            y,
            label,
            color=color,
            fontsize=size,
            ha="left",
            va="center",
            zorder=10,
        )

    # ------------------------------------------------------------------
    # FIRE MARKER
    # ------------------------------------------------------------------
    ax.axvline(
        0,
        color="#777777",
        ls="--",
        lw=1.35,
        zorder=2,
    )

    ax.text(
        0,
        Vpre + 0.012,
        "Fire",
        color="#555555",
        fontsize=8.2,
        fontweight="medium",
        ha="center",
        va="bottom",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            pad=1.5,
            alpha=0.94,
        ),
        zorder=12,
    )

    # ------------------------------------------------------------------
    # RRI COMPONENT 1: TOTAL LOSS
    #
    # The loss bracket is anchored directly at the fire transition.
    # ------------------------------------------------------------------
    loss_x = 0.0
    loss_label_y = Vpost + 0.62 * (Vpre - Vpost)

    ax.annotate(
        "",
        xy=(loss_x, Vpre),
        xytext=(loss_x, Vpost),
        arrowprops=dict(
            arrowstyle="<->",
            color="#888888",
            lw=1.15,
        ),
        zorder=8,
    )

    ax.text(
        loss_x - 0.16,
        loss_label_y,
        "loss",
        fontsize=7.5,
        color="#777777",
        ha="right",
        va="center",
        zorder=10,
    )

    # ------------------------------------------------------------------
    # RRI COMPONENT 2: RECOVERED PORTION
    #
    # This bracket is exactly aligned with the Vrec point.
    # ------------------------------------------------------------------
    recovery_x = 4.0

    ax.annotate(
        "",
        xy=(recovery_x, Vrec),
        xytext=(recovery_x, Vpost),
        arrowprops=dict(
            arrowstyle="<->",
            color=CB["green"],
            lw=1.5,
        ),
        zorder=8,
    )

    ax.text(
        recovery_x + 0.14,
        (Vpost + Vrec) / 2,
        "recovered",
        fontsize=7.5,
        color=CB["green"],
        ha="left",
        va="center",
        zorder=10,
    )

    # ------------------------------------------------------------------
    # RRI GROUPING
    #
    # This is the key visual association:
    #
    #       loss bracket             recovery bracket
    #            │                         │
    #            └────────── RRI ──────────┘
    #
    # The grouping line explicitly tells the reader that RRI describes
    # the relationship between the total loss and recovered portion.
    # ------------------------------------------------------------------
    rri_x = 2.0

    # Put the grouping below Vpost but above the bottom labels.
    rri_line_y = Vpost - 0.012

    # Horizontal grouping line.
    ax.plot(
        [loss_x, recovery_x],
        [rri_line_y, rri_line_y],
        color="#777777",
        lw=0.9,
        zorder=4,
    )

    # Short vertical connectors from the two RRI components.
    ax.plot(
        [loss_x, loss_x],
        [Vpost - 0.004, rri_line_y],
        color="#777777",
        lw=0.9,
        zorder=4,
    )

    ax.plot(
        [recovery_x, recovery_x],
        [Vpost - 0.004, rri_line_y],
        color="#777777",
        lw=0.9,
        zorder=4,
    )

    # RRI label sits directly on the grouping line.
    ax.text(
        rri_x,
        rri_line_y,
        "relative recovery ",
        fontsize=9.2,
        color="#444444",
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            pad=2.0,
            alpha=0.96,
        ),
        zorder=11,
    )

    #ax.text(
    #    rri_x,
    #    rri_line_y - 0.026,
    #    "relative recovery",
    #    fontsize=7.1,
    #    color="#777777",
    #    ha="center",
    #    va="top",
    #    zorder=10,
    #)

    # ------------------------------------------------------------------
    # R80P
    # ------------------------------------------------------------------
    if r80_reached:
        ax.scatter(
            x_r80,
            R80,
            s=42,
            color=CB["vermil"],
            edgecolor="white",
            linewidth=1.0,
            zorder=10,
        )

        #ax.annotate(
        #    "R80P",
        #    xy=(x_r80, R80),
        #    xytext=(x_r80 + 0.14, R80 + 0.016),
        #    fontsize=8,
        #    color=CB["vermil"],
        #    ha="left",
        #    va="bottom",
        #    bbox=dict(
        #        facecolor="white",
        #        edgecolor="none",
        #        pad=1.3,
        #        alpha=0.94,
        #    ),
        #    arrowprops=dict(
        #        arrowstyle="-",
        #        color=CB["vermil"],
        #        lw=0.8,
        #    ),
        #    zorder=12,
        #)

    # ------------------------------------------------------------------
    # Vrec POINT
    # ------------------------------------------------------------------
    ax.scatter(
        recovery_x,
        Vrec,
        s=48,
        color=CB["green"],
        edgecolor="white",
        linewidth=1.0,
        zorder=10,
    )

    ax.text(
        recovery_x + 0.13,
        Vrec - 0.012,
        "mean, yr 3–5",
        fontsize=6.9,
        color=CB["green"],
        ha="left",
        va="top",
        zorder=10,
    )

    # ------------------------------------------------------------------
    # RECOVERY WINDOW
    #
    # Visually separated from RRI. This tells the reader WHEN Vrec
    # is calculated, not what RRI means.
    # ------------------------------------------------------------------
    window_y = ax.get_ylim()[1] - 0.035

    ax.text(
        4.0,
        window_y,
        "recovery window",
        fontsize=7.5,
        color=CB["green"],
        fontweight="medium",
        ha="center",
        va="bottom",
        zorder=10,
    )

    #ax.text(
    #    4.0,
    #    window_y - 0.022,
    #    "years 3–5",
    #    fontsize=6.8,
    #    color="#6a8f74",
    #    ha="center",
    #    va="top",
    #    zorder=10,
    #)

    # ------------------------------------------------------------------
    # AXES
    # ------------------------------------------------------------------
    ax.set_xlabel(
        "Years relative to fire",
        fontsize=9,
        labelpad=7,
    )

    ax.set_ylabel(
        "NDVI",
        fontsize=9,
        labelpad=7,
    )

    ax.set_xlim(-1.25, 6.35)

    ax.set_ylim(
        Vpost - 0.080,
        max(Vpre + 0.095, R80 + 0.065),
    )

    ax.set_xticks([-1, 0, 1, 2, 3, 4, 5])

    ax.set_xticklabels([
        "−1",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
    ])

    ax.tick_params(
        axis="both",
        labelsize=8,
        length=3,
    )

    # ------------------------------------------------------------------
    # PUBLICATION STYLING
    # ------------------------------------------------------------------
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#777777")

    ax.grid(
        axis="y",
        color="#E2E2E2",
        lw=0.45,
        alpha=0.45,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    _save(fig, out)










