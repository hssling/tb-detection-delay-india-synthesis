# -*- coding: utf-8 -*-
"""Regenerate all five article figures from the saved analysis outputs (13 studies,
pooled total delay 51.4 days).
Outputs 300-DPI PNG + LZW TIFF: Figure_1_R5_PRISMA, Figure_2_R5_Bayesian,
Figure_3_R5_PCA, Figure_4_R5_DAG, Figure_5_R5_state."""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from r5_dataset import load, LABEL_YEAR

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "figure.dpi": 300})
NAVY = "#13294B"; ACCENT = "#1f78b4"; RED = "#c0392b"; GREEN = "#27ae60"; GREY = "#7f8c8d"
NSP = 28
COLORS = {"patient": "#2980b9", "diagnostic": "#16a085", "treatment": "#8e44ad", "total": "#c0392b"}

df = load()
bayes = pd.read_csv("r5_bayesian.csv").set_index("delay_type")
draws = pd.read_csv("r5_bayesian_draws.csv")


def save(fig, stem):
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    try:
        fig.savefig(stem + ".tif", dpi=300, bbox_inches="tight",
                    pil_kwargs={"compression": "tiff_lzw"})
    except Exception as e:
        print("  (tif skipped:", e, ")")
    plt.close(fig); print("wrote", stem)


# ---------------- Figure 1: PRISMA ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.6, 9.2)); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 16)
    def box(x, y, w, h, text, fc="#eef3f8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                    fc=fc, ec=NAVY, lw=1.2))
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=8.0)
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                    mutation_scale=13, color=NAVY, lw=1.2))
    # main column centred on x=3.5 (width 5, x=1..6); side boxes at x=6.6 (width 3.2)
    box(1.0, 14.2, 5.0, 1.4, "Records identified through database\nsearching (PubMed, Europe PMC,\nCochrane Library, medRxiv)\nn = 18,234", "#dce7f2")
    box(1.0, 11.7, 5.0, 1.2, "Records after de-duplication,\nscreened at title/abstract\nn = 18,234")
    box(6.5, 11.2, 3.2, 2.2, "Excluded at title/abstract\n(n = 17,831):\n• Not TB-relevant 12,568\n• Outside India 4,590\n• No delay outcome 673", "#f7ecec")
    box(1.0, 9.2, 5.0, 1.2, "Reports assessed for eligibility\n(full text / abstract)\nn = 403")
    box(6.5, 8.7, 3.2, 2.0, "Excluded after assessment\n(n = 390):\n• No extractable continuous\n  delay metric; reviews;\n  duplicate cohorts", "#f7ecec")
    box(1.0, 6.4, 5.0, 1.5, "Studies included in synthesis\nn = 13 studies (23 study-by-\ninterval observations)\n6 full-text · 7 abstract-verified", "#e6f2ea")
    box(1.0, 3.9, 5.0, 1.5, "Pooled by interval:\npatient k=6 · diagnostic k=5\ntreatment k=2 · total k=10", "#eef3f8")
    for y1, y2 in [(14.2, 12.9), (11.7, 10.4), (9.2, 7.9), (6.4, 5.4)]:
        arrow(3.5, y1, 3.5, y2)
    arrow(6.0, 12.3, 6.5, 12.3)
    arrow(6.0, 9.8, 6.5, 9.8)
    ax.set_title("Figure 1. PRISMA 2020 study-flow diagram", y=0.99)
    save(fig, "Figure_1_R5_PRISMA")


# ---------------- Figure 2: Bayesian dashboard ----------------
def fig2():
    order = ["patient", "diagnostic", "treatment", "total"]
    labels = {"patient": "Patient", "diagnostic": "Diagnostic",
              "treatment": "Treatment", "total": "Total"}
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.6))
    # A: forest of pooled means + HDI
    ax = axs[0, 0]
    for i, dt in enumerate(order):
        m = bayes.loc[dt, "mu_mean"]; lo = bayes.loc[dt, "hdi_low"]; hi = bayes.loc[dt, "hdi_high"]
        ax.errorbar(m, i, xerr=[[m-lo], [hi-m]], fmt="o", color=COLORS[dt],
                    capsize=4, ms=7, lw=2)
        ax.text(hi + 1.5, i, f"{m:.1f} [{lo:.1f}, {hi:.1f}]", va="center", fontsize=8)
    ax.axvline(NSP, color=GREY, ls="--", lw=1.2); ax.text(NSP+0.5, 3.4, "28-d NSP target", color=GREY, fontsize=7.5)
    ax.set_yticks(range(4)); ax.set_yticklabels([labels[d] for d in order])
    ax.set_xlabel("Delay (days)"); ax.set_title("A  Pooled posterior means (95% HDI)")
    ax.set_xlim(-25, 80); ax.invert_yaxis()
    # B: posterior densities of mu
    ax = axs[0, 1]
    for dt in order:
        d = draws[draws.delay_type == dt]["mu_draw"].values
        if len(d) == 0: continue
        from numpy import histogram
        hist, edges = histogram(d, bins=60, density=True)
        ctr = 0.5*(edges[:-1]+edges[1:])
        ax.plot(ctr, hist, color=COLORS[dt], lw=1.8, label=labels[dt])
        ax.fill_between(ctr, hist, alpha=0.12, color=COLORS[dt])
    ax.axvline(NSP, color=GREY, ls="--", lw=1.2)
    ax.set_xlabel("Population mean μ (days)"); ax.set_ylabel("Posterior density")
    ax.set_title("B  Posterior densities of μ"); ax.legend(fontsize=7.5)
    # C: tau
    ax = axs[1, 0]
    taus = [bayes.loc[dt, "tau_mean"] for dt in order]
    ax.bar([labels[d] for d in order], taus, color=[COLORS[d] for d in order], alpha=0.85)
    for i, t in enumerate(taus): ax.text(i, t+0.3, f"{t:.1f}", ha="center", fontsize=8)
    ax.set_ylabel("Between-study SD τ (days)"); ax.set_title("C  Heterogeneity τ")
    # D: study values vs year
    ax = axs[1, 1]
    for dt in order:
        g = df[df.delay_type == dt]
        ax.scatter(g.year, g.central_value, color=COLORS[dt], s=34, alpha=0.8, label=labels[dt])
        ax.axhline(bayes.loc[dt, "mu_mean"], color=COLORS[dt], ls=":", lw=1.1)
    ax.set_xlabel("Publication year"); ax.set_ylabel("Reported delay (days)")
    ax.set_title("D  Study-level values vs year"); ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Figure 2. Bayesian random-effects dashboard", fontweight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "Figure_2_R5_Bayesian")


# ---------------- Figure 3: PCA ----------------
def fig3():
    piv = df.pivot_table(index="study_id", columns="delay_type", values="central_value", aggfunc="mean")
    meta = df.groupby("study_id").agg(n=("n","first"), year=("year","first"), setting=("setting","first")).reindex(piv.index)
    feat = piv.copy(); feat["n"]=meta["n"]; feat["year"]=meta["year"]
    feat["tertiary"]=meta["setting"].str.contains("Tertiary",case=False,na=False).astype(int)
    feat=feat.fillna(feat.mean(numeric_only=True))
    cols=list(feat.columns); Xs=StandardScaler().fit_transform(feat.values)
    pca=PCA().fit(Xs); ev=pca.explained_variance_ratio_; comp=pca.components_
    scores=pca.transform(Xs)
    fig, axs = plt.subplots(2,2, figsize=(9.6,7.8))
    # A scree
    ax=axs[0,0]; k=len(ev)
    ax.bar(range(1,k+1), ev*100, color=ACCENT, alpha=0.85)
    ax.plot(range(1,k+1), np.cumsum(ev)*100, "-o", color=RED, lw=1.6)
    for i,v in enumerate(ev): ax.text(i+1, v*100+1, f"{v*100:.1f}", ha="center", fontsize=7.5)
    ax.set_xlabel("Principal component"); ax.set_ylabel("Variance explained (%)")
    ax.set_title("A  Scree & cumulative variance")
    # B loadings heatmap (first 4 PCs)
    ax=axs[0,1]; npc=min(4,k); M=comp[:npc]
    im=ax.imshow(M, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(npc)); ax.set_yticklabels([f"PC{i+1}" for i in range(npc)])
    ax.set_title("B  Loadings heatmap"); fig.colorbar(im, ax=ax, fraction=0.046)
    # C biplot
    ax=axs[1,0]
    ax.scatter(scores[:,0], scores[:,1], color=GREY, s=30)
    for j,c in enumerate(cols):
        ax.arrow(0,0, comp[0,j]*3, comp[1,j]*3, color=RED, head_width=0.12, lw=1.1)
        ax.text(comp[0,j]*3.3, comp[1,j]*3.3, c, color=RED, fontsize=7, ha="center")
    ax.axhline(0,color=GREY,lw=0.6); ax.axvline(0,color=GREY,lw=0.6)
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
    ax.set_title("C  Biplot (PC1 vs PC2)")
    # D contributions to PC1-3
    ax=axs[1,1]; npc=min(3,k); contrib=(comp[:npc]**2)
    bottom=np.zeros(len(cols))
    for i in range(npc):
        ax.bar(cols, contrib[i], bottom=bottom, label=f"PC{i+1}", alpha=0.85)
        bottom+=contrib[i]
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Squared loading (contribution)"); ax.set_title("D  Feature contributions PC1–3"); ax.legend(fontsize=7)
    fig.suptitle("Figure 3. PCA of study features and delay determinants", fontweight="bold", y=1.01)
    fig.tight_layout(); save(fig, "Figure_3_R5_PCA")


# ---------------- Figure 4: DAG ----------------
def fig4():
    G=nx.DiGraph()
    pos={"Poverty":(0,3),"Awareness":(0,2),"Stigma":(0,1),"Urban":(0,0),
         "Private first\ncontact":(1.5,2.4),"NTEP\ncoverage":(1.5,0.6),
         "Patient\ninterval":(3.1,2.6),"Diagnostic\ninterval":(3.1,0.4),
         "Total\ndelay":(4.8,1.5),"Transmission &\nadverse outcomes":(6.5,1.5)}
    disp={"Transmission &\nadverse outcomes":"Transmission\n& adverse\noutcomes",
          "Private first\ncontact":"Private\nfirst contact"}
    inc=[("Poverty","Patient\ninterval"),("Awareness","Patient\ninterval"),
         ("Stigma","Patient\ninterval"),("Urban","Diagnostic\ninterval"),
         ("Private first\ncontact","Diagnostic\ninterval"),
         ("NTEP\ncoverage","Diagnostic\ninterval"),
         ("Patient\ninterval","Total\ndelay"),("Diagnostic\ninterval","Total\ndelay"),
         ("Total\ndelay","Transmission &\nadverse outcomes")]
    dec=[("NTEP\ncoverage","Diagnostic\ninterval")]  # coverage reduces delay
    G.add_edges_from(inc)
    fig, ax=plt.subplots(figsize=(10.6,5.8)); ax.axis("off")
    grp={"Poverty":"#34495e","Awareness":"#34495e","Stigma":"#34495e","Urban":"#34495e",
         "Private first\ncontact":"#b9770e","NTEP\ncoverage":"#b9770e",
         "Patient\ninterval":"#2980b9","Diagnostic\ninterval":"#16a085",
         "Total\ndelay":"#c0392b","Transmission &\nadverse outcomes":"#7f1d1d"}
    HW=0.62  # half-width of node boxes
    for n,(x,y) in pos.items():
        ax.add_patch(FancyBboxPatch((x-HW,y-0.28),2*HW,0.56, boxstyle="round,pad=0.02",
                     fc=grp[n], ec="black", lw=0.8, alpha=0.9))
        ax.text(x,y,disp.get(n,n),ha="center",va="center",color="white",fontsize=6.8, fontweight="bold")
    for u,v in inc:
        col = GREEN if (u,v) in dec else RED
        ax.add_patch(FancyArrowPatch(pos[u],pos[v],arrowstyle="-|>",mutation_scale=12,
                     color=col, lw=1.4, alpha=0.7,
                     connectionstyle="arc3,rad=0.08",shrinkA=26,shrinkB=26))
    ax.set_xlim(-1.0,7.6); ax.set_ylim(-0.7,3.7)
    ax.text(0,3.55,"Distal determinants",fontsize=8,style="italic",ha="center")
    ax.text(1.5,3.15,"Access",fontsize=8,style="italic",ha="center")
    ax.plot([],[],color=RED,lw=2,label="delay-increasing"); ax.plot([],[],color=GREEN,lw=2,label="delay-reducing")
    ax.legend(loc="lower right",fontsize=7.5)
    ax.set_title("Figure 4. DAG-based pathway map for TB-detection delay in India", y=1.0)
    save(fig,"Figure_4_R5_DAG")


# ---------------- Figure 5: state-level + forest ----------------
def fig5():
    fig, axs=plt.subplots(1,2, figsize=(11,5.6))
    # A ranked state bar
    st=(df.groupby("state")["central_value"].mean().sort_values(ascending=True))
    ax=axs[0]
    cmap=plt.cm.YlOrRd((st.values-st.values.min())/(np.ptp(st.values)+1e-9)*0.7+0.25)
    ax.barh(st.index, st.values, color=cmap, ec="black", lw=0.4)
    for i,v in enumerate(st.values): ax.text(v+0.6,i,f"{v:.1f}",va="center",fontsize=7.5)
    ax.set_xlabel("Mean reported delay across intervals (days)")
    ax.set_title("A  State-level mean reported delay")
    # B forest of total-delay studies + pooled band
    ax=axs[1]
    g=df[df.delay_type=="total"].copy().sort_values("central_value")
    yy=range(len(g))
    ax.scatter(g.central_value, yy, color=COLORS["total"], s=40, zorder=3)
    ax.set_yticks(list(yy)); ax.set_yticklabels([f"{a} {LABEL_YEAR.get(s, y)}" for a,y,s in zip(g.first_author,g.year,g.study_id)], fontsize=7)
    m=bayes.loc["total","mu_mean"]; lo=bayes.loc["total","hdi_low"]; hi=bayes.loc["total","hdi_high"]
    ax.axvspan(lo,hi,color=COLORS["total"],alpha=0.13)
    ax.axvline(m,color=COLORS["total"],ls="--",lw=1.4,label=f"Pooled {m:.1f} [{lo:.1f},{hi:.1f}]")
    ax.axvline(NSP,color=GREY,ls=":",lw=1.2,label="28-d NSP")
    ax.set_xlabel("Total delay (days)"); ax.set_title("B  Total-delay studies & pooled posterior")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Figure 5. State-level landscape of TB-detection delay in India", fontweight="bold", y=1.02)
    fig.tight_layout(); save(fig,"Figure_5_R5_state")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    print("All R5 figures regenerated.")
