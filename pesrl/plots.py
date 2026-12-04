"""All figures of the paper (PNG + PDF).  Colours follow a validated categorical order; rule-based
controllers are neutral greys so the learned variants carry the colour."""
from __future__ import annotations
import os, json, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from .stats import t_ci
from .agents import LABELS
from .analysis import SC_LABEL, LEARNED, RULE

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"fixed": "#b3b3b3", "actuated": "#8c8c8c", "max_pressure": "#4d4d4d", "max_pressure+evp": "#191919",
       "dqn": "#257de0", "dqn_stack": "#ee7fac", "pes_paper": "#6a4ce2",
       "stack_health": "#f2a600", "stack_rand": "#00b894", "rs_dqn": "#ec4647"}
MARK = {"fixed": "s", "actuated": "s", "max_pressure": "s", "max_pressure+evp": "s", "dqn": "o", "dqn_stack": "D",
        "pes_paper": "^", "stack_health": "P", "stack_rand": "v", "rs_dqn": "*"}
LABELS = dict(LABELS, **{"max_pressure+evp": "Max-pressure + EV pre-emption"})


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#cccccc",
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 2.0})


def save(fig, F, name):
    fig.savefig(os.path.join(F, name + ".png")); fig.savefig(os.path.join(F, name + ".pdf")); plt.close(fig)


# ------------------------------------------------------------------ Fig 1: architecture / 2: network
def fig_architecture(F):
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.axis("off"); ax.grid(False)
    ax.set_xlim(0, 100); ax.set_ylim(0, 44)

    def box(x, y, w, h, txt, fc="#f2f6fc", ec="#257de0"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9)

    def arr(x1, y1, x2, y2, txt=None, dy=1.6):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.4))
        if txt: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, txt, ha="center", fontsize=8, color=INK2)
    box(2, 26, 17, 11, "Noisy local sensors\nqueue, inflow,\nphase, EV flag")
    box(28, 29, 18, 9, "Sensor-health channel\nreading age +\nmissing flags $m_t$", fc="#fff8e6", ec="#f2a600")
    box(28, 12, 18, 9, "Input $x_t=[s_{t-3..t},\\,m_t]$\n(4-step stack + health)", fc="#f2f6fc")
    box(53, 12, 21, 9, "Double-DQN\n(52+8) → 128-64-32 → 2")
    box(80, 12, 17, 9, "Signal phase\nNS / EW green\n(every 10 s)", fc="#fff6f0", ec="#f47230")
    box(80, 28, 17, 9, "2×2 grid\nenvironment", fc="#fff6f0", ec="#f47230")
    box(12, 0.5, 60, 8, "Training: every episode draws random sensor noise,\ndrop-out and detector hit-rate (domain randomisation)", fc="#f3fbf5", ec="#008a17")
    box(80, 0.5, 17, 8, "EV shield\n(deployment only)", fc="#fdeeee", ec="#ec4647")
    arr(19, 33, 28, 33.5); arr(37, 29, 37, 21); arr(19, 28, 30, 21.5); arr(46, 16.5, 53, 16.5)
    arr(74, 16.5, 80, 16.5); arr(88.5, 21, 88.5, 28)
    ax.plot([88.5, 88.5, 10.5], [37.5, 40.5, 40.5], color=INK2, lw=1.4)
    arr(10.5, 40.5, 10.5, 37.6); ax.text(50, 41, "new observation", fontsize=8, color=INK2, ha="center", va="bottom")
    arr(88.5, 8.6, 88.5, 12)
    ax.set_title("RS-DQN: history + sensor-health input, trained under randomised sensor degradation", loc="left")
    save(fig, F, "fig1_architecture")


def fig_scenarios(F):
    from .env import GridEnv
    from .config import REGIME_RATES, SCENARIOS
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1, 1.5, 1.5]))
    ax = axs[0]; ax.axis("off"); ax.grid(False); ax.set_aspect("equal")
    for i in range(4):
        r, c = divmod(i, 2)
        ax.add_patch(plt.Rectangle((c * 2 - .22, -r * 2 - .22), .44, .44, fc="#257de0", ec="none"))
        ax.text(c * 2, -r * 2, str(i + 1), color="white", ha="center", va="center", fontsize=9, weight="bold")
    for a, b in [((0, 0), (2, 0)), ((0, -2), (2, -2)), ((0, 0), (0, -2)), ((2, 0), (2, -2))]:
        ax.plot(*zip(a, b), color=INK2, lw=3, zorder=0)
    for x in (0, 2):
        for y, d in ((0.9, -0.45), (-2.9, 0.45)):
            ax.annotate("", (x, y + d * .3), (x, y + d * 2.2 * (-1 if d > 0 else -1)), arrowprops=dict(arrowstyle="->", color="#f47230"))
    ax.set_xlim(-1.2, 3.2)
    ax.set_title("2×2 grid, 8 entries", loc="left", pad=14); ax.set_ylim(-3.4, 1.4)
    env = GridEnv(); env.reset("moderate", 7)
    t = np.arange(3600) / 60
    ax = axs[1]
    ax.step(t, env.rate_sec, color=INK, where="post")
    for r, nm in zip(REGIME_RATES, ("FF", "MO", "CG")):
        ax.axhline(r, color=GRID, lw=1.2, zorder=0); ax.text(61, r, nm, va="center", color=INK2, fontsize=8)
    ax.set_xlabel("minute"); ax.set_ylabel("veh/h per entry"); ax.set_title("Hidden demand regime", loc="left"); ax.set_xlim(0, 60)
    ax = axs[2]
    names = [k for k in SCENARIOS if k != "stationary"]
    bottom = np.zeros(len(names)); cols = ("#00b894", "#f2a600", "#ec4647")
    for j, nm in enumerate(("FF", "MO", "CG")):
        v = np.array([SCENARIOS[k].pi[j] for k in names]) * 100
        ax.bar(range(len(names)), v, bottom=bottom, color=cols[j], label=nm, width=.7, edgecolor="white", linewidth=1.5)
        bottom += v
    ax.set_xticks(range(len(names))); ax.set_xticklabels([SC_LABEL[k].split(" (")[0] for k in names], rotation=35, ha="right")
    ax.set_ylabel("% of time in regime"); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.13), fontsize=8)
    ax.set_title("Scenario = regime mix", loc="left", pad=22); ax.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, F, "fig2_network_and_demand")


# ------------------------------------------------------------------ Fig 3: HMM
def fig_hmm(R, F):
    from .hmm import GaussianHMM
    from .evaluate import run_episode
    from .controllers import MaxPressure
    h = json.load(open(os.path.join(R, "hmm_eval.json")))
    hmm = GaussianHMM.load(os.path.join(R, "hmm.npz"))
    fig = plt.figure(figsize=(11, 7.2)); gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 1.15], hspace=.75, wspace=1.0)
    _, rec = run_episode(MaxPressure(), "moderate", 30777, record=True)
    f = rec["feat"][:, 0, :]; al, _ = hmm.filter_sequence(f); sm = hmm.smooth_sequence(f)
    t = np.arange(len(f)) * 10 / 60
    ax = fig.add_subplot(gs[0, :]); ax.plot(t, f[:, 0], color="#b3b3b3", lw=1.2, label="detector inflow (veh / 10 s)")
    ax.step(t, rec["true_state"] * 3 + 1, color=INK, where="post", label="true regime (FF=1, MO=4, CG=7)")
    ax.set_ylabel("count"); ax.set_xlim(0, 60); ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=8); ax.set_title("What the HMM sees", loc="left")
    ax = fig.add_subplot(gs[1, :])
    for j, (nm, c) in enumerate(zip(("FF", "MO", "CG"), ("#00b894", "#f2a600", "#ec4647"))):
        ax.plot(t, al[:, j], color=c, label=f"P({nm})", lw=1.8)
    ax.step(t, rec["true_state"] / 2.0, color=INK, where="post", lw=1.0, ls="--", label="true regime (0, .5, 1)")
    ax.set_ylabel("filtered belief"); ax.set_xlabel("minute"); ax.set_xlim(0, 60); ax.set_ylim(-.02, 1.02)
    ax.legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=8); ax.set_title("Online belief $b_t$ (what the DQN receives)", loc="left")
    C = np.array(h["main"]["filtered"]["conf"], float); C = C / C.sum(1, keepdims=True)
    ax = fig.add_subplot(gs[2, 0:2]); ax.grid(False)
    ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", color="white" if C[i, j] > .5 else INK, fontsize=9)
    ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(("FF", "MO", "CG")); ax.set_yticklabels(("FF", "MO", "CG"))
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Recall (filtered)", loc="left")
    ax = fig.add_subplot(gs[2, 2:4])
    names = ["Majority", "Per-step ML", "HMM filter", "HMM smoother"]
    vals = [h["main"]["majority_acc"], h["main"]["per_step_ml"]["acc"], h["main"]["filtered"]["acc"], h["main"]["smoothed"]["acc"]]
    ax.barh(range(4), vals, color=["#b3b3b3", "#b3b3b3", "#008a17", "#8c8c8c"], height=.6)
    for i, v in enumerate(vals): ax.text(v + .01, i, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(names); ax.set_xlim(0, 1.1); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_title("Sample-level accuracy", loc="left")
    ax = fig.add_subplot(gs[2, 4:6])
    fs = h["feature_sets"]; names = list(fs); vals = [fs[k]["acc"] for k in names]
    ax.barh(range(len(names)), vals, color=["#008a17"] + ["#b3b3b3"] * (len(names) - 1), height=.6)
    for i, v in enumerate(vals): ax.text(v + .01, i, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.set_xlim(0, 1.1); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_title("Emission features", loc="left")
    save(fig, F, "fig3_hmm_state_estimation")


# ------------------------------------------------------------------ Fig 4: learning curves
def fig_learning(R, F):
    runs = {}
    for v in LEARNED:
        fs = sorted(glob.glob(os.path.join(R, "runs", f"{v}_seed*.npz")))
        if fs:
            runs[v] = [np.load(f) for f in fs]
    if not runs: return
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, key, ttl, yl in ((axs[0], "hist_val_wait", "Validation waiting time (greedy)", "s"),
                             (axs[1], "hist_td_probe", "Held-out TD error (fixed probe set)", "mean |δ|")):
        for v, ds in runs.items():
            x = ds[0]["hist_val_ep"]; Y = np.array([d[key] for d in ds])
            m = np.nanmean(Y, 0); se = np.nanstd(Y, 0, ddof=1) / np.sqrt(len(ds)) if len(ds) > 1 else 0 * m
            ax.plot(x, m, color=COL[v], marker=MARK[v], ms=4, label=LABELS[v], lw=2.2 if v == "rs_dqn" else 1.3)
            ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=COL[v], alpha=.10, lw=0)
        ax.set_xlabel("training episode"); ax.set_ylabel(yl); ax.set_title(ttl, loc="left")
    ax = axs[0]; ax.set_ylim(top=np.nanpercentile([d["hist_val_wait"].max() for ds in runs.values() for d in ds], 80) * 1.1)
    axs[2].axis("off"); h, l = axs[0].get_legend_handles_labels(); axs[2].legend(h, l, loc="center left", fontsize=8.5)
    fig.tight_layout(); save(fig, F, "fig4_learning_curves")


# ------------------------------------------------------------------ Fig 5: scenario results
def fig_scenario_results(R, F):
    df = pd.read_csv(os.path.join(R, "eval_all.csv"))
    ss = df.groupby(["ctrl", "train_seed", "scenario"], as_index=False).mean(numeric_only=True)
    order = [c for c in RULE + LEARNED if c in set(df.ctrl)]
    scs = [s for s in SC_LABEL if s in set(df.scenario)]
    fig, axs = plt.subplots(2, 4, figsize=(14, 9.5)); axs = axs.ravel()
    for ax, sc in zip(axs, scs):
        for i, c in enumerate(order):
            d = (ss[(ss.ctrl == c) & (ss.scenario == sc)].avg_wait_s if c in LEARNED else df[(df.ctrl == c) & (df.scenario == sc)].avg_wait_s)
            m, lo, hi = t_ci(d)
            ax.errorbar(m, i, xerr=[[m - lo if np.isfinite(lo) else 0], [hi - m if np.isfinite(hi) else 0]], fmt=MARK[c], color=COL[c], ms=6, capsize=3, lw=1.6)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([LABELS[c] if k % 4 == 0 else "" for k, c in enumerate(order)] if False else [])
        ax.set_title(SC_LABEL[sc], loc="left"); ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_xlabel("avg. waiting time (s)")
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([LABELS[c] for c in order], fontsize=8)
    axs[4].set_yticks(range(len(order))); axs[4].set_yticklabels([LABELS[c] for c in order], fontsize=8)
    for ax in axs[len(scs):]: ax.axis("off")
    fig.suptitle("Average waiting time per vehicle, mean and 95% CI (learned: over trained agents; rule-based: over episodes)", x=.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, F, "fig5_waiting_time_by_scenario")


def fig_heatmap(R, F):
    df = pd.read_csv(os.path.join(R, "eval_all.csv"))
    ss = df.groupby(["ctrl", "train_seed", "scenario"], as_index=False).mean(numeric_only=True)
    order = [c for c in ["actuated", "max_pressure"] + LEARNED if c in set(df.ctrl)]
    scs = [s for s in SC_LABEL if s in set(df.scenario)]
    fx = df[df.ctrl == "fixed"].groupby("scenario").avg_wait_s.mean()
    M = np.array([[100 * (1 - (ss[(ss.ctrl == c) & (ss.scenario == s)].avg_wait_s.mean() if c in LEARNED else
                               df[(df.ctrl == c) & (df.scenario == s)].avg_wait_s.mean()) / fx[s]) for s in scs] for c in order])
    fig, ax = plt.subplots(figsize=(9, 4.2)); ax.grid(False)
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=max(M.max(), 1))
    for i in range(len(order)):
        for j in range(len(scs)):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="white" if M[i, j] > .6 * M.max() else INK, fontsize=9)
    ax.set_xticks(range(len(scs))); ax.set_xticklabels([SC_LABEL[s].split(" (")[0] for s in scs], rotation=25, ha="right")
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LABELS[c] for c in order], fontsize=8.5)
    ax.set_title("Waiting-time reduction vs tuned fixed-time control (%)", loc="left")
    fig.colorbar(im, ax=ax, fraction=.03); save(fig, F, "fig6_reduction_heatmap")


# ------------------------------------------------------------------ Fig 7: forest plot of component effects
def fig_forest(R, F):
    f = os.path.join(R, "tables", "table_ablation_stats.csv")
    if not os.path.exists(f): return
    E = pd.read_csv(f)
    fams = [x for x in ("Pooled (rel. wait)", "peak", "emergency", "surge") if x in set(E.family)]
    fig, axs = plt.subplots(1, len(fams), figsize=(3.6 * len(fams) + 1.2, max(4.6, 0.3 * len(E[E.family == fams[0]]) + 1.5)), sharey=True)
    axs = np.atleast_1d(axs)
    labs = list(E[E.family == fams[0]].comparison)
    for ax, fam in zip(axs, fams):
        d = E[E.family == fam].set_index("comparison").loc[labs]
        y = np.arange(len(labs))
        sig = d.p_holm < 0.05
        ax.axvline(0, color=INK2, lw=1)
        for i, (lab, r) in enumerate(d.iterrows()):
            c = "#008a17" if r.p_holm < .05 else "#8c8c8c"
            ax.errorbar(r.reduction_pct, i, xerr=[[r.reduction_pct - r.ci_lo_pct], [r.ci_hi_pct - r.reduction_pct]], fmt="o", color=c, capsize=3, ms=6)
        ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8.5); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_title(SC_LABEL.get(fam, fam).replace(" (control)", ""), loc="left"); ax.set_xlabel("wait reduction (%), 95% CI")
    fig.suptitle("Component effects (green = significant after Holm correction; grey = not)", x=.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, F, "fig7_component_effects")


# ------------------------------------------------------------------ Fig 8: robustness
def fig_robust(R, F):
    f = os.path.join(R, "tables", "robustness_per_seed.csv")
    if not os.path.exists(f): return
    g = pd.read_csv(f)
    order = [c for c in ["fixed", "actuated", "max_pressure"] + LEARNED if c in set(g.ctrl)]
    panels = ((("q_noise_sd", "queue-detector noise s.d. (veh)", 3.0, 0.0)),
              (("dropout_p", "reading drop-out probability", 0.3, 0.0)),
              (("inflow_detect_p", "inflow-detector hit rate", 0.6, 1.0)),
              (("combined_level", "combined degradation level", 2, 0)))
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
    for ax, (key, xl, edge, lo_edge) in zip(axs, panels):
        for c in order:
            d = g[(g.ctrl == c) & (g.setting == key)]
            xs = sorted(d.value.unique()); M, L, H = [], [], []
            for x in xs:
                m, lo, hi = t_ci(d[d.value == x].avg_wait_s.values); M.append(m); L.append(lo); H.append(hi)
            M, L, H = map(np.array, (M, L, H))
            ax.plot(xs, M, color=COL[c], marker=MARK[c], ms=7 if c == "rs_dqn" else 5, label=LABELS[c], lw=2.4 if c == "rs_dqn" else 1.3)
            if np.isfinite(L).all(): ax.fill_between(xs, L, H, color=COL[c], alpha=.10, lw=0)
        lo, hi = sorted((edge, lo_edge))
        ax.axvspan(lo, hi, color="#e8f3ea", alpha=.6, zorder=0)       # range seen in randomised training
        ax.set_xlabel(xl)
    axs[0].set_ylabel("avg. waiting time (s), moderate+peak"); axs[3].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, .5))
    fig.suptitle("Test-time sensor degradation (green band = range covered by randomised training; beyond it is extrapolation)", x=.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, F, "fig8_robustness")


def fig_ev(R, F):
    df = pd.read_csv(os.path.join(R, "eval_all.csv"))
    d = df[df.scenario == "emergency"]
    ss = d.groupby(["ctrl", "train_seed"], as_index=False).mean(numeric_only=True)
    order = [c for c in ["fixed", "actuated", "max_pressure", "max_pressure+evp"] + LEARNED + [v + "+evp" for v in LEARNED] if c in set(d.ctrl)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, c in enumerate(order):
        base = c.replace("+evp", "") if c != "max_pressure+evp" else c
        x = (ss[ss.ctrl == c].ev_wait_s if base in LEARNED else d[d.ctrl == c].ev_wait_s).dropna()
        m, lo, hi = t_ci(x)
        ax.errorbar(m, i, xerr=[[m - lo if np.isfinite(lo) else 0], [hi - m if np.isfinite(hi) else 0]], fmt=MARK.get(base, "s"),
                    color=COL.get(base, INK), mfc="white" if c.endswith("+evp") and c != "max_pressure+evp" else COL.get(base, INK), capsize=3, ms=6)
    ylab = [LABELS.get(c.replace("+evp", ""), c) + (" + EV shield" if c.endswith("+evp") and c != "max_pressure+evp" else "") if c != "max_pressure+evp" else LABELS[c] for c in order]
    ax.set_yticks(range(len(order))); ax.set_yticklabels(ylab, fontsize=8.5); ax.invert_yaxis()
    ax.grid(axis="y", visible=False); ax.set_xlabel("mean waiting time of an emergency vehicle (s)")
    ax.set_title("Emergency scenario: EV waiting time (hollow = with deployment-time shield)", loc="left"); save(fig, F, "fig10_emergency_vehicles")


def run(R):
    style()
    F = os.path.join(R, "figures"); os.makedirs(F, exist_ok=True)
    fig_architecture(F); fig_scenarios(F)
    if os.path.exists(os.path.join(R, "hmm_eval.json")): fig_hmm(R, F)
    fig_learning(R, F); fig_scenario_results(R, F); fig_heatmap(R, F); fig_forest(R, F)
    fig_robust(R, F); fig_ev(R, F)
    print("figures written to", F)
