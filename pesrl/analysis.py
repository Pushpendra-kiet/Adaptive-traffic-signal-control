"""Turn raw evaluation CSVs into the paper's tables (CSV + LaTeX) with proper statistics."""
from __future__ import annotations
import os, json, glob
import numpy as np, pandas as pd
from scipy import stats as st
from .stats import welch, holm, t_ci, bootstrap_diff
from .agents import LABELS

SC_LABEL = {"off_peak": "Off-peak", "low": "Low (free flow)", "moderate": "Moderate", "peak": "Peak",
            "emergency": "Emergency", "stationary": "Stationary (control)", "surge": "Surge (unseen)"}
LEARNED = ["dqn", "dqn_stack", "pes_paper", "stack_health", "stack_rand", "rs_dqn"]
RULE = ["fixed", "actuated", "max_pressure"]
COMPARE = [("dqn", "dqn_stack", "History (frame stack) vs plain DQN"),
           ("pes_paper", "dqn_stack", "Frame stack vs previous work (PES-HMM-DL)"),
           ("dqn_stack", "stack_health", "Sensor-health channel added to stack"),
           ("dqn_stack", "stack_rand", "Randomised training added to stack"),
           ("stack_health", "rs_dqn", "Randomised training added to health"),
           ("stack_rand", "rs_dqn", "Health added to randomised training"),
           ("dqn_stack", "rs_dqn", "PROPOSED RS-DQN vs frame stack"),
           ("pes_paper", "rs_dqn", "PROPOSED RS-DQN vs previous work (PES-HMM-DL)"),
           ("dqn", "rs_dqn", "PROPOSED RS-DQN vs plain DQN")]


def _tex(df, path, caption, label, fmt=None):
    cols = "l" + "c" * (df.shape[1] - 1)
    s = df.to_latex(index=False, escape=True, column_format=cols, float_format=lambda x: f"{x:.2f}")
    s = ("\\begin{table*}[htbp]\n\\centering\\small\n\\caption{" + caption + "}\n\\label{" + label + "}\n" +
         s + "\\end{table*}\n")
    open(path, "w").write(s)


def run(R):
    T = os.path.join(R, "tables"); os.makedirs(T, exist_ok=True)
    df = pd.read_csv(os.path.join(R, "eval_all.csv"))
    learned = [v for v in LEARNED if v in set(df.ctrl)]
    # ---- per training-seed means (unit of analysis)
    ss = df.groupby(["ctrl", "train_seed", "scenario"], as_index=False).mean(numeric_only=True)
    ss.to_csv(os.path.join(T, "per_seed_scenario.csv"), index=False)
    fixed_mean = df[df.ctrl == "fixed"].groupby("scenario").avg_wait_s.mean()
    ss["rel_wait"] = ss.avg_wait_s / ss.scenario.map(fixed_mean)
    n_seeds = ss[ss.ctrl == learned[0]].train_seed.nunique() if learned else 0

    # ---- Table A: waiting time by scenario
    rows = []
    for sc in SC_LABEL:
        if sc not in set(df.scenario): continue
        row = {"Scenario": SC_LABEL[sc]}
        for c in RULE + ["max_pressure+evp"][:0] + learned:
            d = ss[(ss.ctrl == c) & (ss.scenario == sc)].avg_wait_s if c in learned else \
                df[(df.ctrl == c) & (df.scenario == sc)].avg_wait_s
            m, lo, hi = t_ci(d)
            row[LABELS[c]] = f"{m:.1f} ± {d.std(ddof=1):.1f}"
        rows.append(row)
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(T, "table_wait_by_scenario.csv"), index=False)
    _tex(A.rename(columns=lambda c: c.replace("±", "$\\pm$")), os.path.join(T, "table_wait_by_scenario.tex"),
         f"Average waiting time per vehicle (s), mean $\\pm$ s.d. over {n_seeds} independently trained agents "
         "(learned controllers) or over evaluation episodes (rule-based). Lower is better.", "tab:wait")

    # ---- Table B: reductions with CIs for the headline comparisons (vs fixed, vs actuated, vs max-pressure, vs DQN)
    rows = []
    refs = {"fixed": "Fixed-time", "max_pressure": "Max-pressure", "dqn": "DQN", "pes_paper": "PES-HMM-DL"}
    for tgt in [v for v in ("dqn_stack", "rs_dqn") if v in learned]:
        for sc in SC_LABEL:
            if sc not in set(df.scenario): continue
            x = ss[(ss.ctrl == tgt) & (ss.scenario == sc)].avg_wait_s.values
            row = {"Controller": LABELS[tgt], "Scenario": SC_LABEL[sc]}
            for r, rl in refs.items():
                if r in learned:
                    b = ss[(ss.ctrl == r) & (ss.scenario == sc)].avg_wait_s.values
                    w = welch(b, x)
                    row[f"Red. vs {rl} (%)"] = f"{100 * w['diff'] / b.mean():.1f} [{100 * w['lo'] / b.mean():.1f}, {100 * w['hi'] / b.mean():.1f}]"
                else:
                    b = df[(df.ctrl == r) & (df.scenario == sc)].avg_wait_s.mean()
                    m, lo, hi = t_ci(x)
                    row[f"Red. vs {rl} (%)"] = f"{100 * (b - m) / b:.1f} [{100 * (b - hi) / b:.1f}, {100 * (b - lo) / b:.1f}]"
            rows.append(row)
    B = pd.DataFrame(rows); B.to_csv(os.path.join(T, "table_reductions.csv"), index=False)
    _tex(B, os.path.join(T, "table_reductions.tex"),
         "Relative reduction in average waiting time with 95\\% confidence interval (seeds are the unit of analysis).",
         "tab:red")

    # ---- Table C: secondary metrics (pooled over the five training scenarios, excl. surge/stationary)
    main_sc = ["off_peak", "low", "moderate", "peak", "emergency"]
    rows = []
    for c in RULE + learned:
        d = ss[(ss.ctrl == c) & ss.scenario.isin(main_sc)] if c in learned else \
            df[(df.ctrl == c) & df.scenario.isin(main_sc)].groupby("scenario", as_index=False).mean(numeric_only=True)
        peak = (ss[(ss.ctrl == c) & (ss.scenario == "peak")] if c in learned else
                df[(df.ctrl == c) & (df.scenario == "peak")])
        rows.append({"Controller": LABELS[c], "Throughput peak (veh/h)": peak.throughput_vph.mean(),
                     "Mean queue peak (veh/approach)": peak.mean_queue.mean(), "QSI peak": peak.qsi.mean(),
                     "Green utilisation (%)": d.green_util.mean(), "Stops/veh": d.stops_per_veh.mean(),
                     "Spill-back (% of green s)": 100 * d.spillback_frac.mean()})
    C = pd.DataFrame(rows); C.to_csv(os.path.join(T, "table_secondary.csv"), index=False)
    _tex(C, os.path.join(T, "table_secondary.tex"),
         "Secondary metrics. Peak-scenario columns use the peak scenario only; the others average the five training scenarios. "
         "QSI is the queue coefficient of variation (lower is smoother).", "tab:sec")

    # ---- Table D: pooled relative wait + ablation comparisons with Holm
    rows = []
    for c in learned:
        d = ss[ss.ctrl == c].groupby("train_seed").rel_wait.mean()
        m, lo, hi = t_ci(d)
        rows.append({"Controller": LABELS[c], "Mean wait relative to tuned fixed-time": m, "95% CI low": lo, "95% CI high": hi})
    for c in ("actuated", "max_pressure"):
        r = df[df.ctrl == c].groupby("scenario").avg_wait_s.mean() / fixed_mean
        rows.append({"Controller": LABELS[c], "Mean wait relative to tuned fixed-time": r.mean(),
                     "95% CI low": np.nan, "95% CI high": np.nan})
    D = pd.DataFrame(rows); D.to_csv(os.path.join(T, "table_pooled_relative.csv"), index=False)

    comp_rows = []
    families = {sc: sc for sc in ["peak", "moderate", "emergency", "surge", "stationary"] if sc in set(df.scenario)}
    families["POOLED"] = None
    for fam, sc in families.items():
        res = []
        for a, b, lab in COMPARE:
            if a not in learned or b not in learned: continue
            if sc is None:
                xa = ss[ss.ctrl == a].groupby("train_seed").rel_wait.mean().values
                xb = ss[ss.ctrl == b].groupby("train_seed").rel_wait.mean().values
                base = xa.mean()
            else:
                xa = ss[(ss.ctrl == a) & (ss.scenario == sc)].avg_wait_s.values
                xb = ss[(ss.ctrl == b) & (ss.scenario == sc)].avg_wait_s.values
                base = xa.mean()
            w = welch(xa, xb)
            blo, bhi = bootstrap_diff(xa, xb)
            res.append(dict(family=fam if sc else "Pooled (rel. wait)", comparison=lab, base=a, treat=b,
                            reduction_pct=100 * w["diff"] / base, ci_lo_pct=100 * w["lo"] / base,
                            ci_hi_pct=100 * w["hi"] / base, boot_lo_pct=100 * blo / base, boot_hi_pct=100 * bhi / base,
                            p=w["p"], p_mw=w["p_mw"], d=w["d"]))
        if res:
            adj = holm([r["p"] for r in res])
            for r, a_ in zip(res, adj): r["p_holm"] = a_
            comp_rows += res
    E = pd.DataFrame(comp_rows); E.to_csv(os.path.join(T, "table_ablation_stats.csv"), index=False)
    if len(E):
        e2 = E[["family", "comparison", "reduction_pct", "ci_lo_pct", "ci_hi_pct", "p", "p_holm", "d"]].copy()
        e2.columns = ["Scenario", "Comparison", "Reduction (%)", "CI low", "CI high", "p", "p (Holm)", "Cohen d"]
        _tex(e2, os.path.join(T, "table_ablation_stats.tex"),
             "Component comparisons: reduction in waiting time of the second variant relative to the first, Welch 95\\% CI, "
             "Welch $p$ and Holm-adjusted $p$ within each scenario family (unit = trained agent).", "tab:abl")

    # ---- learned vs rule-based one-sample tests
    rows = []
    for c in learned:
        for sc in SC_LABEL:
            if sc not in set(df.scenario): continue
            x = ss[(ss.ctrl == c) & (ss.scenario == sc)].avg_wait_s.values
            for r in RULE:
                ref = df[(df.ctrl == r) & (df.scenario == sc)].avg_wait_s.mean()
                p = st.ttest_1samp(x, ref).pvalue if len(x) > 1 else np.nan
                rows.append(dict(ctrl=c, scenario=sc, ref=r, learned_mean=x.mean(), ref_mean=ref,
                                 reduction_pct=100 * (ref - x.mean()) / ref, p=p))
    pd.DataFrame(rows).to_csv(os.path.join(T, "table_vs_rule_based.csv"), index=False)

    # ---- learning efficiency
    rows = []
    for c in learned:
        vals = dict(auc=[], best=[], td=[], t90=[], secs=[])
        for f in sorted(glob.glob(os.path.join(R, "runs", f"{c}_seed*.npz"))):
            d = np.load(f)
            vw, ve = d["hist_val_wait"], d["hist_val_ep"]
            vals["auc"].append(vw.mean()); vals["best"].append(float(d["best_val"]))
            vals["td"].append(np.nanmean(d["hist_td_probe"][-3:]))
            target = vw.min() * 1.10
            vals["t90"].append(ve[np.argmax(vw <= target)])
            vals["secs"].append(float(d["train_seconds"]))
        if vals["auc"]:
            rows.append({"Variant": LABELS[c], "Val. wait AUC (s)": np.mean(vals["auc"]), "AUC s.d.": np.std(vals["auc"], ddof=1) if len(vals["auc"]) > 1 else np.nan,
                         "Best val. wait (s)": np.mean(vals["best"]), "Held-out TD error": np.mean(vals["td"]),
                         "Episodes to within 10% of own best": np.mean(vals["t90"]), "Train time (s)": np.mean(vals["secs"])})
    pd.DataFrame(rows).to_csv(os.path.join(T, "table_learning.csv"), index=False)

    # ---- robustness: per-seed means + proposed vs baselines at every degradation level (Holm over all levels)
    f = os.path.join(R, "robust.csv")
    if os.path.exists(f):
        rb = pd.read_csv(f)
        g = rb.groupby(["ctrl", "train_seed", "setting", "value"], as_index=False).avg_wait_s.mean()
        g.to_csv(os.path.join(T, "robustness_per_seed.csv"), index=False)
        wide = g.groupby(["setting", "value", "ctrl"]).avg_wait_s.mean().unstack("ctrl")
        wide.round(2).to_csv(os.path.join(T, "table_robustness_means.csv"))
        rows = []
        for (setting, value), d in g.groupby(["setting", "value"]):
            for base in ("dqn_stack", "pes_paper"):
                if "rs_dqn" in set(d.ctrl) and base in set(d.ctrl):
                    xa = d[d.ctrl == base].avg_wait_s.values
                    xb = d[d.ctrl == "rs_dqn"].avg_wait_s.values
                    w = welch(xa, xb)
                    rows.append(dict(setting=setting, value=value, baseline=base, base_wait=xa.mean(), rs_wait=xb.mean(),
                                     reduction_pct=100 * w["diff"] / xa.mean(), ci_lo_pct=100 * w["lo"] / xa.mean(),
                                     ci_hi_pct=100 * w["hi"] / xa.mean(), p=w["p"]))
        if rows:
            Rt = pd.DataFrame(rows)
            Rt["p_holm"] = np.nan
            for base, idx in Rt.groupby("baseline").groups.items():
                Rt.loc[idx, "p_holm"] = holm(Rt.loc[idx, "p"].values)
            Rt.to_csv(os.path.join(T, "table_robustness_stats.csv"), index=False)

    # ---- emergency vehicles: learned controllers with/without the pre-emption shield
    em = df[df.scenario == "emergency"]
    rows = []
    for c in ["fixed", "actuated", "max_pressure", "max_pressure+evp"] + learned + [v + "+evp" for v in learned]:
        d = em[em.ctrl == c]
        if d.empty: continue
        x = d.groupby("train_seed").ev_wait_s.mean().dropna() if c.replace("+evp", "") in learned else d.ev_wait_s.dropna()
        w = d.groupby("train_seed").avg_wait_s.mean() if c.replace("+evp", "") in learned else d.avg_wait_s
        m, lo, hi = t_ci(x)
        rows.append({"Controller": LABELS.get(c.replace("+evp", ""), c) + (" + EV shield" if c.endswith("+evp") and c != "max_pressure+evp" else ""),
                     "EV wait (s)": m, "CI low": lo, "CI high": hi, "All-vehicle wait (s)": w.mean()})
    pd.DataFrame(rows).to_csv(os.path.join(T, "table_ev.csv"), index=False)

    # ---- HMM tables
    f = os.path.join(R, "hmm_eval.json")
    if os.path.exists(f):
        h = json.load(open(f))
        rows = [{"Estimator": k, "Accuracy": v["acc"], "Macro-F1": v["macro_f1"]} for k, v in
                [("HMM forward filter (online, used by controller)", h["main"]["filtered"]),
                 ("HMM smoother (offline upper bound)", h["main"]["smoothed"]),
                 ("Per-step max-likelihood (no temporal model)", h["main"]["per_step_ml"])]]
        rows.append({"Estimator": "Always predict most frequent state", "Accuracy": h["main"]["majority_acc"], "Macro-F1": np.nan})
        pd.DataFrame(rows).to_csv(os.path.join(T, "table_hmm_accuracy.csv"), index=False)
        pd.DataFrame([{"Emission features": k, **v} for k, v in h["feature_sets"].items()]).to_csv(
            os.path.join(T, "table_hmm_features.csv"), index=False)
    print("tables written to", T)
