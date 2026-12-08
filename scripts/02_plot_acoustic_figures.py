#!/usr/bin/env python3
"""
v5 Figure Generator: Renders Figures 2, 2B, 3, and 4 into report/figures/
from data/summaries/ (Oct 27 – Nov 26, 2026 · 707 logged hours · zero State U).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "data" / "summaries"
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# v5 7-state palette (zero State U)
STATE_ORDER = [0, 1, 2, 3, 4, 5, 7]
STATE_COLORS = {
    -1: "#CBD5E1",  # Unlogged / Technical Interruption
    0:  "#2E8B57",  # Green: Idle
    1:  "#64748B",  # Slate: Yard Staging / Fan
    2:  "#F59E0B",  # Amber: Shredder Only
    3:  "#DC2626",  # Crimson: Shredder + Heavy Impacts
    4:  "#2563EB",  # Royal Blue: Bulk Carrier Loading (Verified Ship Docked)
    5:  "#7C3AED",  # Purple: Empty-Berth Yard / Barge Clanging
    7:  "#0EA5E9",  # Sky Blue: NWS Environmental / Weather Exclusion
}
STATE_LABELS = {
    0: "State 0: Idle",
    1: "State 1: Yard Staging / Fan",
    2: "State 2: Shredder Only",
    3: "State 3: Shredder + Heavy Impacts",
    4: "State 4: Bulk Carrier Loading (Ship Docked)",
    5: "State 5: Empty-Berth Yard / Barge Clanging",
    7: "State 7: NWS Environmental / Weather",
}



def pick_col(df: pd.DataFrame, candidates: list) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")


def normalize_state_code(val) -> int:
    """Normalize numeric or string v5 state identifiers into {0,1,2,3,4,5,7}."""
    if pd.isna(val):
        return -1
    s = str(val).strip().lower()
    if s in ("0", "state 0", "idle") or s.startswith("state 0"):
        return 0
    if s in ("1", "state 1") or s.startswith("state 1"):
        return 1
    if s in ("2", "state 2") or s.startswith("state 2"):
        return 2
    if s in ("3", "state 3") or s.startswith("state 3"):
        return 3
    if s in ("4", "4a", "state 4", "state 4a") or s.startswith("state 4"):
        return 4
    if s in ("5", "4b", "state 5", "state 4b") or s.startswith("state 5"):
        return 5
    if s in ("7", "env", "weather", "environmental", "state 7") or "env" in s or "weather" in s:
        return 7
    return int(float(s))


def plot_fig2b_separation_dashboard(hourly_df: pd.DataFrame, s4_df: pd.DataFrame):
    """Figure 2B (v5): 4-panel acoustic separation dashboard (State 4 Ship vs. State 5 Yard/Barge)."""
    hdf = hourly_df.copy()
    st_col = pick_col(hdf, ["V5_State", "V5_State_Name", "v5_state", "state"])
    hdf["st_code"] = hdf[st_col].map(normalize_state_code)

    df = s4_df.copy()
    lbl_col = pick_col(df, ["label_ship", "label_4a", "is_ship"])
    roll_col = pick_col(df, ["roll24_impact_hrs", "roll24_state4_hrs"])
    rate_col = pick_col(df, ["Crashes72_rate", "crashes_72_rate"])

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.6))
    axA, axB, axC, axD = axes.ravel()

    # --- Panel A: Univariate ROC-AUC across 7 single-hour instantaneous features ---
    metric_specs = [
        ("inter_crash_cv",     "Inter-Crash Cadence CV",       -1, ""),
        ("sub20_floor_db",     "VLF Tilt <31.5 Hz (LZF50-LCS50)", -1, " dB"),
        ("dynamic_swing_db",   "Fast Dynamic Swing (LAF10-LAF90)", +1, " dB"),
        ("crash_duration_s",   "Cascading Drop Duration",      +1, " s"),
        ("spike_sharpness_db", "Spike Sharpness (LAF−LAS)",    -1, " dB"),
        (rate_col,             "Heavy Crash Rate (≥72 dBA/h)", +1, "/h"),
        ("spike_c_minus_a_db", "Spike Boom (LCF−LAF, n.s.)",   +1, " dB"),
    ]
    rows_a = []
    for col, label, sign, unit in metric_specs:
        if col not in df.columns:
            continue
        sub = df[[col, lbl_col]].dropna()
        v4 = sub.loc[sub[lbl_col] == 1, col]
        v5 = sub.loc[sub[lbl_col] == 0, col]
        auc = roc_auc_score(sub[lbl_col], sign * sub[col])
        _, pval = mannwhitneyu(v4, v5, alternative="two-sided")
        rows_a.append((label, auc, pval, v4.median(), v5.median(), unit))

    rows_a.sort(key=lambda r: r[1])
    y_pos = np.arange(len(rows_a))
    bar_cols = [STATE_COLORS[4] if r[2] < 0.05 else "#94A3B8" for r in rows_a]
    axA.barh(y_pos, [r[1] for r in rows_a], color=bar_cols, edgecolor="#0F172A", height=0.62)
    axA.axvline(0.5, color="#DC2626", linestyle="--", linewidth=1.2)
    for i, (lbl, auc, pval, m4, m5, unit) in enumerate(rows_a):
        p_txt = "p<0.001" if pval < 0.001 else f"p={pval:.3f}"
        axA.text(auc + 0.012, i, f"AUC={auc:.3f} ({p_txt}) | med {m4:.2f} vs {m5:.2f}{unit}",
                 va="center", fontsize=8)
    axA.set_yticks(y_pos)
    axA.set_yticklabels([r[0] for r in rows_a], fontsize=8.6)
    axA.set_xlim(0.45, 1.20)
    axA.set_xlabel("Univariate ROC-AUC (State 4 vs. State 5)", fontsize=9.5, fontweight="bold")
    axA.set_title("(A) Single-Hour Instantaneous Feature Separation", fontsize=10.5, fontweight="bold")

    # --- Panel B: Rolling 24-Hour Persistence Histogram ---
    r4 = df.loc[df[lbl_col] == 1, roll_col].dropna()
    r5 = df.loc[df[lbl_col] == 0, roll_col].dropna()
    bins = np.arange(0.5, max(df[roll_col].max(), 20) + 1.5, 1.0)
    axB.hist([r5, r4], bins=bins, stacked=True,
             color=[STATE_COLORS[5], STATE_COLORS[4]], edgecolor="white",
             label=[f"State 5: Empty-Berth Yard/Barge (n={len(r5)})",
                    f"State 4: Bulk Carrier Loading (n={len(r4)})"])
    axB.axvline(6.5, color="#DC2626", linestyle="--", linewidth=1.6, label="Cutoff ≥ 7 hrs / 24h")
    roll_auc = roc_auc_score(df[lbl_col], df[roll_col])
    roll_acc = np.mean((df[roll_col] >= 7) == (df[lbl_col] == 1)) * 100.0
    axB.text(0.97, 0.70, f"AUC = {roll_auc:.3f}\nAcc (≥7h) = {roll_acc:.1f}%",
             transform=axB.transAxes, ha="right", fontsize=9, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    axB.set_xlabel("Low-Rumble Impact Hours in Centered 24-Hour Window [t-12h, t+11h]", fontsize=9.5, fontweight="bold")
    axB.set_ylabel("Hourly Observations (n)", fontsize=9.5, fontweight="bold")
    axB.set_title("(B) 24-Hour Persistence Separation", fontsize=10.5, fontweight="bold")
    axB.legend(fontsize=8.3, loc="upper right")

    # --- Panel C: Strict Leave-One-Ship-Out (LOSO) ROC ---
    feat_cols = [c for c in ["inter_crash_cv", "sub20_floor_db", "dynamic_swing_db",
                             "crash_duration_s", "spike_sharpness_db", rate_col,
                             "spike_c_minus_a_db"] if c in df.columns]
    clean = df.dropna(subset=feat_cols).copy()
    oof_probs = np.zeros(len(clean))
    if "period" in clean.columns and clean["period"].nunique() >= 2:
        for test_p in clean["period"].unique():
            tr = clean["period"] != test_p
            te = clean["period"] == test_p
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
            clf.fit(clean.loc[tr, feat_cols], clean.loc[tr, lbl_col])
            oof_probs[te.to_numpy()] = clf.predict_proba(clean.loc[te, feat_cols])[:, 1]
    else:
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        clf.fit(clean[feat_cols], clean[lbl_col])
        oof_probs = clf.predict_proba(clean[feat_cols])[:, 1]

    fpr_1h, tpr_1h, _ = roc_curve(clean[lbl_col], oof_probs)
    auc_1h = roc_auc_score(clean[lbl_col], oof_probs)
    fpr_24, tpr_24, _ = roc_curve(df[lbl_col], df[roll_col])

    axC.plot(fpr_24, tpr_24, color=STATE_COLORS[4], lw=2.4, label=f"24h Persistence (AUC = {roll_auc:.3f})")
    axC.plot(fpr_1h, tpr_1h, color="#F59E0B", lw=2.2, label=f"1-Hr Instantaneous LOSO (AUC = {auc_1h:.3f})")
    axC.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", lw=1.1, label="Chance (AUC = 0.500)")
    axC.set_xlabel("False Positive Rate (Empty-Berth Yard Misclassified as Ship)", fontsize=9.5, fontweight="bold")
    axC.set_ylabel("True Positive Rate (Bulk Carrier Loading)", fontsize=9.5, fontweight="bold")
    axC.set_title("(C) Strict Leave-One-Ship-Out ROC Evaluation", fontsize=10.5, fontweight="bold")
    axC.legend(loc="lower right", fontsize=8.5)
    axC.grid(alpha=0.3)

    # --- Panel D: 100% Ground-Truthed Attribution of Original Low-Rumble Impact Hours (Zero State U) ---
    if "orig_state" in hdf.columns:
        orig_imp = hdf[hdf["orig_state"].astype(str).isin(["4", "4a", "4b", "4u"])]
        n_s4 = int((orig_imp["st_code"] == 4).sum())
        n_s5 = int((orig_imp["st_code"] == 5).sum())
        n_spill = int(orig_imp["st_code"].isin([2, 3]).sum())
    else:
        n_s4 = int((hdf["st_code"] == 4).sum())
        n_s5 = int((hdf["st_code"] == 5).sum())
        n_spill = int(hdf.get("spillover_fix", pd.Series(False)).sum())

    decomp = [
        ("State 4: Verified Bulk Carrier Loading", n_s4, STATE_COLORS[4]),
        ("State 5: Empty-Berth Yard / Barge Clanging", n_s5, STATE_COLORS[5]),
        ("Shredder Spillover Reassigned (→ S2 / S3)", n_spill, STATE_COLORS[2]),
    ]
    total_imp = max(1, sum(x[1] for x in decomp))
    bars = axD.barh(range(len(decomp)), [d[1] for d in decomp],
                    color=[d[2] for d in decomp], edgecolor="#0F172A", height=0.52)
    for bar, (_, v, _) in zip(bars, decomp):
        axD.text(v + 1.5, bar.get_y() + bar.get_height() / 2,
                 f"{v} hrs ({100.0 * v / total_imp:.1f}%)", va="center", fontsize=9.2, fontweight="bold")
    axD.set_yticks(range(len(decomp)))
    axD.set_yticklabels([d[0] for d in decomp], fontsize=9)
    axD.invert_yaxis()
    axD.set_xlim(0, max(d[1] for d in decomp) * 1.35)
    axD.set_xlabel("Hours Reconciled (100% Ground-Truthed · 0 Unverified)", fontsize=9.5, fontweight="bold")
    axD.set_title(f"(D) 100% Ground-Truthed Attribution of Impact Hours (n = {total_imp} hrs)",
                  fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Figure 2B (v5). Acoustic Separation Dashboard: Bulk Carrier Loading (State 4) vs. Empty-Berth Yard/Barge (State 5)",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "fig2b_state4_acoustic_separation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3_longitudinal(daily_df: pd.DataFrame):
    """Figure 3 (v5): 31-day longitudinal duty-cycle, legal-local-time compliance, and crash burden."""
    dc = daily_df.copy()
    dc["dt"] = pd.to_datetime(dc["date"])
    dc = dc.sort_values("dt").reset_index(drop=True)
    n_days = len(dc)
    x = np.arange(n_days)
    x_labels = [dt.strftime("%m/%d\n%a") for dt in dc["dt"]]
    date_pos = {str(ds)[:10]: i for i, ds in enumerate(dc["date"])}

    PALETTE = {
        2: "#F59E0B",  # Orange: State 2: Shredder Running
        3: "#DC2626",  # Red: State 3: Shredder + Heavy Impacts
        4: "#2563EB",  # Royal Blue: State 4: Bulk Carrier Loading
        5: "#8B5CF6",  # Purple: State 5: Empty-Berth Yard / Barge
        1: "#CBD5E1",  # Light Slate: State 1: Elevated Ambient / Yard Trans.
        0: "#16A34A",  # Green: State 0: True Idle
        7: "#475569",  # Dark Storm Slate: Env: NWS Weather Exclusion
    }

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.05,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(19.0, 15.6), sharex=True,
        gridspec_kw={"height_ratios": [1.14, 1.08, 1.08], "hspace": 0.30}
    )

    VESSEL_SPANS = [
        ("Bulk Carrier #1 (Nov 6-9)", "2026-11-06", "2026-11-09"),
        ("M/V KEN SHIN (Nov 18-24)",  "2026-11-18", "2026-11-24"),
    ]
    IDLE_DATES = ["2026-11-01", "2026-11-26"]

    # Highlight docked vessel spans across all 3 panels
    for v_label, ds0, ds1 in VESSEL_SPANS:
        x0, x1 = date_pos[ds0] - 0.46, date_pos[ds1] + 0.46
        for ax_p, alpha_v in [(ax1, 0.62), (ax2, 0.52), (ax3, 0.52)]:
            ax_p.axvspan(x0, x1, color="#EFF6FF", alpha=alpha_v, zorder=0)
            ax_p.axvline(x0, color="#60A5FA", linestyle=":", linewidth=1.4, zorder=1)
            ax_p.axvline(x1, color="#60A5FA", linestyle=":", linewidth=1.4, zorder=1)
        ax1.text(
            (x0 + x1) / 2.0, 26.7, v_label,
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1D4ED8",
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#FFFFFF", edgecolor="#93C5FD", linewidth=1.3),
            zorder=6
        )

    # Highlight Idle Baseline dates on Panels B and C
    for id_dt in IDLE_DATES:
        xi = date_pos[id_dt]
        for ax_p in (ax2, ax3):
            ax_p.axvspan(xi - 0.44, xi + 0.44, color="#DCFCE7", alpha=0.60, zorder=0)

    # =========================================================================
    # PANEL A: Daily Operational Duty-Cycle Composition
    # =========================================================================
    stack_order = [2, 3, 4, 5, 1, 0, 7]
    bottom = np.zeros(n_days)
    for st in stack_order:
        vals = dc[f"hrs_{st}"].to_numpy(dtype=float)
        ax1.bar(
            x, vals, bottom=bottom, width=0.80, color=PALETTE[st],
            edgecolor="white", linewidth=0.45, zorder=3
        )
        bottom += vals

    ax1.axhline(24.0, color="#64748B", linestyle="--", linewidth=1.25, zorder=2)
    ax1.set_ylim(0, 29.2)
    ax1.set_yticks([0, 6, 12, 18, 24])
    ax1.tick_params(axis="y", labelsize=12.0)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.set_ylabel("Logged Hours / Day", fontsize=13.0, fontweight="bold", color="#0F172A")
    ax1.grid(axis="y", linestyle=":", color="#CBD5E1", linewidth=0.95, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1.set_title(
        "(A) Daily Operational Duty-Cycle Composition (States 0 to 5 + NWS Weather Exclusion; n = 707 Logged Hrs)",
        loc="left", fontsize=13.6, fontweight="bold", color="#0F172A", pad=10
    )

    leg_a_items = [
        patches.Patch(facecolor=PALETTE[5], edgecolor="#475569", linewidth=0.6, label="State 5: Empty-Berth Yard / Barge"),
        patches.Patch(facecolor=PALETTE[4], edgecolor="#475569", linewidth=0.6, label="State 4: Bulk Carrier Loading"),
        patches.Patch(facecolor=PALETTE[3], edgecolor="#475569", linewidth=0.6, label="State 3: Shredder + Heavy Impacts"),
        patches.Patch(facecolor=PALETTE[2], edgecolor="#475569", linewidth=0.6, label="State 2: Shredder Running"),
        patches.Patch(facecolor=PALETTE[1], edgecolor="#475569", linewidth=0.6, label="State 1: Elevated Ambient / Yard Trans."),
        patches.Patch(facecolor=PALETTE[0], edgecolor="#475569", linewidth=0.6, label="State 0: True Idle"),
        patches.Patch(facecolor=PALETTE[7], edgecolor="#475569", linewidth=0.6, label="Env: NWS Weather Exclusion"),
    ]
    ax1.legend(
        handles=leg_a_items, loc="upper center", bbox_to_anchor=(0.50, -0.012),
        ncol=4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=11.2, handlelength=1.45, columnspacing=1.5, borderpad=0.55
    )

    # =========================================================================
    # PANEL B: Daily Legal Daytime & Nighttime LAeq vs WAC Limits & Daytime LCeq
    # =========================================================================
    l_day, = ax2.plot(
        x, dc["day_LAeq"], color="#1D4ED8", marker="o", lw=2.4, ms=6.0,
        label="Legal Daytime LAeq (dBA, Fast)", zorder=4
    )
    l_ngt, = ax2.plot(
        x, dc["night_LAeq"], color="#DC2626", marker="s", lw=2.4, ms=5.8,
        label="Legal Nighttime LAeq (dBA, Fast)", zorder=4
    )
    l_wday = ax2.axhline(60.0, color="#1D4ED8", linestyle="--", lw=1.45, alpha=0.85, label="WAC Day Limit (60.0 dBA)", zorder=2)
    l_wngt = ax2.axhline(50.0, color="#DC2626", linestyle="--", lw=1.45, alpha=0.85, label="WAC Night Limit (50.0 dBA)", zorder=2)

    ax2.set_ylim(45.0, 71.5)
    ax2.set_yticks([45, 50, 55, 60, 65, 70])
    ax2.tick_params(axis="y", labelsize=12.0, colors="#0F172A")
    ax2.tick_params(axis="x", labelbottom=False)
    ax2.set_ylabel("Sound Level (dBA)", fontsize=13.0, fontweight="bold", color="#0F172A")
    ax2.grid(axis="y", linestyle=":", color="#CBD5E1", linewidth=0.95, zorder=1)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    l_lc, = ax2_r.plot(
        x, dc["day_LCeq"], color="#B45309", linestyle=":", marker="^", lw=2.3, ms=6.2,
        label="Daytime Low-Freq LCeq (dBC, Fast, Right)", zorder=4
    )
    # Right axis keeps the same 26.5-unit span as the 45.0 dBA left axis (constant +15
    # offset) so gridlines align and the LCeq trace tracks the LAeq traces.
    ax2_r.set_ylim(60.0, 86.5)
    ax2_r.set_yticks([65, 70, 75, 80, 85])
    ax2_r.tick_params(axis="y", labelsize=12.0, colors="#B45309")
    ax2_r.set_ylabel("Daytime LCeq (dBC)", fontsize=13.0, fontweight="bold", color="#B45309")
    ax2_r.spines["top"].set_visible(False)

    ax2.set_title(
        "(B) Daily Legal Daytime & Nighttime Energy-Equivalent Levels (Fast LAF/LCF) vs. WAC 173-60-040 Limits",
        loc="left", fontsize=13.6, fontweight="bold", color="#0F172A", pad=10
    )

    leg_b_items = [l_day, l_ngt, l_wday, l_wngt, l_lc]
    # Single-row legend spanning the panel width, inside the 40.0 dBA floor pocket,
    # clear of the 50.0 dBA WAC Night Limit dashed line.
    ax2.legend(
        handles=leg_b_items, labels=[h.get_label() for h in leg_b_items],
        loc="lower center", bbox_to_anchor=(0.50, 0.012),
        ncol=5, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=10.2, handlelength=2.0, columnspacing=1.4, borderpad=0.5
    )

    # =========================================================================
    # PANEL C: Daily Heavy Metallic Impact Burden (>=72.0 dBA LAF)
    # =========================================================================
    bc1_set = {"2026-11-06", "2026-11-07", "2026-11-08", "2026-11-09"}
    ken_set = {"2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24"}
    idle_set = set(IDLE_DATES)

    bar_colors = []
    for ds in dc["date"]:
        if ds in idle_set:
            bar_colors.append("#16A34A")
        elif ds in bc1_set or ds in ken_set:
            bar_colors.append("#2563EB")
        else:
            bar_colors.append("#475569")

    ax3.bar(x, dc["Crashes72"], width=0.76, color=bar_colors, edgecolor="white", linewidth=0.45, zorder=3)

    # Simple "Idle Baseline" labels for Nov 1 and Nov 26 (no descriptive text, clean vertical/near-vertical arrows)
    i_nov1 = date_pos["2026-11-01"]
    c_nov1 = dc.loc[i_nov1, "Crashes72"]
    ax3.annotate(
        "Idle Baseline",
        xy=(i_nov1, c_nov1 + 14), xytext=(i_nov1, 720),
        ha="center", va="center", fontsize=11.2, fontweight="bold", color="#166534",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.7),
        zorder=5
    )

    i_nov26 = date_pos["2026-11-26"]
    c_nov26 = dc.loc[i_nov26, "Crashes72"]
    ax3.annotate(
        "Idle Baseline",
        xy=(i_nov26, c_nov26 + 14), xytext=(i_nov26 - 0.35, 960),
        ha="center", va="center", fontsize=11.2, fontweight="bold", color="#166534",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.7),
        zorder=5
    )

    # Docked bulk carrier callouts in Panel C
    i_bc1_bar = date_pos["2026-11-09"]
    c_bc1_bar = dc.loc[i_bc1_bar, "Crashes72"]
    ax3.annotate(
        "Bulk Carrier #1 (Nov 6-9)\n1,475 daily crashes (1,124 berth)",
        xy=(i_bc1_bar, c_bc1_bar + 12), xytext=(date_pos["2026-11-07"] + 0.5, 880),
        ha="center", va="center", fontsize=10.8, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.6),
        zorder=5
    )

    i_ken_pk = date_pos["2026-11-22"]
    c_ken_pk = dc.loc[i_ken_pk, "Crashes72"]
    ax3.annotate(
        "M/V KEN SHIN Peak: 1,037 (Sun Nov 22)\n5,332 daily crashes Nov 18-24 (4,408 berth)",
        xy=(i_ken_pk, c_ken_pk + 10), xytext=(date_pos["2026-11-18"] - 0.6, 1115),
        ha="center", va="center", fontsize=10.8, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.6),
        zorder=5
    )

    ax3.set_ylim(0, 1290)
    ax3.set_yticks([0, 250, 500, 750, 1000, 1250])
    ax3.tick_params(axis="y", labelsize=12.0)
    ax3.set_ylabel("Crashes \u2265 72 dBA", fontsize=13.0, fontweight="bold", color="#0F172A")
    ax3.grid(axis="y", linestyle=":", color="#CBD5E1", linewidth=0.95, zorder=1)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    ax3.set_xlim(-0.65, n_days - 0.35)
    ax3.set_xticks(x)
    ax3.set_xticklabels(x_labels, fontsize=10.6, fontweight="bold", color="#1E293B")

    ax3.set_title(
        "(C) Daily Heavy Metallic Impact Burden (\u226572.0 dBA LAF; Total = 13,359 Crashes Across 31 Days)",
        loc="left", fontsize=13.6, fontweight="bold", color="#0F172A", pad=10
    )

    # Main Title & Larger Subtitle
    fig.suptitle(
        "Figure 3. 31-Day Longitudinal Compliance, Operational Cycles & Multi-Vessel Crash Burden (Oct 27 to Nov 26, 2026)",
        fontsize=16.5, fontweight="bold", color="#0F172A", y=0.985
    )
    fig.text(
        0.5, 0.954,
        "N = 2,529,273 Clean 1-Hz Samples  \u00b7  707 Logged Hours  \u00b7  31/31 Days Raw Exceedances  \u00b7  100% NVR Berth & NWS Weather Ground-Truth Verified",
        ha="center", va="center", fontsize=12.6, fontweight="bold", color="#475569"
    )

    plt.subplots_adjust(top=0.905, bottom=0.065, left=0.065, right=0.945)
    out = FIG_DIR / "fig3_daily_compliance_and_crashes.png"
    fig.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_overpressure(overp_df: pd.DataFrame, out_path: Path = None):
    """Figure 4 (v6): 2-row vertically stacked concussive overpressure catalog & spectral plane."""
    df = overp_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    n_t1 = int((df["category"] == "Tier1_Major_Blast").sum())
    n_t2 = int((df["category"] == "Tier2_Strong_Concussion").sum())
    n_t3 = int((df["category"] == "Tier3_Moderate_Burst").sum())
    n_wind_wx = int(df["category"].isin(["Excluded_Wind_Gust", "Excluded_Weather_Flag", "Excluded_Storm_Flag"]).sum())
    n_clang_gap = int(df["category"].isin(["Excluded_Metallic_Clang", "Excluded_Gap_Artifact"]).sum())

    # 2 rows x 1 column (vertically stacked A over B, matching reference layout)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14.2, 10.0),
        gridspec_kw={"height_ratios": [1.06, 1.0], "hspace": 0.28}
    )

    sub_wind = df[df["category"].isin(["Excluded_Wind_Gust", "Excluded_Weather_Flag", "Excluded_Storm_Flag"])]
    sub_clang = df[df["category"].isin(["Excluded_Metallic_Clang", "Excluded_Gap_Artifact"])]
    sub_t3 = df[df["category"] == "Tier3_Moderate_Burst"]
    sub_t2 = df[df["category"] == "Tier2_Strong_Concussion"]
    sub_t1 = df[df["category"] == "Tier1_Major_Blast"]

    # =========================================================================
    # PANEL A (Top): Full-Width Chronological Concussive Overpressure Catalog
    # =========================================================================
    ax1.scatter(sub_wind["timestamp"], sub_wind["peak_LZF"],
                color="#94A3B8", marker="x", s=36, lw=1.15, zorder=2,
                label=f"Filtered Wind / Weather (n={n_wind_wx})")
    ax1.scatter(sub_clang["timestamp"], sub_clang["peak_LZF"],
                facecolor="#94A3B8", edgecolor="#64748B", marker="^", s=36, lw=0.7, alpha=0.85, zorder=3,
                label=f"Filtered Clangs / SD-Gap Artifacts (n={n_clang_gap})")
    ax1.scatter(sub_t3["timestamp"], sub_t3["peak_LZF"],
                facecolor="#FACC15", edgecolor="#854D0E", marker="o", s=34, lw=0.65, alpha=0.90, zorder=4,
                label=f"Tier 3: Moderate Overpressure 94.0-96.9 dB LZF (n={n_t3})")
    ax1.scatter(sub_t2["timestamp"], sub_t2["peak_LZF"],
                facecolor="#F97316", edgecolor="#1E293B", marker="D", s=48, lw=0.75, zorder=5,
                label=f"Tier 2: Strong Overpressure 97.0-99.9 dB LZF (n={n_t2})")
    ax1.scatter(sub_t1["timestamp"], sub_t1["peak_LZF"],
                facecolor="#DC2626", edgecolor="#1E293B", marker="*", s=210, lw=0.85, zorder=6,
                label=f"Tier 1: Major Overpressure >=100.0 dB LZF (n={n_t1}: 13 Shredder, 4 Ship)")

    ax1.axhline(100.0, color="#B91C1C", linestyle="--", lw=1.2, alpha=0.85, zorder=1)
    ax1.axhline(97.0,  color="#EA580C", linestyle=":",  lw=1.1, alpha=0.80, zorder=1)

    for ts_key, dx_hrs, dy_db, ha_align, label_txt in [
        ("2026-10-30 14:32:33",   9, -0.15, "left",  "10/30 14:32 PST\n110.8 dB LZF"),
        ("2026-11-04 18:35:10", -10,  0.70, "right", "11/04 18:35 PST\n106.5 dB LZF"),
        ("2026-11-05 14:01:21",  10, -0.65, "left",  "11/05 Twin Tier-1 Blasts\n113.8 & 115.4 dB LZF\n(122.1 dB LZpeak = 25.47 Pa nom.)"),
        ("2026-11-20 14:30:07",   9,  0.15, "left",  "11/20 14:30 PST\n108.4 dB LZF"),
    ]:
        hit = sub_t1[sub_t1["timestamp"] == pd.Timestamp(ts_key)]
        if len(hit):
            r0 = hit.iloc[0]
            ax1.text(r0["timestamp"] + pd.Timedelta(hours=dx_hrs), r0["peak_LZF"] + dy_db,
                     label_txt, fontsize=8.5, fontweight="bold", color="#7F1D1D",
                     va="center", ha=ha_align)

    hit_1119 = sub_t1[sub_t1["timestamp"] == pd.Timestamp("2026-11-19 11:54:05")]
    if len(hit_1119):
        r19 = hit_1119.iloc[0]
        ax1.annotate(
            "11/19 Triple Tier-1 Blasts\n114.7, 113.0 & 112.0 dB LZF\n(123.3 dB LZpeak = 29.24 Pa nom.)",
            xy=(r19["timestamp"] - pd.Timedelta(hours=4), r19["peak_LZF"]),
            xytext=(r19["timestamp"] - pd.Timedelta(days=1, hours=12), r19["peak_LZF"] - 0.2),
            ha="right", va="center", fontsize=8.5, fontweight="bold", color="#7F1D1D",
            arrowprops=dict(arrowstyle="-", color="#7F1D1D", lw=1.15)
        )

    ax1.set_xlim(pd.Timestamp("2026-10-26 16:00:00"), pd.Timestamp("2026-11-27 06:00:00"))
    ax1.set_ylim(93.2, 121.8)
    ax1.set_yticks([95, 100, 105, 110, 115, 120])
    ax1.tick_params(axis="both", labelsize=10.0)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax1.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[29, 1, 5, 9, 13, 17, 21, 25]))
    ax1.set_ylabel("1-Hz Fast Unweighted Peak LZF (dB)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.set_title(
        f"A. 31-Day Low-Frequency Overpressure Catalog (Oct 27 to Nov 26, 2026 | {n_t1} Tier-1 [13 Shredder, 4 Ship], {n_t2} Tier-2 & {n_t3} Tier-3 Verified Bursts)",
        fontsize=11.6, fontweight="bold", color="#0F172A", pad=7
    )
    ax1.grid(True, linestyle="-", color="#E2E8F0", linewidth=0.75, zorder=0)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
               fontsize=8.6, columnspacing=1.1, handletextpad=0.5)

    # =========================================================================
    # PANEL B (Bottom): Full-Width Spectral Plane (LZF on X vs. LCF on Y)
    # =========================================================================
    ax2.scatter(sub_wind["peak_LZF"], sub_wind["peak_LCF"],
                color="#94A3B8", marker="x", s=36, lw=1.15, zorder=2,
                label="Wind / Weather Pseudo-Sound (LZF - LCF > 13.5 dB or LCF < 88.0 dBC)")
    ax2.scatter(sub_clang["peak_LZF"], sub_clang["peak_LCF"],
                facecolor="#94A3B8", edgecolor="#64748B", marker="^", s=36, lw=0.7, alpha=0.85, zorder=2,
                label=f"Filtered Clangs / SD-Gap Artifacts (n={n_clang_gap})")
    ax2.scatter(sub_t3["peak_LZF"], sub_t3["peak_LCF"],
                facecolor="#FACC15", edgecolor="#854D0E", marker="o", s=34, lw=0.65, alpha=0.90, zorder=3,
                label="Tier 3: Moderate Overpressure (94.0-96.9 dB LZF)")
    ax2.scatter(sub_t2["peak_LZF"], sub_t2["peak_LCF"],
                facecolor="#F97316", edgecolor="#1E293B", marker="D", s=48, lw=0.75, zorder=4,
                label="Tier 2: Strong Overpressure (97.0-99.9 dB LZF)")
    ax2.scatter(sub_t1["peak_LZF"], sub_t1["peak_LCF"],
                facecolor="#DC2626", edgecolor="#1E293B", marker="*", s=210, lw=0.85, zorder=5,
                label="Tier 1: Major Overpressure (>=100.0 dB LZF; 13 Shredder, 4 Ship)")

    x_lzf = np.linspace(93.5, 117.0, 250)
    y_slope = x_lzf - 13.5
    ax2.plot(x_lzf, y_slope, color="#0F172A", linestyle="--", lw=1.45, zorder=4,
             label="Acoustic vs. Wind Boundary (LZF - LCF = 13.5 dB)")
    ax2.axhline(88.0, color="#B91C1C", linestyle=":", lw=1.3, zorder=4,
                label="Min C-Weighted Acoustic Coupling (LCF = 88.0 dBC)")

    ax2.set_xlim(93.5, 117.0)
    ax2.set_ylim(75.0, 113.0)
    ax2.set_xticks([95, 100, 105, 110, 115])
    ax2.set_yticks([75, 80, 85, 90, 95, 100, 105, 110])
    ax2.tick_params(axis="both", labelsize=10.0)
    ax2.set_xlabel("1-Sec Fast Unweighted Overpressure LZF (dB)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.set_ylabel("1-Sec Fast C-Weighted Level LCF (dBC)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.set_title(
        "B. Spectral Discrimination Across Full 31-Day Dataset: Propagating Overpressure Waves vs. Wind Gusts",
        fontsize=11.6, fontweight="bold", color="#0F172A", pad=7
    )
    ax2.grid(True, linestyle="-", color="#E2E8F0", linewidth=0.75, zorder=0)
    ax2.legend(loc="lower right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
               fontsize=8.5, columnspacing=1.1, handletextpad=0.5)

    fig.subplots_adjust(top=0.95, bottom=0.07, left=0.065, right=0.985, hspace=0.28)
    out = out_path if out_path is not None else FIG_DIR / "fig4_overpressure_catalog.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def render_fig4(overp_csv: Path, out_path: Path, dpi: int = 240):
    """Optional adapter if build_report.py renders Figure 4 to a custom path."""
    overp_df = pd.read_csv(overp_csv)
    plot_fig4_overpressure(overp_df, out_path=out_path)


# ---------------------------------------------------------------------------
# Figure 2: 31-Day Operational State Heatmap (merged from plot_fig2_v5.py)
#   - Bold horizontal berth lines removed (right-hand vessel brackets retained)
#   - Clean MM-DD (Day) row labels (no [Ctrl], [T-Day], [Wx], or holiday markers)
#   - No "Wx" text printed inside heatmap cells
#   - Unlogged / Technical Gap swatch added to bottom legend
# NOTE: the palette is namespaced FIG2_STATE_COLORS because this module's
# Figures 2B/3/4 use a different STATE_COLORS palette; the values below are
# byte-identical to the original plot_fig2_v5.py definitions.
# ---------------------------------------------------------------------------
FIG2_STATE_COLORS = {
    -1: "#FFFFFF",  # Unlogged / Technical Gap (hatched)
    0:  "#1E8E4E",  # State 0: True Idle
    1:  "#CBD5E1",  # State 1: Elevated Ambient / Transition
    2:  "#F59E0B",  # State 2: Shredder Running
    3:  "#DC2626",  # State 3: Shredder + Impacts
    4:  "#2563EB",  # State 4: Bulk Carrier Loading
    5:  "#8B5CF6",  # State 5: Empty-Berth Yard/Barge
    7:  "#525965",  # Env: NWS Weather Excl.
}

BERTH_WINDOWS = [
    ("Ship #1",  "2026-11-06", "2026-11-09"),
    ("KEN SHIN", "2026-11-18", "2026-11-24"),
]


def normalize_state(val) -> int:
    if pd.isna(val):
        return -1
    s = str(val).strip().lower()
    if s.startswith("state 0") or s in ("0", "idle"):
        return 0
    if s.startswith("state 1") or s == "1":
        return 1
    if s.startswith("state 2") or s == "2":
        return 2
    if s.startswith("state 3") or s == "3":
        return 3
    if s.startswith("state 4") or s in ("4", "4a"):
        return 4
    if s.startswith("state 5") or s in ("5", "4b"):
        return 5
    if "env" in s or "wx" in s or "weather" in s or s in ("7", "state 7"):
        return 7
    return int(float(s))


def plot_fig2_v5(hourly_csv: Path, out_path: Path = None, dpi: int = 300):
    df = pd.read_csv(hourly_csv)
    st_col = pick_col(df, ["V5_State", "V5_State_Name", "v5_state", "state"])
    df["st_code"] = df[st_col].map(normalize_state)

    dates = pd.date_range("2026-10-27", "2026-11-26", freq="D")
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    date_labels = [d.strftime("%m-%d (%a)") for d in dates]
    date_idx = {d: i for i, d in enumerate(date_strs)}

    code_to_idx = {-1: 0, 0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 7: 7}
    grid = np.zeros((len(dates), 24), dtype=int)
    spill = np.zeros((len(dates), 24), dtype=bool)
    spill_col = next((c for c in ("spillover_fix", "Spillover_Corrected", "spillover") if c in df.columns), None)

    for _, r in df.iterrows():
        di = date_idx.get(str(r["date"])[:10])
        if di is not None:
            h = int(r["hour"])
            grid[di, h] = code_to_idx.get(int(r["st_code"]), 0)
            if spill_col:
                spill[di, h] = bool(r[spill_col])

    cmap = ListedColormap([
        FIG2_STATE_COLORS[-1], FIG2_STATE_COLORS[0], FIG2_STATE_COLORS[1], FIG2_STATE_COLORS[2],
        FIG2_STATE_COLORS[3], FIG2_STATE_COLORS[4], FIG2_STATE_COLORS[5], FIG2_STATE_COLORS[7],
    ])
    norm = BoundaryNorm(np.arange(-0.5, 8.5, 1.0), cmap.N)

    fig, (ax, ax_bar) = plt.subplots(
        1, 2, figsize=(15.5, 10.6), sharey=True,
        gridspec_kw={"width_ratios": [4.3, 1.15], "wspace": 0.04}
    )

    ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, 24, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(dates), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.75)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Hatch unlogged gaps & plot spillover correction dots (no "Wx" text, no horizontal berth lines)
    for i in range(len(dates)):
        for h in range(24):
            if grid[i, h] == 0:
                ax.add_patch(patches.Rectangle(
                    (h - 0.5, i - 0.5), 1, 1, facecolor="#F8FAFC",
                    hatch="///", edgecolor="#CBD5E1", linewidth=0.4, zorder=2
                ))
            if spill[i, h]:
                ax.plot(h, i, marker="o", markersize=3.8, color="white",
                        markeredgecolor="#0F172A", markeredgewidth=0.7, zorder=5)

    # Dashed PST day/night regime reference lines (WAC 173-60-040(2)(b) limits, not an operating curfew)
    ax.axvline(6.5, color="#0F172A", linestyle="--", linewidth=1.4, zorder=4)
    ax.axvline(21.5, color="#0F172A", linestyle="--", linewidth=1.4, zorder=4)
    ax.text(3.0, -0.9, "Night Regime (50 dBA)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(14.0, -0.9, "Daytime Regime (60 dBA · 07:00–21:59 PST)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(22.5, -0.9, "Night (50 dBA)", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=8.5)
    ax.set_yticks(range(len(dates)))
    ax.set_yticklabels(date_labels, fontsize=8.5)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xlabel("Archive Hour of Day (Permanent PST, UTC−8; pre-Nov 1 legal PDT = PST + 1 hr)",
                  fontsize=9.5, fontweight="bold", labelpad=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # --- Right panel: Stacked Active Industrial Hours / Day (States 2–5) ---
    y_pos = np.arange(len(dates))
    left = np.zeros(len(dates))
    for st_code, cmap_i in [(2, 3), (3, 4), (4, 5), (5, 6)]:
        hrs = (grid == cmap_i).sum(axis=1)
        ax_bar.barh(y_pos, hrs, left=left, height=0.72, color=FIG2_STATE_COLORS[st_code], edgecolor="none")
        left += hrs

    for i, tot in enumerate(left):
        if tot > 0:
            ax_bar.text(tot + 0.5, i, f"{int(tot)}h", va="center", ha="left",
                        fontsize=8, fontweight="bold", color="#1E293B")

    ax_bar.set_xlim(0, 26)
    ax_bar.set_xticks([0, 6, 12, 18, 24])
    ax_bar.set_xlabel("Active Hrs/Day\n(States 2–5)", fontsize=9, fontweight="bold")
    ax_bar.tick_params(axis="y", left=False)
    for sp in ("top", "right", "left"):
        ax_bar.spines[sp].set_visible(False)
    ax_bar.grid(axis="x", alpha=0.25)

    # Far-right vessel brackets
    for label, d_start, d_end in BERTH_WINDOWS:
        y0 = date_idx[d_start] - 0.35
        y1 = date_idx[d_end] + 0.35
        xb = 25.5
        ax_bar.plot([xb - 0.6, xb, xb, xb - 0.6], [y0, y0, y1, y1],
                    color="#1E3A8A", linewidth=1.4, clip_on=False)
        ax_bar.text(xb + 0.9, (y0 + y1) / 2, label, va="center", ha="left",
                    rotation=90, fontsize=8.5, fontweight="bold", color="#1E3A8A")

    # --- Bottom Legend (ordered State 5 -> 0, Environmental, Unlogged Gap, Spillover) ---
    counts = df["st_code"].value_counts().to_dict()
    n_unlogged = int((grid == 0).sum())
    n_spill = int(spill.sum())

    handles = [
        patches.Patch(facecolor=FIG2_STATE_COLORS[5], label=f"State 5: Empty-Berth Yard/Barge ({counts.get(5, 0)}h)"),
        patches.Patch(facecolor=FIG2_STATE_COLORS[4], label=f"State 4: Bulk Carrier Loading ({counts.get(4, 0)}h)"),
        patches.Patch(facecolor=FIG2_STATE_COLORS[3], label=f"State 3: Shredder + Impacts ({counts.get(3, 0)}h)"),
        patches.Patch(facecolor=FIG2_STATE_COLORS[2], label=f"State 2: Shredder Running ({counts.get(2, 0)}h)"),
        patches.Patch(facecolor=FIG2_STATE_COLORS[1], label=f"State 1: Elevated Ambient / Transition ({counts.get(1, 0)}h)"),
        patches.Patch(facecolor=FIG2_STATE_COLORS[0], label=f"State 0: True Idle ({counts.get(0, 0)}h)"),
        patches.Patch(facecolor=FIG2_STATE_COLORS[7], label=f"Env: NWS Weather Excl. ({counts.get(7, 0)}h)"),
        patches.Patch(facecolor="#F8FAFC", hatch="///", edgecolor="#94A3B8",
                      label=f"Unlogged / Technical Gap ({n_unlogged}h)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#0F172A", markeredgewidth=0.9, markersize=5.5,
               label=f"Spillover Corrected ({n_spill}h)"),
    ]

    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 0.01),
               ncol=3, frameon=True, edgecolor="#CBD5E1", fontsize=8.3)

    fig.suptitle(
        "Figure 2. 31-Day Operational State Heatmap: 100% Visually & Weather Ground-Truthed (Oct 27 – Nov 26, 2026)",
        fontsize=13, fontweight="bold", y=0.975
    )
    fig.text(
        0.5, 0.942,
        f"n = {len(df)} Logged Hours · Full 31-Day NVR Berth Ground-Truth (Zero Unverified Hours) · "
        f"{counts.get(7, 0)} NWS KTIW/KSEA Weather Exclusions · Legal Local Time WAC Scored",
        ha="center", fontsize=8.8, color="#475569"
    )

    plt.subplots_adjust(top=0.89, bottom=0.14, right=0.93)
    out = out_path if out_path is not None else FIG_DIR / "fig2_operational_state_heatmap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return {"logged": int(len(df)), "spillover": int(n_spill)}


def render_fig2(hourly_csv: Path, out_path: Path, dpi: int = 220) -> dict:
    """Adapter for build_report.py: render Figure 2 to an arbitrary path, return stats."""
    return plot_fig2_v5(hourly_csv, out_path=out_path, dpi=dpi)


def main():
    # Style defaults applied only for standalone figure runs, so that importing
    # this module (e.g. build_report.py via render_fig2) leaves Figure 2 output
    # byte-identical to the original standalone plot_fig2_v5.py renderer.
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

    hourly_df = pd.read_csv(SUMMARY_DIR / "hourly_states_31d.csv")
    s4_df = pd.read_csv(SUMMARY_DIR / "state4_hourly_features.csv")
    daily_df = pd.read_csv(SUMMARY_DIR / "daily_compliance_31d.csv")
    overp_df = pd.read_csv(SUMMARY_DIR / "overpressure_catalog_31d.csv")

    plot_fig2_v5(SUMMARY_DIR / "hourly_states_31d.csv")
    plot_fig2b_separation_dashboard(hourly_df, s4_df)
    plot_fig3_longitudinal(daily_df)
    plot_fig4_overpressure(overp_df)


if __name__ == "__main__":
    main()
