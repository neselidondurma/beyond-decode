import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

STREAM_COLORS = {
    "NS": {
        "D1": "#e0a5a5",
        "D2": "#ba6e6e",
        "D3": "#943737",
        "D4": "#6e0000",
    },
    "PAT": {
        "D1": "#a1d0b5",
        "D2": "#6ba583",
        "D3": "#367b51",
        "D4": "#00501f",
    },
    "FULL": {
        "D1": "#a1c6e0",
        "D2": "#6d94b4",
        "D3": "#3a6288",
        "D4": "#06305c",
    },
}


def _stream_mean_color(stream):
    levels = ("D1", "D2", "D3", "D4")
    rgbs = [
        tuple(int(STREAM_COLORS[stream][level].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
        for level in levels
    ]
    mean_rgb = tuple(round(sum(c[i] for c in rgbs) / len(rgbs)) for i in range(3))
    return "#{:02x}{:02x}{:02x}".format(*mean_rgb)


def plotting_exp1_icassp_original_only(
    df,
    output_pdf="fig_exp1_icassp_original_only.pdf",
    output_png=None,
    selected_layer=12,
):

    df = df.copy()
    df["stream"] = df["stream"].replace({"SIL": "NS"})

    streams = ["PAT", "FULL", "NS"]

    stream_color = {stream: STREAM_COLORS[stream]["D3"] for stream in streams}

    winner_marker = "*"
    winner_size = 95

    main_lw = 1.10
    clinical_lw = 1.15

    main_ms = 1.85
    clinical_ms = 1.90

    winner_edge_lw = 0.55
    grid_lw = 0.45

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(3.45, 3.15),
        sharex=True,
        squeeze=False,
    )

    snr_ax, srmr_ax = axes[0, 0], axes[0, 1]
    mmse_ax, ad_ax = axes[1, 0], axes[1, 1]
    top_axes = [snr_ax, srmr_ax]
    all_axes = [snr_ax, srmr_ax, mmse_ax, ad_ax]

    for ax, quantity in zip(top_axes, ["SNR", "SRMR"]):

        for stream in streams:

            color = stream_color[stream]

            curve = (
                df[(df["quantity"] == quantity) & (df["stream"] == stream)]
                .sort_values("layer")
            )

            if curve.empty:
                continue

            ax.plot(
                curve["layer"],
                curve["r2"],
                color=color,
                linewidth=main_lw,
                marker="o",
                markersize=main_ms,
                zorder=2,
            )

            best_point = curve.loc[curve["r2"].idxmax()]

            ax.scatter(
                best_point["layer"],
                best_point["r2"],
                marker=winner_marker,
                s=winner_size,
                facecolor=color,
                edgecolor="black",
                linewidth=winner_edge_lw,
                zorder=6,
            )

    mmse_min = None

    for stream in streams:

        mmse_df = (
            df[(df["quantity"] == "MMSE") & (df["stream"] == stream)]
            .sort_values("layer")
        )

        if mmse_df.empty:
            continue

        color = stream_color[stream]

        this_min = mmse_df["r2"].min()
        mmse_min = this_min if mmse_min is None else min(mmse_min, this_min)

        mmse_ax.plot(
            mmse_df["layer"],
            mmse_df["r2"],
            color=color,
            linewidth=clinical_lw,
            marker="o",
            markersize=clinical_ms,
            zorder=3,
        )

        best_mmse = mmse_df.loc[mmse_df["r2"].idxmax()]

        mmse_ax.scatter(
            best_mmse["layer"],
            best_mmse["r2"],
            marker=winner_marker,
            s=winner_size,
            facecolor=color,
            edgecolor="black",
            linewidth=winner_edge_lw,
            zorder=7,
        )

    if mmse_min is not None and mmse_min < 0:
        mmse_ymin = mmse_min - 0.03
    else:
        mmse_ymin = -0.05

    for stream in streams:

        ad_df = (
            df[(df["quantity"] == "AD") & (df["stream"] == stream)]
            .sort_values("layer")
        )

        if ad_df.empty:
            continue

        color = stream_color[stream]

        ad_ax.plot(
            ad_df["layer"],
            ad_df["r2"],
            color=color,
            linewidth=clinical_lw,
            marker="o",
            markersize=clinical_ms,
            zorder=4,
        )

        best_ad = ad_df.loc[ad_df["r2"].idxmax()]

        ad_ax.scatter(
            best_ad["layer"],
            best_ad["r2"],
            marker=winner_marker,
            s=winner_size,
            facecolor=color,
            edgecolor="black",
            linewidth=winner_edge_lw,
            zorder=8,
        )

    ad_ax.axhline(y=0.5, color="0.35", linestyle="-", linewidth=0.85, zorder=1)

    for ax in all_axes:
        ax.axvline(
            x=selected_layer,
            color="0.48",
            linestyle="--",
            linewidth=0.85,
            alpha=0.82,
            zorder=1,
        )

    for ax, title in zip(all_axes, ["SNR", "SRMR", "MMSE", "AD"]):
        ax.set_title(title, fontsize=8.6, fontweight="bold", pad=2.0)

    x_major_ticks = [0, 8, 16, 24]
    x_minor_ticks = [4, 12, 20]

    y_ticks = [0.00, 0.25, 0.50, 0.75, 1.00]
    y_ticklabels = ["0", ".25", ".50", ".75", "1"]

    for ax in all_axes:

        ax.set_xlim(0, 24)
        ax.set_xticks(x_major_ticks)
        ax.set_xticks(x_minor_ticks, minor=True)
        ax.set_yticks(y_ticks)

        ax.grid(axis="y", alpha=0.16, linewidth=grid_lw)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)

        ax.tick_params(axis="x", which="major", labelsize=7.4, pad=1.2, length=2.6, width=0.8)
        ax.tick_params(axis="x", which="minor", length=1.6, width=0.7)
        ax.tick_params(axis="y", labelsize=7.4, pad=1.3, length=2.6, width=0.8)

    mmse_ax.set_ylim(mmse_ymin, 1)
    for ax in [snr_ax, srmr_ax, ad_ax]:
        ax.set_ylim(0, 1)

    for ax in top_axes:
        ax.tick_params(axis="x", labelbottom=False)

    snr_ax.set_ylabel(r"$R^2$", fontsize=8.5, labelpad=2.5)
    mmse_ax.set_ylabel(r"$R^2$", fontsize=8.5, labelpad=2.5)
    mmse_ax.set_yticklabels(y_ticklabels)
    snr_ax.set_yticklabels(y_ticklabels)

    srmr_ax.spines["right"].set_visible(False)
    srmr_ax.tick_params(axis="y", labelleft=False)

    ad_ax.spines["left"].set_visible(False)
    ad_ax.spines["right"].set_visible(True)
    ad_ax.spines["right"].set_linewidth(0.8)
    ad_ax.yaxis.tick_right()
    ad_ax.yaxis.set_label_position("right")
    ad_ax.set_yticklabels(y_ticklabels)
    ad_ax.set_ylabel("BA", fontsize=8.5, labelpad=4.0)

    fig.supxlabel("HuBERT Layers", fontsize=8.5, y=0.03)

    pat_handle = Line2D(
        [0], [0], color=stream_color["PAT"], lw=1.2, marker="o",
        markersize=main_ms, markerfacecolor=stream_color["PAT"],
        markeredgecolor=stream_color["PAT"], label="PAT",
    )

    full_handle = Line2D(
        [0], [0], color=stream_color["FULL"], lw=1.2, marker="o",
        markersize=main_ms, markerfacecolor=stream_color["FULL"],
        markeredgecolor=stream_color["FULL"], label="FULL",
    )

    ns_handle = Line2D(
        [0], [0], color=stream_color["NS"], lw=1.2, marker="o",
        markersize=main_ms, markerfacecolor=stream_color["NS"],
        markeredgecolor=stream_color["NS"], label="NS",
    )

    best_layer_handle = Line2D(
        [0], [0], linestyle="none", marker=winner_marker, markersize=9.5,
        markerfacecolor="0.45", markeredgecolor="black", markeredgewidth=0.55,
        label="Best layer (per stream)",
    )

    selected_ad_handle = Line2D(
        [0], [0], color="0.48", lw=0.85, linestyle="--",
        label=r"AD selected ($\ell_{\mathrm{AD}}^*=12$)",
    )

    chance_handle = Line2D(
        [0], [0], color="0.35", lw=0.85, linestyle="-",
        label="BA = 0.5 (chance level)",
    )

    fig.legend(
        handles=[pat_handle, full_handle, ns_handle,
                best_layer_handle, selected_ad_handle, chance_handle],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        fontsize=6.6,
        handlelength=1.15,
        columnspacing=0.55,
        handletextpad=0.25,
        borderaxespad=0.0,
    )

    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.14, right=0.86,
                        hspace=0.42, wspace=0.10)

    if output_pdf is not None:
        fig.savefig(output_pdf, format="pdf", bbox_inches="tight", pad_inches=0.015)

    if output_png is not None:
        fig.savefig(output_png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.015)

    return fig, axes


def _fig2_row_positions():

    return [
        ("SRMR", "PAT",  "R", 5.50),
        ("SRMR", "PAT",  "S", 5.05),
        ("SRMR", "FULL", "R", 4.50),
        ("SRMR", "FULL", "S", 4.05),
        ("SRMR", "NS",   "R", 3.50),
        ("SRMR", "NS",   "S", 3.05),
        ("SNR",  "PAT",  "R", 2.20),
        ("SNR",  "PAT",  "S", 1.75),
        ("SNR",  "FULL", "R", 1.20),
        ("SNR",  "FULL", "S", 0.75),
        ("SNR",  "NS",   "R", 0.20),
        ("SNR",  "NS",   "S", -0.25),
    ]


def _fig2_panel_bc_row_labels(ax):

    rows = _fig2_row_positions()
    row_centers = [row[3] for row in rows]
    row_labels = [row[2] for row in rows]

    ax.set_yticks(row_centers)
    ax.set_yticklabels(row_labels, fontsize=5.9)

    stream_label_pairs = [
        ("PAT",  5.50,  5.05),
        ("FULL", 4.50,  4.05),
        ("NS",   3.50,  3.05),
        ("PAT",  2.20,  1.75),
        ("FULL", 1.20,  0.75),
        ("NS",   0.20, -0.25),
    ]

    y_transform = ax.get_yaxis_transform()
    for stream, y_r, y_s in stream_label_pairs:
        y_mid = (y_r + y_s) / 2
        ax.text(
            -0.13, y_mid, stream, transform=y_transform,
            ha="right", va="center", fontsize=5.9, fontweight="bold", clip_on=False,
        )

    ax.set_ylim(-0.55, 5.80)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", left=False, length=0, pad=1.5)

    ax.text(
        -0.08, 5.73, "SRMR", transform=y_transform,
        ha="left", va="center", fontsize=6.7, fontweight="bold", clip_on=False,
    )
    ax.text(
        -0.08, 2.57, "SNR", transform=y_transform,
        ha="left", va="center", fontsize=6.7, fontweight="bold", clip_on=False,
    )
    ax.axhline(2.62, color="0.88", linewidth=0.50, zorder=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="x", length=2.0, width=0.65, pad=1.0)
    ax.grid(axis="x", alpha=0.10, linewidth=0.35)


def plotting_fig2_panel_b_directional_mean_bars(
    df, ax=None, output_pdf=None, panel_label="(b)",
):

    import math

    own_fig = ax is None
    if own_fig:
        fig = plt.figure(figsize=(2.60, 3.45))
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure

    bar_height = 0.31
    signed_direction = {"HC_to_AD": 1.0, "AD_to_HC": -1.0}

    means = (
        df[["factor", "source", "stream", "direction", "flip_rate_mean"]]
        .drop_duplicates()
    )

    for factor, stream, source, row_center in _fig2_row_positions():
        row_df = means[
            (means["factor"] == factor)
            & (means["stream"] == stream)
            & (means["source"] == source)
        ]
        color = _stream_mean_color(stream)

        for direction, sign in signed_direction.items():
            value = row_df.loc[row_df["direction"] == direction, "flip_rate_mean"]
            if value.empty:
                continue
            ax.barh(
                row_center, sign * float(value.iloc[0]), height=bar_height,
                color=color, edgecolor="black", linewidth=0.35, zorder=2,
            )

    ax.axvline(0, color="0.40", linewidth=0.9, zorder=0)

    max_abs = max(0.02, means["flip_rate_mean"].abs().max())
    x_limit = math.ceil(max_abs * 1.15 * 20) / 20

    ax.set_xlim(-x_limit, x_limit)
    ax.set_xticks([-x_limit, 0, x_limit])
    ax.set_xticklabels([f"{x_limit * 100:.0f}%", "0%", f"{x_limit * 100:.0f}%"])
    ax.tick_params(axis="x", labelsize=6.5)

    _fig2_panel_bc_row_labels(ax)
    ax.set_xlabel(
        r"$\leftarrow$ HC     mean flip rate     AD $\rightarrow$",
        fontsize=6.6, labelpad=5.0,
    )

    if panel_label is not None:
        ax.text(
            -0.38, 1.055, panel_label, transform=ax.transAxes,
            fontsize=8.4, fontweight="bold", clip_on=False,
        )

    if own_fig:
        fig.subplots_adjust(left=0.32, right=0.96, top=0.82, bottom=0.14)
        if output_pdf is not None:
            fig.savefig(output_pdf)

    return fig, ax


def plotting_fig2_panel_b_directional_dots(
    df, ax=None, output_pdf=None, panel_label="(b)",
):

    import math

    from matplotlib.ticker import PercentFormatter

    own_fig = ax is None
    if own_fig:
        fig = plt.figure(figsize=(2.60, 3.45))
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure

    degradation_levels = ["D1", "D2", "D3", "D4"]
    degradation_offsets = {"D1": -0.10, "D2": -0.033, "D3": +0.033, "D4": +0.10}
    signed_direction = {"HC_to_AD": 1.0, "AD_to_HC": -1.0}

    values = df[["factor", "source", "stream", "severity", "direction", "flip_rate"]]
    max_abs = 0.02

    for factor, stream, source, row_center in _fig2_row_positions():
        row_df = values[
            (values["factor"] == factor)
            & (values["stream"] == stream)
            & (values["source"] == source)
        ]

        for severity in degradation_levels:
            level_df = row_df[row_df["severity"] == severity]
            if level_df.empty:
                continue

            y = row_center + degradation_offsets[severity]
            color = STREAM_COLORS[stream][severity]
            edge = "black" if severity == "D1" else color

            for direction, sign in signed_direction.items():
                value = level_df.loc[level_df["direction"] == direction, "flip_rate"]
                if value.empty:
                    continue
                x = sign * float(value.iloc[0])
                max_abs = max(max_abs, abs(x))
                ax.plot(
                    x, y, marker="o", linestyle="none", color=color,
                    markersize=4.6, markeredgecolor=edge, markeredgewidth=0.35,
                    zorder=3,
                )

    ax.axvline(0, color="0.40", linewidth=0.9, zorder=0)

    x_limit = math.ceil(max_abs * 1.15 * 20) / 20
    ax.set_xlim(-x_limit, x_limit)
    ax.set_xticks([-x_limit, 0, x_limit])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.tick_params(axis="x", labelsize=6.5)

    _fig2_panel_bc_row_labels(ax)
    ax.set_xlabel(r"AD$\to$HC $\leftarrow$   flip rate   $\rightarrow$ HC$\to$AD", fontsize=6.6, labelpad=1.5)

    degradation_gray = {"D1": "0.82", "D2": "0.62", "D3": "0.40", "D4": "0.18"}
    handles = [
        Line2D([0], [0], linestyle="none", marker="o", color=degradation_gray[level],
               markersize=3.4, label=level)
        for level in degradation_levels
    ]
    ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.005),
        frameon=False, fontsize=6.0, ncol=4, handlelength=1.0,
        columnspacing=0.55, handletextpad=0.28, borderaxespad=0.0,
    )

    if panel_label is not None:
        ax.text(
            -0.38, 1.055, panel_label, transform=ax.transAxes,
            fontsize=8.4, fontweight="bold", clip_on=False,
        )

    if own_fig:
        fig.subplots_adjust(left=0.32, right=0.96, top=0.82, bottom=0.14)
        if output_pdf is not None:
            fig.savefig(output_pdf)

    return fig, ax


def plotting_fig2_panel_c_alignment(
    df_exp3a, df_exp3_null=None, ax=None, output_pdf=None, panel_label="(c)",
    intervention_label="E2",
    displacement_superscript="c,s,k",
):

    import math

    own_fig = ax is None
    if own_fig:
        fig = plt.figure(figsize=(2.60, 3.45))
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure

    e3 = df_exp3a.copy()
    e3["quantity"] = np.where(
        e3["quantity"].astype(str).str.strip().str.upper().str.contains("SRMR"),
        "SRMR", "SNR",
    )
    e3["stream"] = e3["stream"].astype(str).str.strip().str.upper().replace({"SIL": "NS"})
    source_raw = e3["source"].astype(str).str.strip().str.lower()
    e3["source"] = np.where(
        source_raw.str.contains("syn"), "S", np.where(source_raw.str.contains("real"), "R", e3["source"]),
    )
    e3["_degradation"] = "D" + (e3["level_idx"] + 1).astype(int).astype(str)

    e3_null = None if df_exp3_null is None else df_exp3_null.copy()
    if e3_null is not None:
        e3_null["stream"] = e3_null["stream"].astype(str).str.strip().str.upper().replace({"SIL": "NS"})
        e3_null["source"] = e3_null["source"].map({"Real": "R", "Synthetic": "S"}).fillna(e3_null["source"])
        e3_null["quantity"] = np.where(
            e3_null["quantity"].astype(str).str.strip().str.upper().str.contains("SRMR"),
            "SRMR", "SNR",
        )

    degradation_levels = ["D1", "D2", "D3", "D4"]
    degradation_offsets = {"D1": -0.10, "D2": -0.033, "D3": +0.033, "D4": +0.10}

    e3_stats = []
    for quantity, stream, source, row_center in _fig2_row_positions():
        row_df = e3[(e3["quantity"] == quantity) & (e3["stream"] == stream) & (e3["source"] == source)]

        for degradation in degradation_levels:
            level_df = row_df[row_df["_degradation"] == degradation]
            if level_df.empty:
                continue

            values = level_df["cosine_similarity_standardized"].dropna().to_numpy()
            if values.size == 0:
                continue

            mean = np.mean(values)
            y = row_center + degradation_offsets[degradation]
            color = STREAM_COLORS[stream][degradation]

            null_low = null_high = None
            if e3_null is not None:
                null_row = e3_null[
                    (e3_null["quantity"] == quantity) & (e3_null["stream"] == stream)
                    & (e3_null["source"] == source) & (e3_null["degradation"] == degradation)
                ]
                if not null_row.empty:
                    null_low = float(null_row["null_low"].iloc[0])
                    null_high = float(null_row["null_high"].iloc[0])
                    ax.fill_betweenx(
                        [y - 0.021, y + 0.021], null_low, null_high,
                        facecolor="0.72", edgecolor="black", linewidth=0.6, zorder=1,
                    )

            ax.plot(
                mean, y, marker="o", linestyle="none", color=color,
                markersize=5.0, markeredgecolor="black", markeredgewidth=0.35, zorder=3,
            )
            e3_stats.append((mean, null_low, null_high))

    ax.axvline(0, color="0.40", linewidth=0.9, zorder=0)

    if e3_stats:
        max_abs = max(abs(mean) for mean, _, _ in e3_stats)
        null_bounds = [b for _, low, high in e3_stats for b in (low, high) if b is not None]
        if null_bounds:
            max_abs = max(max_abs, max(abs(b) for b in null_bounds))
    else:
        max_abs = 0.10
    max_abs = max(max_abs, 0.02)

    if max_abs <= 0.06:
        step = 0.01
    elif max_abs <= 0.12:
        step = 0.02
    elif max_abs <= 0.30:
        step = 0.05
    else:
        step = 0.10
    x_limit = math.ceil(max_abs * 1.08 / step) * step

    ax.set_xlim(-x_limit, x_limit)
    ax.set_xticks([-x_limit, 0, x_limit])
    decimals = 2 if x_limit < 0.2 else 1
    ax.set_xticklabels([f"{-x_limit:.{decimals}f}", "0", f"+{x_limit:.{decimals}f}"], fontsize=6.5)

    _fig2_panel_bc_row_labels(ax)
    ax.set_xlabel(
        rf"$\leftarrow$ HC $\ \ \cos(d_{{j,\mathrm{{{intervention_label}}}}}^{{({displacement_superscript})}},\ w_{{\mathrm{{AD}}}}^{{(s,k)}})\ \ $ AD $\rightarrow$",
        fontsize=6.6, labelpad=1.5,
    )

    if panel_label is not None:
        ax.text(
            -0.38, 1.055, panel_label, transform=ax.transAxes,
            fontsize=8.4, fontweight="bold", clip_on=False,
        )

    if own_fig:
        fig.subplots_adjust(left=0.32, right=0.96, top=0.82, bottom=0.14)
        if output_pdf is not None:
            fig.savefig(output_pdf)

    return fig, ax


def plotting_fig2_three_panel(
    df_exp2_flip_total, df_directional_layer12, df_exp3a, df_exp3_null=None,
    panel_b_mode="bars", selected_layer=12, output_pdf=None,
    intervention_label="E2",
    displacement_superscript="c,s,k",
    df_panel_a_reference=None, panel_a_reference_layer=None,
    panel_a_reference_label=None, panel_a_reference_gap=2.5,
    layer_axis_label=None, layer_legend_label=None,
):

    if panel_b_mode not in ("bars", "dots"):
        raise ValueError(f"panel_b_mode must be 'bars' or 'dots', got {panel_b_mode!r}")

    e2 = df_exp2_flip_total.copy()
    e2["stream"] = e2["stream"].astype(str).str.strip().str.upper().replace({"SIL": "NS"})
    e2["quantity"] = e2["quantity"].astype(str).str.strip().str.upper()
    source_raw = e2["source"].astype(str).str.strip().str.lower()
    e2["source"] = np.where(
        source_raw.str.contains("syn"), "Synthetic",
        np.where(source_raw.str.contains("real"), "Real", e2["source"]),
    )

    def _normalize_grid_cols(df):
        df = df.copy()
        df["stream"] = df["stream"].astype(str).str.strip().str.upper().replace({"SIL": "NS"})
        df["quantity"] = df["quantity"].astype(str).str.strip().str.upper()
        raw = df["source"].astype(str).str.strip().str.lower()
        df["source"] = np.where(
            raw.str.contains("syn"), "Synthetic", np.where(raw.str.contains("real"), "Real", df["source"]),
        )
        return df

    reference = None
    reference_x = None
    if df_panel_a_reference is not None:
        if panel_a_reference_layer is None:
            raise ValueError("panel_a_reference_layer is required when df_panel_a_reference is given")
        reference = _normalize_grid_cols(df_panel_a_reference)
        reference = reference[reference["layer"] == panel_a_reference_layer]
        reference = (
            reference.groupby(["quantity", "source", "stream", "degradation"], as_index=False)
            ["delta_ad_logit"].mean()
        )
        if panel_a_reference_label is None:
            panel_a_reference_label = f"E2 (layer {panel_a_reference_layer})"

    streams = ["PAT", "FULL", "NS"]
    degradation_levels = ["D1", "D2", "D3", "D4"]
    e2_rows = [("SRMR", "Real"), ("SRMR", "Synthetic"), ("SNR", "Real"), ("SNR", "Synthetic")]
    e2_row_labels = ["SRMR (R)", "SRMR (S)", "SNR (R)", "SNR (S)"]

    fig = plt.figure(figsize=(9.00, 3.15))
    outer = fig.add_gridspec(
        1, 3, width_ratios=[4.55, 1.55, 1.55],
        left=0.110, right=0.994, bottom=0.155, top=0.90, wspace=0.30,
    )

    e2_grid = outer[0].subgridspec(4, 3, hspace=0.055, wspace=0.075)
    axes_e2 = np.empty((4, 3), dtype=object)
    first_ax = None
    main_lw, main_ms = 1.00, 1.55
    square_s, square_edge_lw = 34, 0.50
    selected_lw = 0.75

    e2_curve_means = (
        e2.groupby(["quantity", "source", "stream", "degradation", "layer"], as_index=False)
        ["delta_ad_logit"].mean()
    )
    e2_values = e2_curve_means["delta_ad_logit"].dropna().to_numpy()
    y_min, y_max = float(np.min(e2_values)), float(np.max(e2_values))
    if reference is not None:
        y_min = min(y_min, float(reference["delta_ad_logit"].min()))
        y_max = max(y_max, float(reference["delta_ad_logit"].max()))
    y_padding = (y_max - y_min) * 0.10 or 0.05
    e2_ylim = (y_min - y_padding, y_max + y_padding)

    layer_max = int(e2["layer"].max())
    if reference is not None:
        reference_x = layer_max + panel_a_reference_gap

    for row_idx, (quantity, source) in enumerate(e2_rows):
        for col_idx, stream in enumerate(streams):
            ax = fig.add_subplot(
                e2_grid[row_idx, col_idx],
                sharex=first_ax, sharey=first_ax,
            ) if first_ax is not None else fig.add_subplot(e2_grid[row_idx, col_idx])
            if first_ax is None:
                first_ax = ax
            axes_e2[row_idx, col_idx] = ax

            panel_df = e2[(e2["quantity"] == quantity) & (e2["source"] == source) & (e2["stream"] == stream)]
            for degradation in degradation_levels:
                curve_df = panel_df[panel_df["degradation"] == degradation]
                if curve_df.empty:
                    continue
                curve = curve_df.groupby("layer", as_index=False)["delta_ad_logit"].mean().sort_values("layer")
                color = STREAM_COLORS[stream][degradation]
                ax.plot(
                    curve["layer"], curve["delta_ad_logit"], color=color, linewidth=main_lw,
                    marker="o", markersize=main_ms, zorder=2,
                )
                valid = curve[curve["delta_ad_logit"].notna()]
                if not valid.empty:
                    best_idx = valid["delta_ad_logit"].abs().idxmax()
                    best = valid.loc[best_idx]
                    ax.scatter(
                        best["layer"], best["delta_ad_logit"], marker="s", s=square_s, color=color,
                        edgecolor="black", linewidth=square_edge_lw, zorder=5,
                    )

                if reference is not None:
                    ref_row = reference[
                        (reference["quantity"] == quantity) & (reference["source"] == source)
                        & (reference["stream"] == stream) & (reference["degradation"] == degradation)
                    ]
                    if not ref_row.empty:
                        ax.scatter(
                            reference_x, ref_row["delta_ad_logit"].iloc[0], marker="o", s=square_s * 0.85,
                            facecolors="none", edgecolors=color, linewidth=0.85, zorder=4,
                        )

            if reference is not None:
                ax.axvline(
                    layer_max + panel_a_reference_gap / 2, color="0.85", linestyle=":",
                    linewidth=0.55, zorder=0,
                )

            ax.axhline(0, color="0.76", linewidth=0.55, zorder=0)
            if selected_layer is not None:
                ax.axvline(selected_layer, color="0.50", linestyle="--", linewidth=selected_lw, alpha=0.82, zorder=1)
            ax.set_ylim(e2_ylim)
            ax.grid(axis="y", alpha=0.16, linewidth=0.40)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.65)
            ax.spines["bottom"].set_linewidth(0.65)
            ax.tick_params(axis="both", labelsize=6.3, pad=1.2, length=2.2, width=0.65)
            from matplotlib.ticker import PercentFormatter
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    for col_idx, stream in enumerate(streams):
        axes_e2[0, col_idx].set_title(stream, fontsize=7.2, fontweight="bold", pad=2.0)
    for row_idx, label in enumerate(e2_row_labels):
        axes_e2[row_idx, 0].text(
            -0.32, 0.50, label, transform=axes_e2[row_idx, 0].transAxes, rotation=90,
            va="center", ha="center", fontsize=6.6, fontweight="bold", clip_on=False,
        )
    layer_ticks = sorted(set([0, layer_max // 2, layer_max]))
    tick_labels = [str(t) for t in layer_ticks]
    if reference is not None:
        first_ax.set_xlim(-0.5, reference_x + 0.5)
        layer_ticks = layer_ticks + [reference_x]
        tick_labels = tick_labels + ["E2"]
    for row_idx in range(4):
        for col_idx in range(3):
            ax = axes_e2[row_idx, col_idx]
            ax.set_xticks(layer_ticks)
            if reference is not None:
                ax.set_xticklabels(tick_labels)
            if row_idx < 3:
                ax.tick_params(axis="x", labelbottom=False)
            if col_idx != 0:
                ax.tick_params(axis="y", labelleft=False)

    e2_left = axes_e2[0, 0].get_position().x0
    e2_bottom = axes_e2[3, 0].get_position().y0
    e2_top = axes_e2[0, 0].get_position().y1
    fig.text(
        e2_left - 0.070, (e2_bottom + e2_top) / 2, "Flip Rate (%)",
        ha="center", va="center", rotation=90, fontsize=7.5,
    )
    axes_e2[0, 0].text(
        -0.32, 1.42, "(a)", transform=axes_e2[0, 0].transAxes,
        fontsize=8.4, fontweight="bold", clip_on=False,
    )

    degradation_gray = {"D1": "0.82", "D2": "0.62", "D3": "0.40", "D4": "0.18"}
    degradation_handles = [
        Line2D([0], [0], color=degradation_gray[level], lw=1.45, marker="o", markersize=2.3, label=level)
        for level in degradation_levels
    ]
    square_handle = Line2D(
        [0], [0], linestyle="none", marker="s", markersize=5.8, markerfacecolor="0.35",
        markeredgecolor="black", markeredgewidth=0.60, label="Max |Flip Rate|",
    )
    legend_handles = degradation_handles + [square_handle]
    if reference is not None:
        legend_handles.append(Line2D(
            [0], [0], linestyle="none", marker="o", markersize=5.2, markerfacecolor="none",
            markeredgecolor="0.35", markeredgewidth=0.85, label=panel_a_reference_label,
        ))
    if selected_layer is not None:
        default_legend_label = rf"$\ell_{{\mathrm{{AD}}}}^*$ {selected_layer}"
        legend_handles.append(Line2D(
            [0], [0], color="0.50", lw=selected_lw, linestyle="--",
            label=layer_legend_label if layer_legend_label is not None else default_legend_label,
        ))
    fig.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(e2_left, 0.998), ncol=len(legend_handles),
        frameon=False, fontsize=6.3, handlelength=1.1, columnspacing=0.5, handletextpad=0.25, borderaxespad=0.0,
    )
    default_axis_label = layer_axis_label if layer_axis_label is not None else r"HuBERT layers $\ell$"
    fig.text(
        (e2_left + axes_e2[0, -1].get_position().x1) / 2, e2_bottom - 0.075,
        default_axis_label,
        ha="center", va="center", fontsize=6.6,
    )

    ax_b = fig.add_subplot(outer[1])
    panel_b_fn = (
        plotting_fig2_panel_b_directional_mean_bars if panel_b_mode == "bars"
        else plotting_fig2_panel_b_directional_dots
    )
    panel_b_fn(df_directional_layer12, ax=ax_b)

    ax_c = fig.add_subplot(outer[2])
    plotting_fig2_panel_c_alignment(
        df_exp3a, df_exp3_null=df_exp3_null, ax=ax_c,
        intervention_label=intervention_label,
        displacement_superscript=displacement_superscript,
    )

    if output_pdf is not None:
        fig.savefig(output_pdf, bbox_inches="tight")

    return fig, {"a": axes_e2, "b": ax_b, "c": ax_c}


GENERALISATION_BACKBONES = ["hubert", "wav2vec2", "wavlm"]
GENERALISATION_DISPLAY = {"hubert": "HuBERT-L", "wav2vec2": "W2V2-L", "wavlm": "WavLM-L"}
BACKBONE_MARKER = {"hubert": "*", "wavlm": "o", "wav2vec2": "s"}
BACKBONE_MARKER_SIZE = {"hubert": 30, "wavlm": 15, "wav2vec2": 15}
SEVERITY_ORDER = ["D1", "D2", "D3", "D4"]


def plotting_generalisation_scatter(panels, output_pdf=None):
    severity_color = STREAM_COLORS["FULL"]
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(3.45, 2.78))

    for i, (ax, panel) in enumerate(zip(axes.flat, panels)):
        df, summary = panel["df"], panel["summary"]
        lo = min(df["dev"].min(), df["test"].min())
        hi = max(df["dev"].max(), df["test"].max())
        span = hi - lo
        pad = 0.04 * span if span > 0 else 0.1
        lims = (lo - pad, hi + pad)
        ax.plot(lims, lims, color="0.45", lw=0.7, ls="--", zorder=1)

        for key in GENERALISATION_BACKBONES:
            for level in SEVERITY_ORDER:
                g = df[(df["backbone"] == key) & (df["degradation"] == level)]
                if g.empty:
                    continue
                ax.scatter(
                    g["dev"], g["test"], s=BACKBONE_MARKER_SIZE[key], marker=BACKBONE_MARKER[key],
                    color=severity_color[level], linewidths=0, zorder=2,
                )

        pooled_ccc = summary.loc[summary["backbone"] == "POOLED", "ccc"].iloc[0]
        ax.text(
            0.05, 0.95, f"CCC={pooled_ccc:.2f}", transform=ax.transAxes, fontsize=8, ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="0.7", lw=0.35),
        )
        ax.set_title(f"{'abcd'[i]}) {panel['title']}", fontsize=8, fontweight="bold", pad=0.6, loc="center")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="both", labelsize=5.6, pad=1.0, length=2.3, width=0.6)
        ax.grid(True, color="0.92", linewidth=0.45, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_linewidth(0.7)

    fig.supxlabel("Training Set", fontsize=12, fontweight="bold", y=0.10, x=0.6)
    fig.supylabel("Test Set", fontsize=12, fontweight="bold", x=0.10)

    shape_handles = [
        Line2D(
            [0], [0], marker=BACKBONE_MARKER[k], color="0.3", linestyle="", markerfacecolor="0.7",
            markeredgecolor="0.3", markersize=5 if k != "hubert" else 6.5, label=GENERALISATION_DISPLAY[k],
        )
        for k in GENERALISATION_BACKBONES
    ]
    severity_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", markerfacecolor=severity_color[level],
            markeredgecolor=severity_color[level], markersize=4.2, label=level,
        )
        for level in SEVERITY_ORDER
    ]
    fig.subplots_adjust(left=0.14, right=0.985, top=0.955, bottom=0.205, wspace=0.055, hspace=0.38)
    legend_kw = dict(
        loc="lower center", frameon=False, fontsize=6, title_fontsize=6, handlelength=0.9,
        labelspacing=0.08, borderaxespad=0,
    )
    fig.legend(
        handles=shape_handles, title="Backbone", bbox_to_anchor=(0.35, 0.02), ncol=3,
        handletextpad=0.12, columnspacing=0.30, **legend_kw,
    )
    fig.legend(
        handles=severity_handles, title="Severity", bbox_to_anchor=(0.82, 0.02), ncol=4,
        handletextpad=0.08, columnspacing=0.22, **legend_kw,
    )
    if output_pdf:
        fig.savefig(output_pdf, format="pdf", bbox_inches="tight", pad_inches=0.012)
    return fig, axes
