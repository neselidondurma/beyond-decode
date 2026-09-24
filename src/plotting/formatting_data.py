import os

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = os.environ.get(
    "ICASSP_REPO_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)


DISTORTION_TO_SOURCE = {
    "snr_additive": "Synthetic",
    "reverb": "Synthetic",
    "snr_real_noise": "Real",
    "reverb_real_rir": "Real",
}


DISTORTION_TO_CONCEPT = {
    "snr_additive": "snr",
    "snr_real_noise": "snr",
    "reverb": "reverberation",
    "reverb_real_rir": "reverberation",
}


CONCEPT_TO_QUANTITY = {
    "snr": "SNR",
    "reverberation": "SRMR",
}


SEVERITY_FIELD = {
    "snr": ("target_snr_db", False),
    "reverberation": ("target_t60_sec", True),
}


def load_condition_metadata(config_path=f"{REPO_ROOT}/config/step6_synthetic.yaml"):
    cfg = yaml.safe_load(open(config_path))
    meta = {}
    for cond_id, cond in cfg["conditions"].items():
        if not cond.get("generate"):
            continue
        meta[cond_id] = {
            "distortion": cond["distortion"],
            "target_snr_db": cond.get("target_snr_db"),
            "target_t60_sec": cond.get("target_t60_sec"),
        }
    return meta


def build_degradation_levels(condition_meta):
    by_concept = {}
    for cond in condition_meta.values():
        concept = DISTORTION_TO_CONCEPT[cond["distortion"]]
        field, _ = SEVERITY_FIELD[concept]
        by_concept.setdefault(concept, set()).add(cond[field])

    levels = {}
    for concept, values in by_concept.items():
        _, ascending = SEVERITY_FIELD[concept]
        ordered = sorted(values, reverse=not ascending)
        levels[concept] = {
            value: (idx, f"D{idx + 1}") for idx, value in enumerate(ordered)
        }
    return levels


def _annotate_conditions(df, condition_col="condition"):

    condition_meta = load_condition_metadata()
    degradation_levels = build_degradation_levels(condition_meta)

    rows = []
    for cond_id in df[condition_col].unique():
        meta = condition_meta.get(cond_id)
        if meta is None:
            continue
        concept = DISTORTION_TO_CONCEPT[meta["distortion"]]
        field, _ = SEVERITY_FIELD[concept]
        target_value = meta[field]
        level_idx, degradation = degradation_levels[concept][target_value]
        rows.append(
            {
                condition_col: cond_id,
                "quantity": CONCEPT_TO_QUANTITY[concept],
                "source": DISTORTION_TO_SOURCE[meta["distortion"]],
                "level_idx": level_idx,
                "level_value": target_value,
                "degradation": degradation,
            }
        )

    lookup = pd.DataFrame(rows)
    return df.merge(lookup, on=condition_col, how="inner")


def format_exp1_original_only_data(step5_dir=f"{REPO_ROOT}/results/hubert/step5"):

    frames = []

    for subdir, quantity in {"srmr": "SRMR", "wada_snr_db": "SNR"}.items():
        df = pd.read_csv(f"{step5_dir}/{subdir}/probe_results_summary.csv")
        df = df[(df["metric"] == "r2") & (df["audio_condition"] == "ORIGINAL")].copy()
        df["quantity"] = quantity
        frames.append(df.rename(columns={"mean": "r2"})[["quantity", "stream", "layer", "r2"]])

    mmse = pd.read_csv(f"{step5_dir}/mmse/probe_results_summary.csv")
    mmse = mmse[mmse["metric"] == "r2"].copy()
    mmse["quantity"] = "MMSE"
    frames.append(mmse.rename(columns={"mean": "r2"})[["quantity", "stream", "layer", "r2"]])

    ad = pd.read_csv(f"{step5_dir}/probe_results_summary.csv")
    ad = ad[ad["metric"] == "balanced_accuracy"].copy()
    ad["quantity"] = "AD"
    frames.append(ad.rename(columns={"mean": "r2"})[["quantity", "stream", "layer", "r2"]])

    return pd.concat(frames, ignore_index=True)


def format_exp2_layerwise_flip_data(step7_dir=f"{REPO_ROOT}/results/hubert/step7"):

    df = pd.read_csv(f"{step7_dir}/exp2_subject_effects.csv")
    df = _annotate_conditions(df, condition_col="condition")

    return df.rename(
        columns={"subject_id": "subject", "prediction_flip": "delta_ad_logit"}
    )[["subject", "stream", "quantity", "source", "degradation", "layer", "delta_ad_logit"]]


def format_exp2_directional_flip_layer_data(
    step7_dir=f"{REPO_ROOT}/results/hubert/step7", layer=12,
):

    df = pd.read_csv(f"{step7_dir}/exp2_subject_effects.csv")
    df = df[df["layer"] == layer].copy()
    df = _annotate_conditions(df, condition_col="condition")

    group_cols = ["stream", "quantity", "source", "degradation"]
    flipped = df["prediction_flip"].astype(bool)

    hc_to_ad = (
        df.assign(_hit=(df["pred_clean"] == 0) & flipped)
        .groupby(group_cols, as_index=False)["_hit"].mean()
        .rename(columns={"_hit": "flip_hc_to_ad"})
    )
    ad_to_hc = (
        df.assign(_hit=(df["pred_clean"] == 1) & flipped)
        .groupby(group_cols, as_index=False)["_hit"].mean()
        .rename(columns={"_hit": "flip_ad_to_hc"})
    )
    wide = hc_to_ad.merge(ad_to_hc, on=group_cols, how="outer")

    total = (
        df.groupby(group_cols, as_index=False)["prediction_flip"]
        .mean()
        .rename(columns={"prediction_flip": "flip_total"})
    )
    check = wide.merge(total, on=group_cols, how="inner", validate="one_to_one")
    if len(check) != len(wide) or len(check) != len(total):
        raise ValueError(
            "flip_hc_to_ad/flip_ad_to_hc and flip_total do not share the same "
            f"(stream, quantity, source, degradation) groups at layer {layer}: "
            f"{len(wide)} vs {len(total)} vs {len(check)} rows."
        )
    additive_sum = check["flip_hc_to_ad"] + check["flip_ad_to_hc"]
    if not np.allclose(additive_sum, check["flip_total"]):
        bad = check.loc[~np.isclose(additive_sum, check["flip_total"])]
        raise ValueError(
            f"Additive decomposition failed at layer {layer}: "
            f"flip_hc_to_ad + flip_ad_to_hc != flip_total for {len(bad)} "
            f"(stream, quantity, source, degradation) group(s):\n{bad}"
        )

    wide["source"] = wide["source"].map({"Real": "R", "Synthetic": "S"}).fillna(wide["source"])
    wide["stream"] = wide["stream"].astype(str).str.strip().str.upper().replace({"SIL": "NS"})
    wide = wide.rename(columns={"quantity": "factor", "degradation": "severity"})

    long_df = wide.melt(
        id_vars=["factor", "source", "stream", "severity"],
        value_vars=["flip_hc_to_ad", "flip_ad_to_hc"],
        var_name="direction",
        value_name="flip_rate",
    )
    long_df["direction"] = long_df["direction"].map(
        {"flip_hc_to_ad": "HC_to_AD", "flip_ad_to_hc": "AD_to_HC"}
    )
    long_df["display_group"] = (
        long_df["factor"] + "_" + long_df["stream"] + "_" + long_df["source"]
    )

    mean_df = (
        long_df.groupby(["factor", "source", "stream", "direction"], as_index=False)["flip_rate"]
        .mean()
        .rename(columns={"flip_rate": "flip_rate_mean"})
    )
    long_df = long_df.merge(mean_df, on=["factor", "source", "stream", "direction"], how="left")

    return long_df[
        [
            "factor", "source", "stream", "severity", "direction",
            "flip_rate", "flip_rate_mean", "display_group",
        ]
    ]


def format_exp3a_data(step8_dir=f"{REPO_ROOT}/results/hubert/step8"):

    df = pd.read_csv(f"{step8_dir}/exp3a_subject_geometry.csv")
    df = _annotate_conditions(df, condition_col="condition")

    return df.rename(
        columns={
            "participant_id": "subject",
            "signed_cosine_standardized": "cosine_similarity_standardized",
        }
    )[
        [
            "subject",
            "stream",
            "quantity",
            "source",
            "level_idx",
            "level_value",
            "cosine_similarity_standardized",
        ]
    ]


def format_exp3b_flip_rate_data(
    step9_dir=f"{REPO_ROOT}/results/hubert/step9",
    alpha=1.0,
):

    df = pd.read_csv(f"{step9_dir}/exp3b_subject_steering.csv")
    df = df[df["alpha"] == alpha]
    df = _annotate_conditions(df, condition_col="condition")
    df = df.rename(columns={"steering_layer": "injection_layer"})

    return (
        df.groupby(
            ["stream", "quantity", "source", "degradation", "injection_layer"],
            as_index=False,
        )["prediction_flip"]
        .mean()
        .rename(columns={"prediction_flip": "value"})
    )


def format_exp3b_layerwise_flip_data(
    step9_dir=f"{REPO_ROOT}/results/hubert/step9",
    alpha=1.0,
):

    df = format_exp3b_flip_rate_data(step9_dir=step9_dir, alpha=alpha)
    return df.rename(columns={"injection_layer": "layer", "value": "delta_ad_logit"})


def format_exp3b_directional_flip_layer_data(
    step9_dir=f"{REPO_ROOT}/results/hubert/step9",
    layer=11,
    alpha=1.0,
):

    df = pd.read_csv(f"{step9_dir}/exp3b_subject_steering.csv")
    df = df[(df["steering_layer"] == layer) & (df["alpha"] == alpha)].copy()
    df = _annotate_conditions(df, condition_col="condition")

    group_cols = ["stream", "quantity", "source", "degradation"]
    flipped = df["prediction_flip"].astype(bool)

    hc_to_ad = (
        df.assign(_hit=(df["pred_baseline"] == 0) & flipped)
        .groupby(group_cols, as_index=False)["_hit"].mean()
        .rename(columns={"_hit": "flip_hc_to_ad"})
    )
    ad_to_hc = (
        df.assign(_hit=(df["pred_baseline"] == 1) & flipped)
        .groupby(group_cols, as_index=False)["_hit"].mean()
        .rename(columns={"_hit": "flip_ad_to_hc"})
    )
    wide = hc_to_ad.merge(ad_to_hc, on=group_cols, how="outer")

    total = (
        df.groupby(group_cols, as_index=False)["prediction_flip"]
        .mean()
        .rename(columns={"prediction_flip": "flip_total"})
    )
    check = wide.merge(total, on=group_cols, how="inner", validate="one_to_one")
    if len(check) != len(wide) or len(check) != len(total):
        raise ValueError(
            "flip_hc_to_ad/flip_ad_to_hc and flip_total do not share the same "
            f"(stream, quantity, source, degradation) groups at steering layer "
            f"{layer}: {len(wide)} vs {len(total)} vs {len(check)} rows."
        )
    additive_sum = check["flip_hc_to_ad"] + check["flip_ad_to_hc"]
    if not np.allclose(additive_sum, check["flip_total"]):
        bad = check.loc[~np.isclose(additive_sum, check["flip_total"])]
        raise ValueError(
            f"Additive decomposition failed at steering layer {layer}: "
            f"flip_hc_to_ad + flip_ad_to_hc != flip_total for {len(bad)} "
            f"(stream, quantity, source, degradation) group(s):\n{bad}"
        )

    wide["source"] = wide["source"].map({"Real": "R", "Synthetic": "S"}).fillna(wide["source"])
    wide["stream"] = wide["stream"].astype(str).str.strip().str.upper().replace({"SIL": "NS"})
    wide = wide.rename(columns={"quantity": "factor", "degradation": "severity"})

    long_df = wide.melt(
        id_vars=["factor", "source", "stream", "severity"],
        value_vars=["flip_hc_to_ad", "flip_ad_to_hc"],
        var_name="direction",
        value_name="flip_rate",
    )
    long_df["direction"] = long_df["direction"].map(
        {"flip_hc_to_ad": "HC_to_AD", "flip_ad_to_hc": "AD_to_HC"}
    )
    long_df["display_group"] = (
        long_df["factor"] + "_" + long_df["stream"] + "_" + long_df["source"]
    )

    mean_df = (
        long_df.groupby(["factor", "source", "stream", "direction"], as_index=False)["flip_rate"]
        .mean()
        .rename(columns={"flip_rate": "flip_rate_mean"})
    )
    long_df = long_df.merge(mean_df, on=["factor", "source", "stream", "direction"], how="left")

    return long_df[
        [
            "factor", "source", "stream", "severity", "direction",
            "flip_rate", "flip_rate_mean", "display_group",
        ]
    ]


def format_exp3b_geometry_data(
    step9_dir=f"{REPO_ROOT}/results/hubert/step9",
    alpha=1.0,
):

    df = pd.read_csv(f"{step9_dir}/exp3b_subject_geometry.csv")
    df = df[df["alpha"] == alpha]
    df = _annotate_conditions(df, condition_col="condition")
    df = df.rename(
        columns={"participant_id": "subject", "steering_layer": "injection_layer"}
    )
    return df[
        [
            "subject",
            "stream",
            "quantity",
            "source",
            "degradation",
            "injection_layer",
            "cosine_standardized",
        ]
    ]


def format_exp3b_alignment_data(
    step9_dir=f"{REPO_ROOT}/results/hubert/step9",
    injection_layer=11,
    alpha=1.0,
):

    df = format_exp3b_geometry_data(step9_dir=step9_dir, alpha=alpha)
    df = df[df["injection_layer"] == injection_layer].copy()
    df["level_idx"] = df["degradation"].str.removeprefix("D").astype(int) - 1
    return df.rename(columns={"cosine_standardized": "cosine_similarity_standardized"})[
        ["subject", "stream", "quantity", "source", "level_idx", "cosine_similarity_standardized"]
    ]


def format_exp3a_random_null_bands(
    root=f"{REPO_ROOT}/results/random_direction_null/e2",
    backbone="hubert",
    layer=12,
):

    df = pd.read_parquet(
        f"{root}/{backbone}/e2_random_null_per_draw_primary_layer.parquet"
    )
    df = df[df["layer"] == layer]
    df = _annotate_conditions(df, condition_col="condition")

    per_draw = (
        df.groupby(
            ["quantity", "source", "stream", "degradation", "draw_id"],
            as_index=False,
        )["cosine_AD_random"]
        .mean()
    )

    bands = (
        per_draw
        .groupby(["quantity", "source", "stream", "degradation"])["cosine_AD_random"]
        .quantile([0.025, 0.975])
        .unstack()
        .rename(columns={0.025: "null_low", 0.975: "null_high"})
        .reset_index()
    )
    return bands


def format_exp3b_geometry_random_null_bands(
    root=f"{REPO_ROOT}/results/random_direction_null/e3",
    backbone="hubert",
    injection_layer=11,
):

    df = pd.read_parquet(f"{root}/{backbone}/e3_random_null_per_draw.parquet")
    df = df[df["steering_layer"] == injection_layer]
    df = _annotate_conditions(df, condition_col="condition")

    per_draw = (
        df.groupby(
            ["quantity", "source", "stream", "degradation", "direction_draw"],
            as_index=False,
        )["cosine_AD"]
        .mean()
    )

    bands = (
        per_draw
        .groupby(["quantity", "source", "stream", "degradation"])["cosine_AD"]
        .quantile([0.025, 0.975])
        .unstack()
        .rename(columns={0.025: "null_low", 0.975: "null_high"})
        .reset_index()
    )
    return bands


GENERALISATION_METRICS = [
    ("e2_flip", "E2 (Input): Flip Rate", True),
    ("e3_flip", "E3 (Repr.): Flip Rate", True),
    ("e4_input_zcos", "E4 (Input): $z_{\\cos}$", False),
    ("e4_repr_zcos", "E4 (Repr.): $z_{\\cos}$", False),
]


def format_generalisation_scatter_data(registry, stream="FULL"):
    import test_run_table2_extras as extras

    panels = []
    for metric_key, title, is_pct in GENERALISATION_METRICS:
        df = extras.per_condition_table(registry, metric_key, stream=stream)
        summary = extras.pearson_summary(df)
        df = _annotate_conditions(df.copy(), condition_col="condition")
        if is_pct:
            df["dev"] *= 100
            df["test"] *= 100
        panels.append({"metric": metric_key, "title": title, "df": df, "summary": summary})
    return panels


TABLE1_ROWS = [("MMSE", "mmse", 1), ("SNR", "wada_snr_db", 1), ("SRMR", "srmr", 2)]
TABLE1_PARTITIONS = ["DEV", "FINAL_TEST"]
TABLE1_GROUPS = ["CN", "AD"]


def _table1_p(p):
    if p < 0.001:
        return r"\scriptsize{$<$.001}"
    return r"\scriptsize{" + f"{p:.3f}".lstrip("0") + "}"


def format_table1_dataset_statistics(csv_path=f"{REPO_ROOT}/reports/step1/dataset_statistics_table.csv"):
    df = pd.read_csv(csv_path)
    stats = df[df["group"].isin(TABLE1_GROUPS)].set_index(["partition", "group", "metric"])
    pvals = df[df["group"] == "p_value"].set_index(["partition", "metric"])["p_value"]

    count_cells = []
    for part in TABLE1_PARTITIONS:
        count_cells += [str(int(stats.loc[(part, g, "duration_sec"), "n"])) for g in TABLE1_GROUPS] + ["--"]

    body = ["$N$", "& " + " & ".join(count_cells) + r" \\"]
    for label, metric, dec in TABLE1_ROWS:
        body.append(label)
        cells = []
        for part in TABLE1_PARTITIONS:
            for g in TABLE1_GROUPS:
                r = stats.loc[(part, g, metric)]
                cells.append(f"{r['mean']:.{dec}f}" + r"\scriptsize{$\pm$" + f"{r['sd']:.{dec}f}" + "}")
            cells.append(_table1_p(pvals.loc[(part, metric)]))
        body += ["& " + c for c in cells[:-1]] + ["& " + cells[-1] + r" \\", "", ""]

    head = [
        r"\begin{table}[t]",
        r"\caption{MMSE and recording characteristics for train and test splits",
        "}",
        r"\label{tab:dataset_statistics_exp_hold}",
        r"\centering",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{0.84}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        "&",
        r"\multicolumn{3}{c}{\textbf{Train}} &",
        r"\multicolumn{3}{c}{\textbf{Test}} \\",
        r"\cmidrule(lr){2-4}",
        r"\cmidrule(lr){5-7}",
        r"\textbf{Feature}",
        r"& \textbf{HC}",
        r"& \textbf{AD}",
        r"& $\boldsymbol{p}$",
        r"& \textbf{HC}",
        r"& \textbf{AD}",
        r"& $\boldsymbol{p}$ \\",
        r"\midrule",
        "",
    ]
    tail = [r"\bottomrule", r"\end{tabular}", "}", r"\vspace{-3mm}", r"\end{table}"]
    return "\n".join(head + body + tail)
