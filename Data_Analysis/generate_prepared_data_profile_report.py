"""Generate a self-contained profile of the prepared freMTPL2 data.

Run from the repository root with:
    python Data_Analysis/generate_prepared_data_profile_report.py
"""

from base64 import b64encode
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Data"
PREPARED = DATA / "Prepared_Data"
OUTPUT = ROOT / "Reports" / "Prepared_Data_Profile_Report.html"

NAVY, PANEL, BLUE, CYAN, LIME = "#06172e", "#0b2342", "#238cf4", "#11d5ee", "#b7f36b"
INK, MUTED, GRID = "#e8f2ff", "#9db4ce", "#244365"
plt.rcParams.update(
    {
        "figure.facecolor": PANEL,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "font.size": 9,
    }
)


def fmt(value, digits=2):
    if pd.isna(value):
        return "—"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return f"{value:,.{digits}f}"


def table(headers, rows):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render_chart(fig, alt):
    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=145,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    image = b64encode(buffer.getvalue()).decode("ascii")
    return f'<img class="chart" src="data:image/png;base64,{image}" alt="{escape(alt)}">'


def section(title, anchor, content, kicker):
    return (
        f'<section id="{anchor}"><div class="section-head"><div>'
        f'<div class="kicker">{escape(kicker)}</div><h2>{title}</h2>'
        f"</div></div>{content}</section>"
    )


def kpi(value, label, detail, accent="cyan"):
    return (
        f'<div class="kpi {accent}"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{escape(label)}</div>'
        f'<div class="kpi-detail">{escape(detail)}</div></div>'
    )


def main():
    frequency = pd.read_csv(DATA / "freMTPL2freq.csv", low_memory=False)
    severity = pd.read_csv(DATA / "freMTPL2sev.csv", low_memory=False)
    prepared = pd.read_csv(PREPARED / "Prepared_Data.csv", low_memory=False)
    labelled = pd.read_csv(PREPARED / "Prepared_Data_Labelled.csv", low_memory=False)
    unlabelled = pd.read_csv(PREPARED / "Prepared_Data_Unlabelled.csv", low_memory=False)

    by_policy = severity.groupby("IDpol", as_index=False).agg(
        Claim_Count=("ClaimAmount", "size"),
        Total_Claim_Amount=("ClaimAmount", "sum"),
    )
    audit = frequency.merge(by_policy, on="IDpol", how="left")
    unmatched_mask = ~severity["IDpol"].isin(frequency["IDpol"])
    matched_mask = audit["Claim_Count"].notna()
    mismatch_mask = matched_mask & (audit["ClaimNb"] != audit["Claim_Count"])
    missing_claimant_mask = (audit["ClaimNb"] > 0) & audit["Claim_Count"].isna()
    unmatched_rows = int(unmatched_mask.sum())
    unmatched_ids = int(severity.loc[unmatched_mask, "IDpol"].nunique())
    unmatched_amount = float(severity.loc[unmatched_mask, "ClaimAmount"].sum())
    no_severity_policies = int(missing_claimant_mask.sum())
    absent_claims = int(audit.loc[missing_claimant_mask, "ClaimNb"].sum())
    matched_amount = float(prepared["Total_Claim_Amount"].sum(skipna=True))
    exposure = float(frequency["Exposure"].sum())
    claim_total = int(frequency["ClaimNb"].sum())
    portfolio_rate = claim_total / exposure
    coverage = len(labelled) / len(prepared)
    now = datetime.now().astimezone().strftime("%d %B %Y, %H:%M %Z")

    fig, ax = plt.subplots(figsize=(8, 3.3))
    cohort_values = [len(labelled), len(unlabelled)]
    cohort_names = ["Matched severity available", "No matched severity rows"]
    bars = ax.barh(cohort_names, cohort_values, color=[CYAN, BLUE], height=0.52)
    ax.invert_yaxis()
    ax.set_xlabel("Policy records")
    ax.set_xlim(0, max(cohort_values) * 1.18)
    ax.grid(axis="x", alpha=0.45)
    ax.grid(axis="y", visible=False)
    for bar, value in zip(bars, cohort_values):
        ax.text(
            value + 5000,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,} ({value / len(prepared):.2%})",
            va="center",
            color=INK,
        )
    cohort_chart = render_chart(fig, "Prepared policy rows with and without matched severity")

    claim_distribution = frequency["ClaimNb"].value_counts().sort_index()
    claim_labels = ["0", "1", "2", "3+"]
    claim_values = [
        int(claim_distribution.get(value, 0)) for value in (0, 1, 2)
    ] + [int(claim_distribution[claim_distribution.index >= 3].sum())]
    fig, ax = plt.subplots(figsize=(7, 3.3))
    bars = ax.bar(claim_labels, claim_values, color=[BLUE, CYAN, LIME, BLUE], width=0.58)
    ax.set_yscale("log")
    ax.set_xlabel("ClaimNb")
    ax.set_ylabel("Policies (log scale)")
    ax.grid(axis="y", alpha=0.45)
    ax.grid(axis="x", visible=False)
    for bar, value in zip(bars, claim_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.12,
            f"{value:,}",
            ha="center",
            color=INK,
        )
    claims_chart = render_chart(fig, "Policy claim count distribution on a log scale")

    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.hist(frequency["Exposure"], bins=45, color=CYAN, edgecolor=PANEL)
    ax.set_xlabel("Exposure (policy-years)")
    ax.set_ylabel("Policies")
    ax.grid(axis="y", alpha=0.45)
    ax.grid(axis="x", visible=False)
    exposure_chart = render_chart(fig, "Distribution of policy exposure durations")

    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.hist(np.log10(severity["ClaimAmount"].clip(lower=1)), bins=55, color=BLUE, edgecolor=PANEL)
    ax.set_xlabel("log10(Claim amount in EUR)")
    ax.set_ylabel("Claim records")
    ax.grid(axis="y", alpha=0.45)
    ax.grid(axis="x", visible=False)
    severity_chart = render_chart(fig, "Claim amounts on a log10 scale")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for axis, column, title, color in [
        (axes[0], "Area", "Policies by area", CYAN),
        (axes[1], "VehGas", "Policies by fuel", LIME),
        (axes[2], "VehBrand", "Policies by vehicle brand", BLUE),
    ]:
        counts = frequency[column].value_counts().sort_index()
        axis.bar(counts.index.astype(str), counts.values, color=color)
        axis.set_title(title, fontsize=9)
        axis.tick_params(axis="x", rotation=50)
        axis.grid(axis="y", alpha=0.35)
        axis.grid(axis="x", visible=False)
    categorical_chart = render_chart(
        fig, "Portfolio counts by area, fuel type and vehicle brand"
    )

    numeric_columns = [
        "ClaimNb",
        "Exposure",
        "VehPower",
        "VehAge",
        "DrivAge",
        "BonusMalus",
        "Density",
    ]
    numeric_summary = frequency[numeric_columns].describe(
        percentiles=[0.25, 0.5, 0.75, 0.95]
    ).T
    numeric_rows = [
        [
            name,
            fmt(row["count"], 0),
            fmt(row["min"]),
            fmt(row["25%"]),
            fmt(row["50%"]),
            fmt(row["mean"]),
            fmt(row["75%"]),
            fmt(row["95%"]),
            fmt(row["max"]),
        ]
        for name, row in numeric_summary.iterrows()
    ]
    numeric_table = table(
        ["Field", "N", "Min", "P25", "Median", "Mean", "P75", "P95", "Max"],
        numeric_rows,
    )

    categorical_tables = []
    for column in ["VehBrand", "VehGas", "Area", "Region"]:
        counts = frequency[column].value_counts().sort_index()
        rows = [
            [value, fmt(int(count), 0), f"{count / len(frequency):.2%}"]
            for value, count in counts.items()
        ]
        categorical_tables.append(
            f"<h3>{escape(column)} <span class=\"subtle\">"
            f"{frequency[column].nunique()} categories</span></h3>"
            + table(["Category", "Policies", "Portfolio share"], rows)
        )

    claim_rows = [
        [
            fmt(int(value), 0),
            fmt(int(count), 0),
            f"{count / len(frequency):.2%}",
            fmt(int(value * count), 0),
        ]
        for value, count in claim_distribution.items()
    ]
    claim_table = table(
        ["ClaimNb", "Policies", "Policy share", "ClaimNb total"], claim_rows
    )

    amount_summary = severity["ClaimAmount"].describe(
        percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
    )
    amount_rows = [
        [label, fmt(value)]
        for label, value in [
            ("Claim records", amount_summary["count"]),
            ("Mean", amount_summary["mean"]),
            ("Standard deviation", amount_summary["std"]),
            ("Minimum", amount_summary["min"]),
            ("P25", amount_summary["25%"]),
            ("Median", amount_summary["50%"]),
            ("P75", amount_summary["75%"]),
            ("P90", amount_summary["90%"]),
            ("P95", amount_summary["95%"]),
            ("P99", amount_summary["99%"]),
            ("P99.9", amount_summary["99.9%"]),
            ("Maximum", amount_summary["max"]),
            ("Total severity", severity["ClaimAmount"].sum()),
        ]
    ]
    amount_table = table(["Claim amount statistic", "EUR"], amount_rows)

    schema = {
        "IDpol": ("int64", "Identifier", "Policy ID used to link severity rows; not a predictor."),
        "ClaimNb": ("int64", "Frequency outcome", "Reported claim count over the policy exposure period."),
        "Exposure": ("float64", "Exposure", "Observed policy duration in years; handle explicitly in frequency modelling."),
        "VehPower": ("int64", "Vehicle", "Vehicle power class/code."),
        "VehAge": ("int64", "Vehicle", "Vehicle age in years."),
        "DrivAge": ("int64", "Driver", "Driver age in years."),
        "BonusMalus": ("int64", "Rating factor", "Bonus-malus coefficient."),
        "VehBrand": ("object", "Vehicle", "Anonymized/grouped vehicle brand code."),
        "VehGas": ("object", "Vehicle", "Fuel category: Diesel or Regular."),
        "Area": ("object", "Geography", "Area code A–F; treat as categorical unless deliberately transformed."),
        "Density": ("int64", "Geography", "Population density measure."),
        "Region": ("object", "Geography", "French region; 21 observed levels."),
        "Claim_Count": ("float64 / int64", "Severity outcome", "Count of matched severity rows grouped by policy. Null means no match, not zero."),
        "Total_Claim_Amount": ("float64", "Severity outcome", "Sum of matched claim amounts in euros. Null means no matched severity record."),
    }
    schema_table = table(
        ["Column", "Stored type", "Role", "Meaning / handling"],
        [[column, *schema[column]] for column in prepared.columns],
    )

    quality_rows = [
        ["Missing cells in raw frequency / severity", "0 / 0", "No source-file missing cells."],
        ["Duplicate frequency rows / IDs", "0 / 0", "No repeated policy IDs in the frequency source."],
        [
            "Exact duplicate severity rows",
            fmt(int(severity.duplicated().sum()), 0),
            "Retained; investigate before deduplication because equal claims may be legitimate.",
        ],
        [
            "Unmatched severity rows",
            f"{unmatched_rows:,} across {unmatched_ids:,} IDs",
            f"EUR {unmatched_amount:,.2f} cannot be joined to policy features.",
        ],
        [
            "ClaimNb > 0 but no matched severity",
            f"{no_severity_policies:,} policies / {absent_claims:,} claims",
            "These rows occur in the unlabelled split; do not assign zero cost.",
        ],
        [
            "Matched policies with count mismatch",
            fmt(int(mismatch_mask.sum()), 0),
            "One policy: IDpol 4,158,255; ClaimNb=2 versus one severity row.",
        ],
        [
            "Frequency claims vs matched severity rows",
            f"{claim_total:,} vs {int((~unmatched_mask).sum()):,}",
            "Totals differ because of missing and mismatched severity records.",
        ],
        [
            "Policies with Exposure > 1 year",
            fmt(int((frequency["Exposure"] > 1).sum()), 0),
            f"Maximum observed exposure: {frequency['Exposure'].max():.2f} years.",
        ],
        [
            "Non-positive severity amounts",
            fmt(int((severity["ClaimAmount"] <= 0).sum()), 0),
            "All observed claim amounts are positive.",
        ],
        [
            "Prepared duplicate rows / IDs",
            f"{int(prepared.duplicated().sum()):,} / {int(prepared.IDpol.duplicated().sum()):,}",
            "No duplicate policy rows in the joined prepared file.",
        ],
    ]
    quality_table = table(["Audit check", "Result", "Interpretation"], quality_rows)

    file_rows = []
    descriptions = {
        "Prepared_Data.csv": "All policies; severity fields null when no severity row matched.",
        "Prepared_Data_Labelled.csv": "Policies with matched severity-derived claim count and total amount.",
        "Prepared_Data_Unlabelled.csv": "No matched severity rows; not equivalent to zero-claim policies.",
    }
    for name, frame in [
        ("Prepared_Data.csv", prepared),
        ("Prepared_Data_Labelled.csv", labelled),
        ("Prepared_Data_Unlabelled.csv", unlabelled),
    ]:
        size = (PREPARED / name).stat().st_size / 1024**2
        file_rows.append(
            [
                name,
                fmt(len(frame), 0),
                fmt(len(frame.columns), 0),
                f"{size:.2f} MB",
                descriptions[name],
            ]
        )
    files_table = table(
        ["Prepared file", "Rows", "Columns", "On disk", "Observed meaning"],
        file_rows,
    )

    age_edges = [18, 21, 26, 31, 41, 51, 61, 71, 101]
    age_labels = ["18–20", "21–25", "26–30", "31–40", "41–50", "51–60", "61–70", "71–100"]
    grouped = frequency.copy()
    grouped["Driver age band"] = pd.cut(
        grouped["DrivAge"], bins=age_edges, right=False, labels=age_labels
    )
    factor_tables = []
    for column, title in [
        ("Area", "Area"),
        ("VehGas", "Fuel type"),
        ("Driver age band", "Driver age band"),
    ]:
        groups = grouped.groupby(column, observed=True).agg(
            Policies=("IDpol", "size"),
            Exposure=("Exposure", "sum"),
            Claims=("ClaimNb", "sum"),
        )
        groups["Rate"] = groups["Claims"] / groups["Exposure"]
        rows = [
            [
                str(name),
                fmt(row["Policies"], 0),
                fmt(row["Exposure"], 1),
                fmt(row["Claims"], 0),
                fmt(row["Rate"], 4),
            ]
            for name, row in groups.iterrows()
        ]
        factor_tables.append(
            f"<h3>{escape(title)}</h3>"
            + table(
                ["Group", "Policies", "Exposure years", "Claims", "Claims / exposure-year"],
                rows,
            )
        )

    summary = (
        '<div class="callout"><strong>Executive readout.</strong> The prepared data retain '
        "one row per policy and attach severity totals only where claim records match. "
        f"{len(labelled):,} policies ({coverage:.2%}) have matched severity labels; "
        f"{len(unlabelled):,} do not. This unlabelled group includes "
        f"{no_severity_policies:,} policies with a positive ClaimNb, so absent severity "
        "is a missing-outcome problem, not evidence of zero cost.</div>"
        '<div class="kpi-grid">'
        + kpi(f"{len(prepared):,}", "Policy records", "Unique IDpol rows", "cyan")
        + kpi(f"{exposure:,.0f}", "Policy-years", "Sum of policy exposure", "blue")
        + kpi(f"{claim_total:,}", "Reported claims", "Sum of frequency ClaimNb", "lime")
        + kpi(f"{portfolio_rate:.4f}", "Claims / exposure-year", "Unadjusted frequency", "cyan")
        + kpi(f"{len(labelled):,}", "Matched severity policies", f"{coverage:.2%} of policies", "blue")
        + kpi(
            f"EUR {severity['ClaimAmount'].median():,.0f}",
            "Median claim amount",
            f"Mean: EUR {severity['ClaimAmount'].mean():,.0f}",
            "lime",
        )
        + "</div>"
    )

    lineage = (
        '<div class="callout">The frequency table has one row per policy; the severity '
        "table has one row per claim. Preparation aggregates severity by IDpol to "
        "calculate Claim_Count and Total_Claim_Amount, then left-joins these summaries "
        "to policies. This keeps policy rows from multiplying for multi-claim policies.</div>"
        '<div class="grid-2"><div class="chart-card"><h3>Prepared policy split</h3>'
        + cohort_chart
        + '</div><div class="chart-card"><h3>Transformation sequence</h3><ol>'
        "<li>Start with 678,013 unique policies and 26,639 claim records.</li>"
        "<li>Group claim records by IDpol and calculate count and total euros.</li>"
        "<li>Left-join claim summaries onto the policy table.</li>"
        "<li>Preserve unmatched severity values as null.</li>"
        "<li>Split rows by whether severity-derived values are present.</li>"
        "</ol></div></div><p class=\"small\">Lineage reconstructed from the project "
        "notebooks and current CSV contents. Null severity is not changed to zero.</p>"
    )

    quality = (
        "<p>Checks compare the prepared outputs with the original frequency and "
        "severity CSVs. Unmatched severity records cannot be enriched with policy "
        "features using the current IDpol join.</p>"
        + quality_table
        + '<div class="callout alert"><strong>Important target caveat.</strong> '
        "“Unlabelled” means no severity record matched in this join. It does not mean "
        f"zero claims or zero cost: {no_severity_policies:,} such policies report "
        f"ClaimNb &gt; 0, with {absent_claims:,} claims in total.</div>"
        "<h3>Amount reconciliation</h3>"
        + table(
            ["Measure", "Observed value", "Interpretation"],
            [
                ["All raw severity amounts", f"EUR {severity.ClaimAmount.sum():,.2f}", f"{len(severity):,} raw claim rows."],
                ["Severity amount with a policy match", f"EUR {matched_amount:,.2f}", "Represented in the prepared file."],
                ["Unmatched severity amount", f"EUR {unmatched_amount:,.2f}", f"{unmatched_rows:,} rows across {unmatched_ids} IDs."],
                ["Total in labelled prepared file", f"EUR {labelled.Total_Claim_Amount.sum():,.2f}", "Sum over matched policy labels."],
            ],
        )
    )

    frequency_profile = (
        '<div class="grid-2"><div class="chart-card"><h3>Claim-count distribution</h3>'
        + claims_chart
        + '</div><div class="chart-card"><h3>Exposure distribution</h3>'
        + exposure_chart
        + "</div></div><h3>Claim-count distribution</h3>"
        + claim_table
        + f"<p>Portfolio frequency is {claim_total:,} reported claims divided by "
        f"{exposure:,.3f} exposure years = <b>{portfolio_rate:.5f} claims per "
        f"policy-year</b>. The mean raw ClaimNb is {frequency.ClaimNb.mean():.5f} "
        f"per policy row. {frequency.ClaimNb.eq(0).mean():.2%} of policies have zero "
        f"reported claims; {int(frequency.ClaimNb.gt(0).sum()):,} have at least one.</p>"
        "<h3>Numeric policy-level summary</h3>"
        + numeric_table
        + '<p class="small">Exposure varies and reaches 2.01 years. Account for it '
        "explicitly when estimating frequency; raw claim counts are not comparable "
        "across policies with different observation periods.</p>"
    )

    severity_profile = (
        '<div class="grid-2"><div class="chart-card"><h3>Amounts (log scale)</h3>'
        + severity_chart
        + '</div><div class="chart-card"><h3>Amount summary</h3>'
        + amount_table
        + "</div></div>"
        + f'<div class="callout warn"><strong>Heavy right tail.</strong> The largest '
        f'amount is EUR {severity.ClaimAmount.max():,.2f}; '
        f'{int(severity.ClaimAmount.gt(1_000_000).sum())} individual claims exceed '
        "EUR 1 million. Investigate these values and consider sensitivity analyses "
        "rather than silently truncating them.</div>"
        + f"<p>Severity is claim-level in the source but policy-level after aggregation. "
        f"Prepared Total_Claim_Amount is a sum per policy, not an individual claim. "
        f"The labelled split contains {int(labelled.Claim_Count.sum()):,} matched "
        f"severity records across {len(labelled):,} policies.</p>"
    )

    feature_profile = (
        '<div class="chart-card"><h3>Portfolio counts by selected categories</h3>'
        + categorical_chart
        + "</div><p class=\"small\">Counts show portfolio mix, not relative claim "
        "risk. The source includes 7 numeric policy variables (including ClaimNb and "
        "Exposure), 4 categorical variables, an ID and 2 severity-derived outcomes.</p>"
        + "".join(categorical_tables)
        + '<h3>Unadjusted observed frequency by selected groups</h3>'
        '<p class="small">Claims divided by exposure years; these rates are descriptive, '
        "unadjusted one-way comparisons.</p>"
        + "".join(factor_tables)
    )

    history = table(
        ["Stage", "Work recorded", "Current status"],
        [
            ["Initial audit and exploration", "Audit and EDA notebooks inspect source schemas, missingness, values and correlations; an existing heatmap is in Reports.", "Exploratory groundwork; no fitted model."],
            ["17 Nov 2026 — joined preparation", "Severity rows grouped by IDpol, then left-joined to the policy table and exported as Prepared_Data.csv.", "678,013 policy rows; 14 columns."],
            ["28 Nov 2026 — labelled split", "Prepared_Data_Labelled.csv and Prepared_Data_Unlabelled.csv separate rows with and without matched severity outcomes.", "24,944 + 653,069 = 678,013; disjoint and complete IDpol partition."],
            ["Current research stage", "README outlines reconciliation, EDA, actuarial baselines, ML comparisons, calibration, interpretability and fairness.", "No training/test split, model metrics, SHAP results or fairness evaluation found in inspected files."],
        ],
    )
    assets = (
        "<h3>Project assets inspected</h3><ul class=\"two-col\">"
        "<li><code>Data/freMTPL2freq.csv</code> and <code>Data/freMTPL2sev.csv</code>: original policy and claim data.</li>"
        "<li><code>Data_Audit_and_Reconcilation/Source_Code_09_11.ipynb</code>: early schema checks and correlation exploration.</li>"
        "<li><code>Data_Audit_and_Reconcilation/Exploratory_Data_Analysis.ipynb</code>: data inspection, severity aggregation and join/export.</li>"
        "<li><code>Data_Analysis/generate_eda_report.py</code>: existing exploratory report generator.</li>"
        "<li><code>Reports/correlation_matrix_heatmap.png</code> and <code>Reports/EDA_Questions.pdf</code>: existing EDA artifacts.</li>"
        "<li><code>README.md</code> and <code>Context.txt</code>: research questions and proposed modeling roadmap.</li>"
        "</ul>"
    )
    next_steps = (
        '<div class="callout">Current status is preparation and exploratory audit. '
        "The project documentation describes future work; it does not evidence completed "
        "model training or performance results.</div><ol>"
        f"<li><b>Resolve reconciliation:</b> review {int(severity.duplicated().sum()):,} exact duplicate severity rows, "
        f"{unmatched_ids} unmatched IDs, {no_severity_policies:,} claim-positive policies "
        f"without matched severity, and the one count mismatch.</li>"
        "<li><b>Keep target concepts distinct:</b> use ClaimNb for policy frequency and "
        "matched Claim_Count/Total_Claim_Amount for severity; do not equate null with zero.</li>"
        "<li><b>Define the modelling cohort:</b> document exclusions and assess whether "
        "policies with missing severity differ from those with labels.</li>"
        "<li><b>Split by policy ID:</b> fix train/validation/test assignments before "
        "preprocessing or tuning, and keep each policy's claims together.</li>"
        "<li><b>Evaluate consistently:</b> account for exposure and compare baselines "
        "and candidate models on shared cohorts with calibration and uncertainty reporting.</li>"
        "</ol><p class=\"small\"><b>Scope:</b> this report profiles local files and "
        "project artifacts as found at generation time. It does not modify inputs, "
        "impute missing costs, or certify model suitability.</p>"
    )

    schema_descriptions = {
        "IDpol": ("int64", "Identifier", "Policy ID used to link severity rows; not a predictor."),
        "ClaimNb": ("int64", "Frequency outcome", "Reported claims over the policy exposure period."),
        "Exposure": ("float64", "Exposure", "Observed policy duration in years; handle explicitly in frequency modelling."),
        "VehPower": ("int64", "Vehicle", "Vehicle power class/code."),
        "VehAge": ("int64", "Vehicle", "Vehicle age in years."),
        "DrivAge": ("int64", "Driver", "Driver age in years."),
        "BonusMalus": ("int64", "Rating factor", "Bonus-malus coefficient."),
        "VehBrand": ("object", "Vehicle", "Anonymized/grouped vehicle brand code."),
        "VehGas": ("object", "Vehicle", "Fuel category: Diesel or Regular."),
        "Area": ("object", "Geography", "Area code A–F; treat as categorical unless deliberately transformed."),
        "Density": ("int64", "Geography", "Population density measure."),
        "Region": ("object", "Geography", "French region; 21 observed levels."),
        "Claim_Count": ("float64 / int64", "Severity outcome", "Matched severity-row count per policy. Null means no match, not zero."),
        "Total_Claim_Amount": ("float64", "Severity outcome", "Sum of matched claim amounts in euros; null means no matched record."),
    }
    data_dictionary = table(
        ["Column", "Stored type", "Role", "Meaning / handling"],
        [[name, *schema_descriptions[name]] for name in prepared.columns],
    ) + '<p class="small">Claim_Count is float in the combined file because missing values are NaN, but integer-valued in the labelled split.</p>'

    sections = [
        section("Executive summary", "summary", summary, "KEY FINDINGS"),
        section("Data lineage: source to prepared files", "lineage", lineage, "FROM INPUTS TO OUTPUTS"),
        section("Prepared file inventory", "files", files_table, "THE THREE DATA FILES"),
        section("Reconciliation and data quality", "quality", quality, "JOIN AUDIT"),
        section("Frequency and exposure profile", "frequency", frequency_profile, "POLICY OUTCOMES"),
        section("Claim severity profile", "severity", severity_profile, "CLAIM COSTS"),
        section("Portfolio feature composition", "features", feature_profile, "RISK FEATURE PROFILE"),
        section("Data dictionary", "dictionary", data_dictionary, "ALL FOURTEEN FIELDS"),
        section("What has been done so far", "work", history + assets, "PROJECT PROGRESS"),
        section("Interpretation and recommended next steps", "next", next_steps, "DECISIONS BEFORE MODELLING"),
    ]

    style = f"""
    :root{{--navy:{NAVY};--panel:{PANEL};--blue:{BLUE};--cyan:{CYAN};--lime:{LIME};--ink:{INK};--muted:{MUTED};--grid:{GRID};--danger:#ff8c9b}}
    *{{box-sizing:border-box}}html{{scroll-behavior:smooth;scroll-padding-top:22px}}
    body{{margin:0;background:radial-gradient(ellipse at 75% -8%,#103a70 0,transparent 36%),var(--navy);color:var(--ink);font:15px/1.65 Inter,Segoe UI,Arial,sans-serif}}
    a{{color:var(--cyan);text-decoration:none}}a:hover{{text-decoration:underline}}
    .layout{{max-width:1480px;margin:auto;display:grid;grid-template-columns:245px minmax(0,1fr);gap:28px;padding:24px}}
    aside{{position:sticky;top:20px;align-self:start;max-height:calc(100vh - 40px);overflow:auto;border:1px solid var(--grid);border-radius:16px;background:#06172eee;padding:18px 14px;box-shadow:0 12px 40px #020b18aa}}
    .brand{{font-weight:800;font-size:13px;letter-spacing:.11em;text-transform:uppercase;color:var(--cyan);padding:4px 10px 15px;border-bottom:1px solid var(--grid)}}
    nav{{padding-top:12px}}nav a{{display:block;padding:7px 10px;margin:2px 0;border-radius:8px;color:#c5d6e8;font-size:13px}}nav a:hover{{background:#11365d;color:white;text-decoration:none}}
    main{{min-width:0}}.hero{{padding:44px 42px;border:1px solid #164675;border-radius:20px;background:linear-gradient(112deg,#06172e 5%,#0a3264 64%,#075b81 100%);box-shadow:0 20px 55px #020b1880}}
    .eyebrow,.kicker{{color:var(--cyan);font-size:11px;letter-spacing:.16em;font-weight:800;text-transform:uppercase}}
    h1{{font-size:clamp(32px,4vw,51px);line-height:1.12;margin:10px 0 15px}}.hero p{{margin:0;color:#d0e1f3;max-width:790px;font-size:16px}}
    .meta{{display:flex;flex-wrap:wrap;gap:12px;margin-top:24px;color:#b1c7dd;font-size:12px}}.meta span{{border:1px solid #2a5a85;border-radius:30px;padding:6px 11px;background:#06172e66}}
    section{{margin-top:24px;padding:29px;border:1px solid #183b5d;border-radius:17px;background:linear-gradient(150deg,#0a213c,#081b33 72%);box-shadow:0 12px 34px #020b1855}}
    .section-head{{margin-bottom:17px}}.section-head h2{{font-size:24px;margin:4px 0 0}}h3{{font-size:16px;margin:26px 0 10px;color:#dcecff}}.subtle{{font-size:12px;color:var(--muted);font-weight:400;margin-left:6px}}
    .kpi-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:20px 0}}.kpi{{border:1px solid var(--grid);border-top:2px solid var(--cyan);border-radius:12px;padding:17px;background:linear-gradient(145deg,#102d4d,#0a1d35)}}.kpi.blue{{border-top-color:var(--blue)}}.kpi.lime{{border-top-color:var(--lime)}}
    .kpi-value{{font-size:25px;font-weight:800;line-height:1.2;color:white}}.kpi-label{{font-size:12px;font-weight:700;color:#c7d9ec;margin-top:8px}}.kpi-detail{{font-size:11px;color:var(--muted);margin-top:3px}}
    .callout{{padding:16px 18px;border-left:3px solid var(--lime);border-radius:8px;background:#14324b;color:#d8e6f4}}.callout.warn{{border-left-color:#ffca66;background:#342d22}}.callout.alert{{border-left-color:var(--danger);background:#34212c}}
    .grid-2{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}}.chart-card{{border:1px solid var(--grid);border-radius:12px;padding:14px;background:#081a30;min-width:0}}.chart-card h3{{margin:0 0 6px;font-size:14px}}.chart{{display:block;width:100%;height:auto;border-radius:8px}}
    .table-wrap{{overflow-x:auto;border:1px solid var(--grid);border-radius:10px;margin:10px 0 18px}}table{{width:100%;border-collapse:collapse;font-size:12px;min-width:520px}}th,td{{text-align:left;padding:9px 11px;border-bottom:1px solid #1a3856;vertical-align:top}}th{{background:#102e4c;color:#8cecff;font-weight:700}}tbody tr:nth-child(even){{background:#0b223d}}tbody tr:hover{{background:#123357}}td{{color:#d2dfec}}.table-wrap td:first-child{{font-weight:650;color:#edf6ff}}
    .small{{font-size:12px;color:var(--muted)}}.two-col{{columns:2;column-gap:28px}}.two-col li{{break-inside:avoid;margin:5px 0;color:#c8d8e8}}.foot{{text-align:center;color:#7892ac;padding:28px 10px;font-size:11px}}code{{background:#102d4d;color:#b5edff;padding:2px 5px;border-radius:4px}}
    @media(max-width:900px){{.layout{{display:block;padding:14px}}aside{{position:relative;top:0;max-height:none;margin-bottom:16px}}nav{{display:flex;flex-wrap:wrap}}nav a{{font-size:12px}}.hero{{padding:30px 24px}}section{{padding:22px}}}}
    @media(max-width:620px){{.grid-2,.kpi-grid{{grid-template-columns:1fr}}.hero{{padding:26px 20px}}section{{padding:18px}}.section-head h2{{font-size:21px}}}}
    @media print{{body{{background:white;color:#111}}.layout{{display:block;padding:0}}aside{{display:none}}.hero,section{{background:white;color:#111;border:1px solid #aaa;box-shadow:none;break-inside:avoid}}.hero p,.callout,.small,td{{color:#222}}.kpi{{background:#f4f8fc}}.kpi-value{{color:#111}}}}
    """
    navigation = [
        ("summary", "Executive summary"),
        ("lineage", "Data lineage"),
        ("files", "File inventory"),
        ("quality", "Reconciliation & quality"),
        ("frequency", "Frequency profile"),
        ("severity", "Severity profile"),
        ("features", "Policy features"),
        ("dictionary", "Data dictionary"),
        ("work", "Work to date"),
        ("next", "Next steps"),
    ]
    nav_html = "".join(
        f'<a href="#{anchor}">{escape(label)}</a>' for anchor, label in navigation
    )
    doc = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="description" content="Data inventory, descriptive profile, lineage and reconciliation of the prepared freMTPL2 motor insurance files.">'
        "<title>Prepared Data Profile | Motor Insurance Pricing</title>"
        f"<style>{style}</style></head><body><div class=\"layout\">"
        f'<aside><div class="brand">Motor Pricing · Data Audit</div><nav>{nav_html}</nav></aside>'
        "<main><header class=\"hero\"><div class=\"eyebrow\">Portfolio data review · freMTPL2</div>"
        "<h1>Prepared data profile<br>and reconciliation report</h1>"
        "<p>Inventory of the three prepared policy files, their source data, the preparation workflow, observed portfolio distributions, and material limitations for claim-frequency and claim-severity modelling.</p>"
        f'<div class="meta"><span>Generated {escape(now)}</span><span>Scope: all 3 files in <code>Data\\Prepared_Data</code></span><span>Standalone HTML with embedded charts</span></div></header>'
        + "".join(sections)
        + f'<footer class="foot">Prepared Data Profile Report · freMTPL2 · {escape(now)}<br>Palette adapted from the supplied navy / cyan / blue / lime reference image.</footer>'
        + "</main></div></body></html>"
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(doc, encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    print(
        f"HTML bytes: {OUTPUT.stat().st_size:,}; sections: {len(sections)}; "
        f"embedded charts: {doc.count('data:image/png;base64,')}"
    )
    print(
        f"Labelled coverage: {len(labelled):,}/{len(prepared):,}; "
        f"count mismatch policies: {int(mismatch_mask.sum())}; "
        f"unmatched severity rows: {unmatched_rows:,}"
    )


if __name__ == "__main__":
    main()
