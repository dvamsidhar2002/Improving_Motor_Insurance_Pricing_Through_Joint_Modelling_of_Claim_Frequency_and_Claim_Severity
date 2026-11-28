"""Generate a baseline modelling and evaluation guide for this project.

Run from the repository root with:
    python Data_Analysis/generate_baseline_experiment_guide.py
"""

from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Data"
OUTPUT = ROOT / "Reports" / "Baseline_Experiment_Design_and_Evaluation.html"


def table(headers, rows):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def main():
    frequency = pd.read_csv(DATA / "freMTPL2freq.csv", low_memory=False)
    severity = pd.read_csv(DATA / "freMTPL2sev.csv", low_memory=False)
    claim_totals = severity.groupby("IDpol", as_index=False).agg(
        Claim_Count=("ClaimAmount", "size"),
        Total_Claim_Amount=("ClaimAmount", "sum"),
    )
    joined = frequency.merge(claim_totals, on="IDpol", how="left")
    severity_count = joined["Claim_Count"].fillna(0)
    valid_zero = joined["ClaimNb"].eq(0) & severity_count.eq(0)
    valid_claimant = joined["ClaimNb"].gt(0) & joined["ClaimNb"].eq(severity_count)
    cost_evaluable = valid_zero | valid_claimant
    excluded = ~cost_evaluable
    cohort_exposure = float(joined.loc[cost_evaluable, "Exposure"].sum())
    cohort_claims = int(joined.loc[cost_evaluable, "ClaimNb"].sum())
    cohort_cost = float(
        joined.loc[cost_evaluable, "Total_Claim_Amount"].fillna(0).sum()
    )
    cohort_rate = cohort_cost / cohort_exposure
    no_severity_claimant = int(
        (joined["ClaimNb"].gt(0) & joined["Claim_Count"].isna()).sum()
    )
    mismatch_count = int(
        (
            joined["Claim_Count"].notna()
            & joined["ClaimNb"].ne(joined["Claim_Count"])
        ).sum()
    )
    unmatched_severity = ~severity["IDpol"].isin(frequency["IDpol"])
    now = datetime.now().astimezone().strftime("%d %B %Y, %H:%M %Z")

    split_table = table(
        ["Stage", "Suggested share", "Use"],
        [
            ["Training", "70%", "Fit models and preprocessing; estimate coefficients."],
            ["Validation", "15%", "Choose transformations, model settings and Tweedie power."],
            ["Final test", "15%", "One final, held-out comparison after choices are frozen."],
        ],
    )
    experiments = table(
        ["ID", "Experiment", "Rows and target", "Baseline setup", "Question answered"],
        [
            [
                "F0",
                "Constant frequency",
                "One training policy row; ClaimNb and Exposure",
                "Training portfolio claims divided by training exposure; same annual rate for each policy.",
                "Does segmentation improve on the portfolio-average rate?",
            ],
            [
                "F1",
                "Poisson GLM",
                "All training policies; target ClaimNb",
                "Log link with log(Exposure) offset; categorical predictors as factors and documented numeric terms.",
                "How much does a conventional actuarial frequency model improve fit and risk ranking?",
            ],
            [
                "F2",
                "Smooth-term GLM (optional)",
                "Same policies and target as F1",
                "Add pre-specified splines for plausible nonlinear numeric effects; select complexity on validation.",
                "Are nonlinearities worth keeping before moving to tree models?",
            ],
            [
                "S0",
                "Constant severity",
                "Claim-level rows belonging to eligible training policies; ClaimAmount",
                "Predict the training claim-weighted mean amount for each claim.",
                "Does risk segmentation improve on average cost per claim?",
            ],
            [
                "S1",
                "Gamma GLM",
                "Same training claim records; positive ClaimAmount",
                "Gamma family with log link; policy features repeated per claim; keep all claims for a policy in one split.",
                "Do conventional risk factors explain conditional claim size?",
            ],
            [
                "P0",
                "Constant pure premium",
                "Eligible training policies, including verified zero-cost policies",
                "Training total cost divided by training exposure; one annual cost rate for all policies.",
                "Does any risk model outperform the portfolio-average cost rate?",
            ],
            [
                "P1",
                "Frequency x severity",
                "Same eligible training cohort for both components",
                "Poisson GLM annual frequency multiplied by Gamma GLM mean severity.",
                "What pure-premium baseline results from separate frequency and severity models?",
            ],
            [
                "P2",
                "Tweedie GLM",
                "Same eligible training policy rows, including zeros",
                "Compound Poisson-Gamma model; target total cost per exposure-year and weight by Exposure.",
                "Can one direct cost model match or improve the two-part baseline?",
            ],
        ],
    )
    metrics = table(
        ["Target", "Primary test metric", "Required diagnostics"],
        [
            [
                "Frequency",
                "Exposure-weighted mean Poisson deviance for annual claim rate",
                "Observed vs predicted total claims; actual and predicted claims/exposure by risk decile; stability by age and region.",
            ],
            [
                "Severity",
                "Mean Gamma deviance on held-out positive claim records",
                "Observed vs predicted total severity; MAE and RMSE as secondary measures; inspect tail claims and large-loss sensitivity.",
            ],
            [
                "Pure premium",
                "Exposure-weighted Tweedie deviance on cost per exposure-year, with one fixed power for all candidates",
                "Observed vs predicted total cost; calibration and lift by risk decile; Gini convention, age and region groups.",
            ],
        ],
    )
    guide_sections = [
        (
            "summary",
            "1. What to establish first",
            f"""
            <div class="alert"><b>Do not train from Prepared_Data_Labelled.csv alone.</b>
            It contains severity-bearing policies but omits the verified zero-claim policies
            needed to train frequency and pure-premium models. Start from the full
            policy-level file, and construct a documented common cost-evaluable cohort.</div>
            <div class="cards">
              <div class="card"><strong>{len(frequency):,}</strong><span>policy rows for the full frequency benchmark</span></div>
              <div class="card"><strong>{int(valid_zero.sum()):,}</strong><span>verified zero-claim policies in the cost cohort</span></div>
              <div class="card"><strong>{int(valid_claimant.sum()):,}</strong><span>claim-positive policies with matching severity counts</span></div>
              <div class="card"><strong>{int(cost_evaluable.sum()):,}</strong><span>provisional cost-evaluable policy rows</span></div>
              <div class="card"><strong>{int(excluded.sum()):,}</strong><span>policies excluded from cost-model comparisons</span></div>
              <div class="card"><strong>{cohort_rate:,.2f}</strong><span>EUR per exposure-year in the provisional cost cohort</span></div>
            </div>
            <p>The verified cost cohort currently comprises policies where either
            <code>ClaimNb = 0</code> and no severity record is present, or
            <code>ClaimNb</code> equals the number of matched severity rows. It contains
            {int(valid_zero.sum()):,} zero-claim policies and {int(valid_claimant.sum()):,}
            claim-positive policies, with {cohort_exposure:,.3f} exposure years,
            {cohort_claims:,} claims and EUR {cohort_cost:,.2f} total recorded cost.
            This is a working cohort definition, not an assertion that unresolved records
            are correct.</p>
            <p>The full frequency benchmark can use all {len(frequency):,} policies.
            For the main pure-premium comparison, fit frequency, severity and Tweedie
            models on the same eligible cohort and compare them on the same held-out
            eligible policies.</p>
            """,
        ),
        (
            "split",
            "2. Split policies before modelling",
            f"""
            <p>Use a single master split of <b>policy IDs</b> before creating claim-level
            training rows. A reasonable first design is 70% / 15% / 15% with a recorded
            random seed (for example, <code>20261128</code>). Stratify at policy level
            by claim status or a small claim-count band where feasible. Every claim
            belonging to one policy must remain in that policy's partition.</p>
            {split_table}
            <div class="note"><b>Recommended evaluation structure:</b> the primary
            comparison uses only cost-evaluable train/validation/test policies. A
            separate frequency benchmark uses all valid policies under the same ID
            assignments. Also report full-policy and cost-cohort frequency results to
            show how restricting to complete severity records changes the population.</div>
            <ul>
              <li>Fit imputers, category encoders, scaling, spline knots and any
              data-driven caps using training rows only; apply the fitted transforms to
              validation and test.</li>
              <li>Use validation for model/formula choices and hyperparameters. Once
              choices are frozen, optionally refit on train + validation and evaluate
              the untouched test split once.</li>
              <li>The data contain no explicit future-period field in this setup.
              A random split estimates performance on similar records, not future-year
              performance; say so in the write-up.</li>
              <li>Do not oversample claimants for the primary test metrics. Preserve
              the portfolio claim prevalence and use exposure-aware scoring.</li>
            </ul>
            """,
        ),
        (
            "cohort",
            "3. Build targets without label leakage",
            f"""
            <h3>Frequency cohort</h3>
            <p>One row per policy, including all zero-claim policies. The target is
            <code>ClaimNb</code>; exposure is handled as an offset or exposure weight.
            Do not duplicate these rows by joining raw claim records.</p>
            <h3>Provisional pure-premium cohort</h3>
            <p>For a zero-claim policy with no severity rows, total cost is zero.
            For a claimant, require that reported <code>ClaimNb</code> equals the
            number of matched severity records. The current files yield
            {int(cost_evaluable.sum()):,} eligible policies; exclude
            {no_severity_claimant:,} claim-positive policies with no severity record
            and {mismatch_count:,} count-mismatched policy. Severity records for
            {int(severity.loc[unmatched_severity, 'IDpol'].nunique()):,} unmatched
            IDs ({int(unmatched_severity.sum()):,} claim rows) cannot be attached to
            policy features.</p>
            <p>The current <code>Prepared_Data_Unlabelled.csv</code> combines verified
            zero-claim rows with claim-positive policies whose severity is missing.
            Do not interpret that entire file as zero-cost. Resolve the 255 exact
            duplicate severity rows before finalizing the analysis; do not remove them
            automatically, since equal records may be legitimate claims.</p>
            <h3>Pricing-time predictors</h3>
            <p>Candidate features: <code>VehPower</code>, <code>VehAge</code>,
            <code>DrivAge</code>, <code>BonusMalus</code>, <code>VehBrand</code>,
            <code>VehGas</code>, <code>Area</code>, <code>Density</code> and
            <code>Region</code>. Exclude <code>IDpol</code>,
            <code>ClaimNb</code> from severity/pure-premium predictors,
            <code>Claim_Count</code>, <code>Total_Claim_Amount</code>, and any
            claim-derived value. Exposure is used as duration/offset/weight, not as a
            pricing feature for an annual rate.</p>
            """,
        ),
        (
            "experiments",
            "4. Baseline experiment matrix",
            f"""
            {experiments}
            <p>For F1, use a Poisson count model with <code>log(Exposure)</code> as an
            offset. An equivalent implementation is to model
            <code>ClaimNb / Exposure</code> with <code>Exposure</code> as sample
            weights, if the estimator's objective is truly Poisson and the offset
            equivalence is respected. For S1, use only positive claim records; do not
            add non-claim policies as zero-severity observations. For P2, include
            verified zero-cost policies and use a compound Poisson-Gamma Tweedie power
            between 1 and 2.</p>
            <p>Fit each component of P1 on the same training cost cohort. Its output
            is expected claims per exposure-year multiplied by expected euros per
            claim, giving expected euros per exposure-year. For a policy with exposure
            <code>E</code>, expected total cost over that observed period is
            <code>predicted annual cost rate * E</code>.</p>
            <p><b>Interpretation:</b> the frequency-times-severity product is a transparent
            expected-cost baseline, but fitting two separate conditional models is not
            the same as a fully joint distribution model. Check whether claim frequency
            and severity remain associated after conditioning on the available features;
            compare the product with the direct Tweedie model and treat residual
            dependence as a modelling limitation.</p>
            """,
        ),
        (
            "metrics",
            "5. What to score and inspect",
            f"""
            {metrics}
            <h3>Exposure-weighted frequency deviance</h3>
            <div class="formula">For policy i: y_i = ClaimNb_i / Exposure_i; w_i = Exposure_i.<br>
            Score = 2 * sum(w_i * [y_i * log(y_i / rate_hat_i) - (y_i - rate_hat_i)]) / sum(w_i).<br>
            Define the y_i = 0 log term as zero. Lower is better.</div>
            <p>This scores annual rates while respecting different observed policy
            durations. Also compare observed total claims,
            <code>sum(ClaimNb)</code>, with expected total claims,
            <code>sum(predicted annual rate * Exposure)</code>.</p>
            <h3>Calibration and lift</h3>
            <ul>
              <li>Sort held-out policies by predicted annual rate or pure-premium rate
              and form deciles using predictions only.</li>
              <li>For each frequency decile report policy count, exposure, observed
              claims, observed claims/exposure, predicted claims/exposure and observed
              to expected claims.</li>
              <li>For each pure-premium decile report policy count, exposure, observed
              claim cost, observed cost/exposure, predicted cost/exposure and observed
              to expected cost.</li>
              <li>For severity, report positive claim count, observed and predicted
              mean/total amounts, Gamma deviance, MAE and RMSE. Inspect large losses
              separately; do not hide them through unreported clipping.</li>
              <li>Report a Gini/concentration measure only with its ranking direction,
              exposure weighting and normalization convention stated. Good ranking
              does not guarantee calibrated price levels.</li>
            </ul>
            <p>Use the exact same test policies and a fixed Tweedie deviance power for
            every pure-premium candidate. Add uncertainty intervals or repeated
            policy-level splits where feasible, but keep the final held-out test
            separate from model selection.</p>
            """,
        ),
        (
            "workflow",
            "6. Practical run order",
            """
            <ol class="steps">
              <li><b>Freeze and audit inputs.</b> Record source file hashes/versions,
              reconcile severity duplicates and unmatched records, and save the final
              cost-cohort definition.</li>
              <li><b>Create a master ID split.</b> Save the policy-to-split mapping
              once; reuse it for all models and claim-level severity rows.</li>
              <li><b>Fit F0 and S0.</b> Establish the portfolio-rate and global-mean
              references. Store training estimates and validation/test predictions.</li>
              <li><b>Fit F1, S1, P1 and P2.</b> Keep the main effects and transforms
              documented; select any tuning choices on validation only.</li>
              <li><b>Check diagnostics.</b> Review convergence, coefficient
              direction/magnitude, residual patterns, extreme losses, aggregate
              totals and calibration by risk decile.</li>
              <li><b>Freeze the protocol.</b> Save code version, seed, cohort IDs,
              features, formula, preprocessing, package versions and selected
              hyperparameters.</li>
              <li><b>Evaluate once on test.</b> Compare all candidates on the common
              test cohort and include the full-population frequency result separately.</li>
              <li><b>Only then add ML.</b> Compare Poisson frequency boosting, a
              positive-claim severity model and Tweedie pure-premium boosting on
              identical splits, targets and metrics.</li>
            </ol>
            """,
        ),
        (
            "interpret",
            "7. How to decide whether a model is better",
            """
            <div class="goodbad">
              <div><h3>Evidence of a useful improvement</h3><ul>
                <li>Lower primary deviance on the untouched test set, not just training fit.</li>
                <li>Better aggregate observed/expected totals and stable decile calibration.</li>
                <li>Gains persist across age and region checks and are not driven by one extreme claim.</li>
                <li>Risk ranking improves without material deterioration in pricing-level calibration.</li>
                <li>Improvement is large enough to justify added complexity and is reproducible.</li>
              </ul></div>
              <div><h3>Warning signs</h3><ul>
                <li>Excellent training score but weak validation/test score: overfitting or leakage.</li>
                <li>Good Gini but systematic under/overprediction: ranking without calibration.</li>
                <li>Comparisons use different policies, exposure handling, target definitions or Tweedie powers.</li>
                <li>Near-zero unlabelled costs were imputed despite positive ClaimNb.</li>
                <li>One large loss dominates RMSE or subgroup totals; results change sharply under sensitivity checks.</li>
              </ul></div>
            </div>
            <p>Do not pick a winner from one metric. Present a compact scorecard covering
            predictive deviance, aggregate calibration, decile lift, subgroup stability,
            uncertainty and operational simplicity.</p>
            """,
        ),
        (
            "record",
            "8. Experiment log template",
            table(
                ["Item", "Record for every run"],
                [
                    ["Identity", "Experiment ID, date, code commit, package versions, random seed."],
                    ["Population", "Train/validation/test policy counts, cost eligibility rule, exclusions and exposure totals."],
                    ["Targets", "Frequency, severity or cost definition; units; zero-cost handling."],
                    ["Features", "Pricing-time predictors, encoding, transformations and training-only fit procedure."],
                    ["Model", "Formula/family/link, offset or weights, hyperparameters and convergence status."],
                    ["Selection", "Validation metric used; all tried settings; selected settings and rationale."],
                    ["Test results", "Primary deviance, aggregate actual/expected, calibration deciles, subgroup checks and uncertainty."],
                    ["Caveats", "Missing labels, unmatched IDs, duplicate claim review, large-loss sensitivity and random-split limitation."],
                ],
            ),
        ),
    ]

    navigation = [
        ("summary", "Start here"),
        ("split", "Split design"),
        ("cohort", "Cohort & leakage"),
        ("experiments", "Baseline matrix"),
        ("metrics", "Metrics & calibration"),
        ("workflow", "Run order"),
        ("interpret", "Decision criteria"),
        ("record", "Experiment log"),
    ]
    nav = "".join(
        f'<a href="#{anchor}">{escape(label)}</a>' for anchor, label in navigation
    )
    body_sections = "".join(
        f'<section id="{anchor}"><div class="kicker">BASELINE EXPERIMENT GUIDE</div>'
        f"<h2>{title}</h2>{content}</section>"
        for anchor, title, content in guide_sections
    )
    css = """
    :root{--navy:#06172e;--panel:#0b2342;--blue:#238cf4;--cyan:#11d5ee;--lime:#b7f36b;--ink:#e8f2ff;--muted:#9db4ce;--grid:#244365}
    *{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:18px}
    body{margin:0;background:radial-gradient(ellipse at 75% -8%,#103a70 0,transparent 36%),var(--navy);color:var(--ink);font:15px/1.65 Inter,Segoe UI,Arial,sans-serif}
    .layout{max-width:1480px;margin:auto;display:grid;grid-template-columns:245px minmax(0,1fr);gap:28px;padding:24px}
    aside{position:sticky;top:20px;align-self:start;max-height:calc(100vh - 40px);overflow:auto;border:1px solid var(--grid);border-radius:16px;background:#06172eee;padding:18px 14px}
    .brand{font-weight:800;font-size:13px;letter-spacing:.11em;text-transform:uppercase;color:var(--cyan);padding:4px 10px 15px;border-bottom:1px solid var(--grid)}
    nav{padding-top:12px}nav a{display:block;padding:7px 10px;margin:2px 0;border-radius:8px;color:#c5d6e8;font-size:13px;text-decoration:none}nav a:hover{background:#11365d;color:white}
    main{min-width:0}.hero{padding:42px;border:1px solid #164675;border-radius:20px;background:linear-gradient(112deg,#06172e 5%,#0a3264 64%,#075b81 100%);box-shadow:0 20px 55px #020b1880}
    .eyebrow,.kicker{color:var(--cyan);font-size:11px;letter-spacing:.16em;font-weight:800;text-transform:uppercase}
    h1{font-size:clamp(32px,4vw,49px);line-height:1.12;margin:10px 0 15px}.hero p{margin:0;color:#d0e1f3;max-width:850px;font-size:16px}
    .meta{display:flex;flex-wrap:wrap;gap:12px;margin-top:24px;color:#b1c7dd;font-size:12px}.meta span{border:1px solid #2a5a85;border-radius:30px;padding:6px 11px;background:#06172e66}
    section{margin-top:22px;padding:28px;border:1px solid #183b5d;border-radius:17px;background:linear-gradient(150deg,#0a213c,#081b33 72%);box-shadow:0 12px 34px #020b1855}
    h2{font-size:23px;margin:5px 0 17px}h3{font-size:16px;margin:24px 0 9px;color:#dcecff}
    .cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:18px 0}
    .card{border:1px solid var(--grid);border-top:2px solid var(--cyan);border-radius:12px;padding:16px;background:linear-gradient(145deg,#102d4d,#0a1d35)}
    .card:nth-child(3n+2){border-top-color:var(--blue)}.card:nth-child(3n){border-top-color:var(--lime)}
    .card strong{display:block;font-size:24px;line-height:1.2;color:white}.card span{display:block;font-size:12px;color:#bdcfe1;margin-top:7px}
    .alert,.note{padding:15px 18px;border-left:3px solid var(--lime);border-radius:8px;background:#14324b;color:#d8e6f4;margin:14px 0}
    .alert{border-left-color:#ff8c9b;background:#34212c}.note{border-left-color:var(--cyan)}
    .table-wrap{overflow-x:auto;border:1px solid var(--grid);border-radius:10px;margin:12px 0 18px}
    table{width:100%;border-collapse:collapse;font-size:12px;min-width:580px}th,td{text-align:left;padding:10px 11px;border-bottom:1px solid #1a3856;vertical-align:top}
    th{background:#102e4c;color:#8cecff;font-weight:700}tbody tr:nth-child(even){background:#0b223d}td{color:#d2dfec}td:first-child{font-weight:650;color:#edf6ff}
    code{background:#102d4d;color:#b5edff;padding:2px 5px;border-radius:4px}p,li{color:#d0deec}ul,ol{padding-left:23px}li{margin:6px 0}
    .formula{background:#07182c;border:1px solid var(--grid);border-radius:10px;padding:16px;color:#b9ecff;font-family:Consolas,monospace;font-size:13px;line-height:1.9;overflow-x:auto}
    .goodbad{display:grid;grid-template-columns:1fr 1fr;gap:16px}.goodbad>div{border:1px solid var(--grid);border-radius:12px;padding:8px 17px;background:#0a1d35}.goodbad>div:first-child{border-top:2px solid var(--lime)}.goodbad>div:last-child{border-top:2px solid #ff8c9b}
    .footer{text-align:center;color:#7892ac;padding:26px 8px;font-size:11px}
    @media(max-width:900px){.layout{display:block;padding:14px}aside{position:relative;top:0;max-height:none;margin-bottom:16px}nav{display:flex;flex-wrap:wrap}.hero{padding:30px 24px}section{padding:22px}}
    @media(max-width:620px){.cards,.goodbad{grid-template-columns:1fr}.hero{padding:25px 19px}section{padding:18px}}
    @media print{body{background:white;color:#111}.layout{display:block;padding:0}aside{display:none}.hero,section{background:white;color:#111;border:1px solid #aaa;box-shadow:none;break-inside:avoid}.hero p,p,li,td{color:#222}.card{background:#f4f8fc}.card strong{color:#111}}
    """
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="Leakage-safe baseline modelling, train/validation/test split, and evaluation guide for motor insurance claims.">
<title>Baseline Experiment Design | Motor Insurance Pricing</title><style>{css}</style></head>
<body><div class="layout"><aside><div class="brand">Motor Pricing · Experiment Design</div><nav>{nav}</nav></aside>
<main><header class="hero"><div class="eyebrow">Frequency · Severity · Pure Premium</div>
<h1>Baseline experiment design<br>and evaluation guide</h1>
<p>A practical protocol for splitting policies, fitting actuarial baselines, comparing models fairly, and deciding what the test results mean. This is a proposed plan; it does not claim that any model has been trained.</p>
<div class="meta"><span>Generated {escape(now)}</span><span>Current source-data audit</span><span>Palette: navy / cyan / blue / lime</span></div></header>
{body_sections}
<footer class="footer">Baseline Experiment Design & Evaluation · Generated {escape(now)}<br>Recommendations are based on the project's current freMTPL2 files and documented research questions.</footer>
</main></div></body></html>"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(document, encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    print(
        f"Eligible cost policies: {int(cost_evaluable.sum()):,}; "
        f"verified zero claims: {int(valid_zero.sum()):,}; "
        f"matched claimants: {int(valid_claimant.sum()):,}; "
        f"excluded: {int(excluded.sum()):,}"
    )
    print(f"HTML bytes: {OUTPUT.stat().st_size:,}; sections: {len(guide_sections)}")


if __name__ == "__main__":
    main()
