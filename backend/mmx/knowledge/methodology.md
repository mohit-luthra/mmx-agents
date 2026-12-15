# MMX Agents: methodology and operating guide

This file is the single source of truth for what the workbench measures, how, and why. The Insights Agent answers
concept questions only from these sections and cites them as [kb:<id>]; the Methodology page shows the same text.
Each section starts with `## <title>` followed by an `id:` line and a `keywords:` line.

## What the workbench does
id: overview
keywords: what is this, purpose, scope, workbench, mmx, goals, brief, overview, media roi, multi-brand

The workbench builds and uses Media ROI (marketing-mix) models for a multi-brand consumer goods company. It serves three goals:
- Goal 1, analytical dataset faster: the Data Agent profiles raw files, runs validators, and applies or proposes fixes as a replayable recipe. Raw files are never changed.
- Goal 2, final model faster: the Model Agent reads a locked scorecard, refits one change at a time and keeps only improvements; lift studies are added through calibration.
- Goal 3, insights faster: the Insights Agent answers questions through read-only tools, and the Scenario Agent turns budget goals into optimizer runs.

The model, ROI, decomposition and optimizer are deterministic code. Agents choose, explain and propose; people approve anything that changes meaning.

## Agentic vs deterministic parts
id: agentic-vs-deterministic
keywords: agentic, deterministic, llm, which parts, automation, human in the loop, tiers, approval, what does the llm do

What the LLM does: picks among options the code generated (which fix, which experiment, which tool), fills typed requests, and writes explanations.
What it never does: compute a number, change data, fit a model, or approve its own action.
- Deterministic: validators, fixes, the panel build, the Bayesian model, ROI, Shapley decomposition, the plan simulator, the optimizer, every gate and check.
- Agentic: the Data Agent's plan, the Model Agent's choice of experiment, the Insights Agent's tool choice and wording, the Scenario Agent's request and narrative.
- Human: approving meaning-changing fixes, calibration priors and the champion model; saving scenarios.

Action tiers: Tier 0 is read-only; Tier 1 is a mechanical fix applied with proof (before/after evidence) and reversible; Tier 2 changes meaning and needs an approval token bound to the exact parameters.

## The four agents
id: agents
keywords: agents, data agent, model agent, insights agent, scenario agent, what each agent does, loop, observe plan act verify

Every agent runs a bounded loop: observe, plan, act, verify, escalate. Each step is logged with its source (live LLM, deterministic or fallback).
- Data Agent: profiles each brand file, runs the validators, picks among each issue's fix options, applies Tier 1 fixes with proof and sends Tier 2 fixes to Approvals.
- Model Agent: reads the active model's locked scorecard, proposes exactly one change (sampler settings, one more seasonality harmonic, or the fallback specification), refits it as a new version and keeps it only if the scorecard improves; at most 2 experiments per run. It also lists what refitting cannot fix (co-flighted channels, wide intervals) with the remedy, usually a lift study or geo test.
- Insights Agent: classifies the question, chooses read-only tools, composes an answer, and passes it through the gates (numbers, claims, citations, thresholds). It regenerates once; otherwise it shows the tool table or the cited passage.
- Scenario Agent: turns a budget goal into a typed request for the optimizer, runs it, and narrates the result with its uncertainty.

With the LLM off, every page still works: the Data Agent plans with deterministic defaults, Insights becomes a question menu, and the Scenario planner is a form.

## ROAS (return on ad spend)
id: roas
keywords: roas, return on ad spend, roi, return on investment, what is roi, incremental revenue, revenue per rupee

ROAS = incremental revenue ÷ media spend.
Incremental revenue is the revenue that would not have happened without the channel. It cannot be observed (a quarter cannot be run twice), so the model estimates it: it predicts revenue with the channel on, again with the channel switched off, and takes the gap, including carryover. ROAS of 2.0 means ₹1 of media brought ₹2 of extra sales.
ROAS is not profit: see [kb:profit-return].

## Profit return and why profit, not revenue
id: profit-return
keywords: profit return, why profit, why not revenue, profitability, makes money, contribution profit, roi definition, what is roi, roi, margin

Profit return = incremental revenue × effective margin ÷ spend = ROAS × effective margin.
Why: revenue is not what the company keeps. With ROAS 2.0 and a 40% margin, ₹1 of media returns ₹0.80 of profit, so it loses ₹0.20 per rupee. An optimizer that maximised revenue would keep funding it.
Profit return has one breakeven for every channel: 1.0. Above 1.0 the channel pays for itself in the short term; below 1.0 it does not.
It is contribution profit (before fixed costs) over the short-term window: see [kb:short-term].

## Effective margin and breakeven ROAS
id: breakeven
keywords: breakeven, break even, breakeven roas, effective margin, margin by channel, sales channel margin, gt mt ecom qcom

Margins differ by sales channel (general trade, modern trade, e-commerce, quick commerce). The model knows where each channel's extra sales land, so the effective margin is the margin weighted by that mix.
Breakeven ROAS = 1 ÷ effective margin. At a 41% effective margin, a channel needs ROAS 2.44 to break even.
Marginal effective margin uses the mix of the next rupee's extra sales.

## Average vs marginal return (mROAS)
id: marginal
keywords: mroas, marginal roas, marginal profit return, next rupee, average vs marginal, saturation, diminishing returns

Average return answers "what did all the spend earn?". Marginal return answers "what does the next rupee earn?".
mROAS = extra revenue from a small increase in spend ÷ that increase, at today's spend. Marginal profit return = mROAS × marginal effective margin.
Because returns diminish, the next rupee usually earns less than the average one. Budget decisions use marginal returns; a channel can be profitable on average and still not deserve more money.
The ratio mROAS ÷ ROAS reads saturation: below 0.4 strongly saturated, below 0.75 moderately saturated, otherwise not saturated.

## Expected values, intervals and posterior draws
id: uncertainty
keywords: expected, expected value, mean, posterior, draws, uncertainty, interval, 90% interval, credible interval, true roi, is this the true roi, estimate

Every result is an estimate, not the true value. The Bayesian model returns many plausible versions of the world (posterior draws), all consistent with the data and the priors; the workbench keeps 200 of them for ROI and 100 for the decomposition. Each metric is computed in every version:
- Mean (the expected value): the average across versions, the best single guess.
- 90% interval: the range from the 5th to the 95th percentile. Every interval in the workbench is a 90% interval.
- Probabilities such as P(profit return > 1): the share of versions where the statement is true.
The true incremental ROI is never observed. Two things show how close the estimate is: on synthetic data, the sealed truth (interval coverage); on real data, experiments fed in through calibration ([kb:calibration]).

## Decision labels and probabilities
id: decision-labels
keywords: decision label, chance of making money, 8 in 10, in 10 chance, p profitable, probability, likely profitable, not distinguishable, verdict

P(profitable) = P(profit return > 1), the share of posterior draws where the channel pays back.
- P ≥ 0.8: likely profitable.
- P ≤ 0.2: likely loss-making.
- Between 0.2 and 0.8: not distinguishable from breakeven.
The label "7 in 10 chance this spend makes money" is P(profitable) rounded to tenths. It is followed by how well the channel is measured: Measured, Borrowed from a sister brand, or Prior-dominated.
Comparisons use the same rule: if P(A > B) is between 0.2 and 0.8, A and B are not distinguishable.

## Short-term scope and what is not credited
id: short-term
keywords: short term, long term, brand building, carryover window, what is not counted, limitations, tv loss making, why is tv loss making

ROI counts the effect during the plan period plus 8 weeks of carryover. Long-term brand building (base sales growth over years) is not credited.
So a profit return below 1.0 means "does not pay back in the short term", not necessarily "wasted". TV and other ATL media are most affected.
Profit is contribution profit: incremental revenue × margin, before fixed costs.

## Adstock and saturation
id: adstock-saturation
keywords: adstock, carryover, decay, saturation, hill, response curve, diminishing returns, lag

Adstock (carryover): a week's media keeps working for the following weeks with geometric decay; the decay rate is estimated per channel (prior Beta(2, 2)) over up to 8 lagged weeks.
Saturation: the effect of adstocked exposure follows a Hill curve, so each extra unit adds less than the one before. Its half-saturation point and slope are estimated per channel.
Response curves show incremental revenue as the whole plan of a channel is scaled from 0× to 2× of last year, with the 90% band; the region beyond the historical range is shaded because the curve there is extrapolated.

## The Bayesian hierarchical model
id: model
keywords: model, bayesian, hierarchical, hierarchy, pooling, specification, champion, likelihood, priors, structure, equation, log scale

The model explains log volume per brand, sales channel and week with:
- an intercept and trend per brand and sales channel (the baseline);
- seasonality (Fourier harmonics, order 2 by default, up to 3) and festive pulses;
- price index (elasticity prior centred at −1.0), weighted distribution, temporary price reductions, the post-promo dip and display;
- national media at brand level with adstock and saturation, split across sales channels by estimated weights;
- retail media (Amazon Ads, Blinkit Ads) in its own sales channel only;
- an umbrella halo across brands.
Hierarchy: media effects are pooled by media type across brands, so a brand with little data borrows strength from the others; a launch brand borrows directly from its parent brand.
Errors: a Gaussian mixture with an outlier component (κ = 3) and correlation across sales channels (LKJ prior). The fallback specification drops pooling and uses Gaussian errors.

## Why Bayesian MCMC (PyMC and nutpie)
id: why-bayesian
keywords: why bayesian, why mcmc, why pymc, why nutpie, mcmc, nuts, sampling, why not regression, priors

Why Bayesian: media data is short and collinear, so point estimates are unstable. Priors encode what is known (effects are positive, returns diminish), the hierarchy shares information across brands, and the posterior gives honest uncertainty for every number, which the decision labels and the optimizer use.
Why MCMC: the model is non-linear (adstock, saturation, mixture errors), so there is no closed form; NUTS sampling explores the full posterior.
Why PyMC and nutpie: PyMC states the model clearly in Python; nutpie is a fast Rust NUTS sampler that needs no C compiler. Fits run in a separate process with a time limit and a progress heartbeat.

## Fit modes and the locked scorecard
id: scorecard
keywords: scorecard, quick, validation, full, fit modes, certified, preliminary, r-hat, ess, divergences, mape, holdout, checks, convergence

Fit modes: quick (2 chains × 250 tune + 250 draws, screening), validation (quick with the last 13 weeks held out and scored once), full (4 chains × 1,000 tune + 1,000 draws; the only mode that can certify ROI).
The scorecard is locked: agents can read it, not change it. Main checks:
- Max R-hat below 1.01 strict, below 1.05 acceptable (chains agree).
- Min bulk ESS above 400 for a full fit (enough independent draws).
- Divergent transitions: 0.
- In-sample MAPE below 10%; holdout MAPE below 15%.
- Price elasticity negative with P above 0.9; baseline share not below 20%.
- Residual autocorrelation below 0.3.
A full fit whose scorecard passes is certified; everything else is labelled preliminary.

## Model Agent experiments
id: experiments
keywords: experiments, model agent, why experiments, what experiments, target accept, fourier, harmonic, champion, keep or reject, refit

The Model Agent improves the model one change at a time so every improvement is attributable:
- Sampler: raise target_accept to 0.95 and tune longer, when R-hat, ESS or divergences warn. The model is unchanged.
- Seasonality: add one Fourier harmonic (order 2 to 3, capped at 3) when residual autocorrelation warns.
- Fallback specification: only when structural checks fail.
Each change is refit as a new version and kept only if the locked scorecard improves. The agent recommends a champion; a person makes it active. New fits start from the active model's settings, so accepted changes carry forward.

## Collinearity and why refitting cannot fix it
id: collinearity
keywords: collinearity, co-flighted, correlated channels, tv and youtube, trade off, wide interval, identification, geo test

When two channels were always bought together (for example TV and YouTube, correlation 0.74), history cannot separate their effects: the model can trade ROI between them and still fit sales equally well. More data of the same kind or more sampling does not fix this.
The remedy is new information: a lift study or a geo test that varies one channel independently, fed back through calibration ([kb:calibration]). Until then, budget moves on such channels are labelled weakly supported.

## Calibration with lift studies
id: calibration
keywords: calibration, lift study, geo test, experiment, prior, calibrate, incrementality test, conversion lift, approve prior

Calibration adds an experiment's result to the model as a prior on that channel's ROAS. Steps:
1. Estimand: the study must measure incremental revenue ROAS, or a % sales lift that is converted with stated assumptions and widened ×1.25. Awareness lifts are declined (not the same quantity).
2. Overlap: a study inside the modelling window is widened ×1.5 so the data is not counted twice.
3. Prior: log ROAS ~ Normal, centred on the study, with a spread never tighter than the study's own interval.
4. A person approves the exact prior (Tier 2); the approval is bound to its parameters.
5. Refit as a new version and compare with the uncalibrated model on the scorecard and the Results page.
The agent never sets a channel's ROI by hand; the data and the study are combined by the model.

## Shapley decomposition
id: shapley
keywords: shapley, decomposition, contribution, contributions, what drives revenue, drivers, waterfall, bridge, due to, why did revenue change, attribution

Because the model is multiplicative, effects interact, so "remove one driver" depends on what else is removed. Grouped Shapley values solve this: each driver group (each media channel, price, distribution, promo, seasonality, halo) gets its average marginal contribution over 200 random orderings, computed on the revenue scale for 100 posterior draws.
The contributions add up exactly to predicted revenue (baseline + contributions = prediction). "Removed" means: media exposure = 0, promo = 0, price at its reference, distribution at its period mean; the intercept and trend are the baseline and are never removed.
The revenue bridge between two periods uses the change in each driver's contribution, so it reconciles exactly.

## Media-driven share and the base line
id: media-share
keywords: media share, media driven, base, baseline, base sales, actual vs predicted, incremental, gap above base

The headline media-driven share is the Shapley contribution of all media (national, retail media and halo) as a share of predicted revenue.
The weekly fit chart shows the base line: expected revenue with all media and the halo switched off at once, everything else unchanged. The gap above it is media-driven revenue. The two numbers differ slightly because media effects multiply with the base rather than add.

## The plan simulator and optimizer
id: optimizer
keywords: optimizer, optimization, budget, reallocation, scenario, goal seek, sizing, cut, slsqp, constraints, checks, plan quarter, frontier

Scenarios run on a plan quarter: the same quarter last year (13 weeks) plus an 8-week tail for carryover, with prices, distribution, promo and seasonality held at last year's values.
The objective is expected contribution profit, never revenue. Modes: better mix with each brand's budget fixed, portfolio across brands, goal-seek (minimum spend for a revenue target, in expectation or with a probability such as 80%), sizing (spend while the marginal profit return exceeds a hurdle), cut (smallest loss for a cut).
Constraints: each channel between 0.7× and 1.3× of last year by default, weekly spend at most 1.2× its historical maximum, budget pots (ATL, BTL, digital, retail) separate unless allowed to move.
Checks on every solution: multi-start agreement, bounds, budgets, equal marginal profit within each budget group, and no better neighbour. Infeasible plans name the binding constraint and what to relax.
The budget frontier re-optimises at total budgets from 0.2× to 1.5× of last year and plots net profit after media spend.

## Promotion and discount ROI
id: promo-roi
keywords: promo, promotion, discount, tpr, temporary price reduction, promo roi, discount roi, trade spend

Promo ROI = incremental revenue from promotions ÷ discount cost.
- Incremental promo revenue: the Shapley contribution of the promo group (temporary price reductions, the post-promo dip and display), with its 90% interval.
- Discount cost: the revenue given away on every unit sold in promo weeks = units × pre-discount price × discount depth, from the observed data.
- Promo profit return: incremental promo revenue × effective margin ÷ discount cost; breakeven 1.0.
Display costs and retailer funding are not in the data, so the cost side is the discount only.

## Model fit, holdout and accuracy
id: accuracy
keywords: accuracy, mape, holdout, validation, fit, actual vs predicted, out of sample, overfitting

In-sample MAPE measures how closely predictions track actual brand-week sales. It is reported but cannot show over-fitting.
The validation fit holds out the last 13 weeks: the model never sees them, then predicts them once. Holdout MAPE below 15% passes. The fit chart shades the held-out weeks.
On synthetic data, ROI accuracy is also checked against the sealed truth: the share of channels whose 90% interval contains the true ROAS.

## Data preparation and the recipe
id: data-prep
keywords: data quality, validators, fixes, recipe, audit, raw data, approvals, panel, lakhs, duplicates, missing weeks

Raw files are immutable. Every change is a recipe step (fix code, parameters, who applied it, approval) replayed on a working copy, so the panel can be rebuilt and audited at any time.
Validators find problems such as unit errors (lakhs vs rupees), duplicate keys, missing weeks, monthly data, pre-launch zeros and outliers. Each issue lists fix options; the Data Agent picks one. Exclusions are flags, never deletions.
The model-ready panel is built only when no blocking issue remains.

## Platform ROAS vs MMM ROAS
id: platform-roas
keywords: platform roas, google reported, meta reported, attribution, last click, why different, reconciliation

Platform-reported ROAS is usually higher than MMM ROAS because platforms count conversions that would have happened anyway, credit themselves for demand created by other media, see only their own tracked online sales, and often use gross order value. MMM measures incremental revenue across all sales channels.
The Results page compares a platform figure with the model's interval and explains the gap.

## LLM data privacy
id: privacy
keywords: privacy, data sent to llm, egress, groq, security, client data, what does the llm see, api key

Only summaries go to the LLM: issue evidence, scorecard rows and tool outputs, never data rows. Strings are capped at 160 characters and lists at 40 items. Egress is a setting (off, redacted, stats). Every call is logged in Recipe and audit with its payload. The API key lives only in backend/.env.

## How to use the workbench
id: how-to
keywords: how to use, how to operate, steps, workflow, getting started, how do i, run a fit, make active, approve

1. Runs: create a synthetic company or upload files.
2. Data Agent: start it, then review Approvals; repeat until the panel is model-ready.
3. Model: run a validation fit; make it active; start the Model Agent; approve the recommended champion; add lift studies under Calibration.
4. Results and ROI: drivers, return on media, response curves and detail tables for the active model.
5. Insights: ask questions in plain language, or use the question menu with the LLM off.
6. Scenario planner: ask the Scenario Agent or use the form; save scenarios.
7. Run a full fit overnight to certify ROI; downloads give portable JSON for other dashboards.
