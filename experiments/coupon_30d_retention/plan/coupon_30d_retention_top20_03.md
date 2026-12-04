# coupon_30d_retention_top20_03: experiment plan

> **Amendment of [`coupon_30d_retention_top20_02`](coupon_30d_retention_top20_02.md), 2026-12-03, approved by the experiment owner.** The candidate arm (Z = 1) now runs the policy that stage 7 (Budget optimize) recommends: its strategy (top-k or full budget), its model and its coverage cap, frozen before randomization. Version 02 ran the stage 4 model at a fixed 20% cap, which was not the policy stage 7 recommended. The earlier stages prepare the candidate; the online test does not propose a new one. The incumbent arm, the outcomes, the windows, the sample size and the decision rules are unchanged. Plan version v1.5-simulation.

## Background

The food delivery app has run a randomized coupon experiment to estimate how different offers affect customer ordering and retention. [`coupon_30d_retention_01`](coupon_30d_retention_01.md) From that experiment, the pipeline trained an uplift model, turned it into a targeting policy, and fitted the policy to the budget. Those steps only produce a *candidate* policy. Its expected gain is a model estimate, and model error, distribution shift, and user adaptation can all make the real gain smaller.

This online test checks the candidate in practice. It compares the uplift policy recommended by stage 7 with the existing coupon policy on a new group of customers, under the same budget per customer. Each policy keeps its own coverage cap: stage 7's cap for the candidate, 20% for the incumbent. The test checks the whole decision chain (model, policy rule, and budget optimizer), not one model.

## 1. Question

- Does the uplift policy recommended by stage 7 produce more customers who order during the campaign **and** order again within 30 days than the existing coupon policy, per assigned customer, under the same budget per customer?
- Does it do so without raising coupon cost beyond the budget, lowering net contribution, or hurting later ordering?

## 2. Treatment and control

$$
\text{treatment\_uplift} = \left\{
  \begin{aligned}
     0 &\quad \text{Incumbent coupon policy (control, } Z=0\text{)} \\
     1 &\quad \text{Uplift policy recommended by stage 7 (treatment, } Z=1\text{)} \\
    -1 &\quad \text{Long-term no-coupon holdout} \\
    -2 &\quad \text{Randomized exploration}
  \end{aligned}
\right.
$$

Here the treatment is **which policy decides**, not whether one customer gets a coupon.

- **Treatment (candidate, $\pi_1$).** The policy that stage 7 (Budget optimize) recommends, frozen before randomization in `candidate_policy.json`: its model, its strategy and its coverage cap as a share of customers (100% for the full-budget strategy). The model scores each customer for each coupon; the policy keeps actions with a positive predicted lift and positive expected net value, then the greedy budget optimizer gives coupons in order of net value per dollar, to at most the cap share of the arm's customers, within the arm's budget. Customers outside the training support get no coupon. [`coupon_30d_retention_01`](coupon_30d_retention_01.md)
- **Control (incumbent, $\pi_0$).** The existing policy: rank customers by churn risk and give the top 20% a fixed 15% coupon, within the same budget. Confirm the live policy before launch.
- **Unit.** The customer. A stable hash of the user ID with a fixed salt assigns each eligible customer to one group before either policy selects recipients. A customer stays in the same group for the whole test. Use a new cohort that did not take part in [`coupon_30d_retention_01`](coupon_30d_retention_01.md).
- **Separate resources.** Each policy arm gets its own budget ($1.00 × the customers assigned to that arm) and its own coverage cap: stage 7's cap for the candidate, 20% for the incumbent. The two policies never compete for the same money, so their results can be compared.
- **Long-term holdout (5%).** No coupon from either policy. It is the "if we did nothing" benchmark for both policies and for long-term effects. It does not decide this test.
- **Exploration (10%).** Each eligible coupon (including no coupon) is drawn at random with known probabilities, and the probability is logged. This keeps fresh randomized data for retraining, so later models do not learn only from the policy's own choices. Report this arm separately.
- **Shadow scoring.** Both policies score every customer in the two policy arms before outcomes exist. The chosen policy's action is delivered; the other policy's action is only logged. A customer is *triggered* when the two actions differ.

Within each policy group, `action` records the coupon selected (coupon codes from [`coupon_30d_retention_01`](coupon_30d_retention_01.md)), `actual_action` records the coupon delivered, and `candidate_action` and `incumbent_action` record what each policy would choose.

## 3. Index

<table>
<thead><tr><th>Category</th><th>Variable name</th><th>Definition</th></tr></thead>
<tbody>
<tr><th scope="rowgroup" rowspan="1">Primary Index</th><td><code>order_and_reorder_rate_30d</code></td><td>$$ \frac{ \substack{ \text{Number of customers who complete an order during the campaign} \\ \text{and a second order within 30 days of that first campaign order} } }{ \text{Total number of customers assigned to the arm} } \times 100\% $$</td></tr>
<tr><th scope="rowgroup" rowspan="6">Secondary Index</th><td><code>30_day_reorder_rate</code></td><td>$$ \frac{ \substack{ \text{Number of customers who complete a second order within 30 days} \\ \text{of their first completed order during the campaign} } }{ \text{Number of customers who complete at least one order during the campaign} } \times 100\% $$ Descriptive only (see the note below).</td></tr>
<tr><td><code>30_day_churn_rate</code></td><td>$$ 100\% - \texttt{30\_day\_reorder\_rate} $$ Descriptive only.</td></tr>
<tr><td><code>coupon_redemption_rate_7d</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the policy arm who use their assigned} \\ \text{coupon on a food delivery order completed during the 7-day} \\ \text{campaign} } }{ \text{Total number of customers allocated a coupon by that policy} } \times 100\% $$ Descriptive only: the two policies give coupons to different customers.</td></tr>
<tr><td><code>order_rate_24h</code></td><td>$$ \frac{ \text{Number of customers in the arm who complete an order within 24 hours of treatment start} }{ \text{Total number of customers assigned to that arm} } \times 100\% $$ Added in v1.4.</td></tr>
<tr><td><code>order_rate_7d</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the arm who complete at least one} \\ \text{qualifying food delivery order during the 7-day campaign} } }{ \text{Total number of customers assigned to that arm} } \times 100\% $$</td></tr>
<tr><td><code>cost_per_incremental_outcome</code></td><td>$$ \frac{ \Delta\,\text{coupon cost per assigned customer} }{ \Delta\,\texttt{order\_and\_reorder\_rate\_30d} } $$ Reported only when the primary lift is clearly above zero; otherwise the ratio is unstable and the two differences are shown instead.</td></tr>
<tr><th scope="rowgroup" rowspan="5">Guardrail</th><td><code>average_profit_per_user</code></td><td>$$ \frac{ \substack{ \text{Platform revenue before platform-funded discounts} \\ -\ \text{Platform-funded coupon costs} - \text{Variable order costs} } }{ \text{Total number of customers assigned to that arm} } $$ Per assigned customer in each 7-day week from treatment start to day 97.</td></tr>
<tr><td><code>post_campaign_order_rate_31_60d</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the arm who complete at least one food delivery order} \\ \text{on days 31–60 after the campaign ends} } }{ \text{Total number of customers originally assigned to the arm} } \times 100\% $$</td></tr>
<tr><td><code>cancellation_rate_7d</code></td><td>$$ \frac{ \substack{ \text{Number of food delivery orders placed by customers in the arm} \\ \text{during the 7-day week that are canceled} } }{ \substack{ \text{Total number of food delivery orders placed by customers in the} \\ \text{arm during the 7-day week} } } \times 100\% $$ Read in every 7-day week from treatment start to day 97.</td></tr>
<tr><td><code>refund_rate_7d</code></td><td>$$ \frac{ \substack{ \text{Number of food delivery orders completed by customers in the arm} \\ \text{during the 7-day week that receive a partial or full refund} } }{ \substack{ \text{Total number of food delivery orders completed by customers in the} \\ \text{arm during the 7-day week} } } \times 100\% $$ Read in every 7-day week from treatment start to day 97.</td></tr>
<tr><td><code>manual_support_ticket_volume</code></td><td>$$ \text{Number of distinct support tickets handled by a human agent} $$<br>Count tickets opened in each 7-day week from treatment start to day 97, per 1,000 customers assigned to the arm.</td></tr>
<tr><th scope="rowgroup" rowspan="1">Long-Term Index</th><td><code>post_campaign_order_rate_31_90d</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the arm who complete at least one food delivery order} \\ \text{on days 31–90 after the campaign ends} } }{ \text{Total number of customers originally assigned to the arm} } \times 100\% $$</td></tr>
</tbody>
</table>

**Why the primary index is per assigned customer.** The 30-day reorder rate divides by the customers who ordered during the campaign. The coupons change who orders, so the two arms' ordering groups are different people, and comparing their reorder rates mixes the policy effect with that difference. The primary index uses every assigned customer as the denominator, so the comparison stays randomized (intention to treat). The reorder rate among campaign orderers is still reported, as a description.

**Reporting lag:** Allow 24 hours after each outcome window closes for order records to arrive.

## 4. User Feature

| Metric input | Required fields |
|---|---|
| Timing | `snapshot_time`, `feature_time`, `available_time`, `assigned_time`, `delivered_time`, `outcome_window_end_time`, `primary_available_time`, `long_available_time` (UTC; in this order: feature_time ≤ available_time ≤ snapshot_time ≤ assigned_time ≤ delivered_time; outcome_window_end_time = assigned_time + primary_hours; primary_available_time = outcome_window_end_time + label_lag_hours) |
| Customer | `user_id`, `account_days`, `member`, `signup_channel`, `delivery_zone` |
| Policy assignment and action | `treatment_uplift`, `policy_version`, `action`, `actual_action`, `candidate_action`, `incumbent_action`, `exploration_action_probability` |
| Campaign window | `campaign_window`, `campaign_start_time`, `campaign_end_time`, `city_time_zone` |
| Historical order activity | `lifetime_orders`, `order_recency_days`, `orders_7d`, `orders_28d`, `orders_90d`, `usual_order_day_of_week`, `usual_order_time` |
| Historical spend and engagement | `subtotal_mean_90d`, `subtotal_median_90d`, `threshold_usd`, `threshold_hit_share`, `active_days_7d`, `coupon_order_share_28d` |
| Customer segments | `prior_order_count_90d`, `threshold_band`, `lifecycle`, `member` |
| Orders and retention | `order_id`, `user_id`, `order_date`, `order_placed_time`, `order_completed_time`, `order_status`, `is_qualifying_order` |
| Coupon eligibility and redemption | `user_id`, `orders_90d`, `subtotal_mean_90d`, `coupon_id`, `coupon_amount_usd`, `coupon_redeemed_time`, `order_id` |
| Cancellations and refunds | `order_id`, `is_canceled`, `canceled_time`, `refund_status`, `refunded_time`, `prior_cancellation_count`, `prior_refund_count` |
| Manual support | `ticket_id`, `user_id`, `ticket_opened_time`, `handled_by_human`, `prior_support_ticket_count` |
| Profit | `order_id`, `platform_revenue_before_discounts`, `platform_funded_coupon_cost`, `variable_order_cost` |
| Market and calendar context | `delivery_zone`, `local_date`, `local_time`, `is_holiday`, `major_local_event`, `severe_weather`, `concurrent_promotion`, `restaurant_availability`, `delivery_capacity` |
| Uplift scoring and ranking | `model_version`, `uplift_score_by_coupon`, `uplift_rank`, `policy_eligible` |
| Allocation and cost | `policy_budget_usd`, `coverage_cap`, `expected_coupon_cost_usd`, `actual_coupon_cost_usd`, `allocation_reason` |

Use `snapshot_time` for the decision-time snapshot. The pipeline records `feature_time` for the feature timestamp and `available_time` for when it became available. Build scores only from information available by the decision time. Log `candidate_action`, `incumbent_action`, and the exploration probability at the moment of the decision; values filled in later cannot be trusted. `model_version`, `uplift_score_by_coupon`, `uplift_rank` and `allocation_reason` are saved in `online_assignments` at decision time (since v1.4); the other uplift scoring and allocation fields are still planned.

## 5. Estimand, estimator and decision

### 5.1 Estimand

The effect of running the candidate policy instead of the incumbent, averaged over all assigned customers. $Y$ is `order_and_reorder_rate_30d` at the customer level (1 or 0).

$$
\Delta_{\mathrm{policy}} = \mathbb{E}\left[Y^{\pi_1} - Y^{\pi_0}\right], \qquad \widehat\Delta_{\mathrm{ITT}} = \bar Y_{Z=1} - \bar Y_{Z=0}
$$

### 5.2 Primary estimator: triggered customers with CUPED

Each policy treats at most its coverage cap of its arm, and the two policies often make the same choice (for example, no coupon for most customers). A customer who gets the same action under both policies has the same expected outcome in both arms. That customer adds noise but no difference. So the estimate uses the triggered customers, where the two actions differ, and scales the result back to all assigned customers:

$$
D_i = \mathbb{1}\left[\pi_1(X_i) \neq \pi_0(X_i)\right], \qquad p = \Pr(D=1), \qquad \Delta_{\mathrm{policy}} = p \cdot \Delta_{D=1}
$$

CUPED (Controlled-experiment Using Pre-Experiment Data) removes the part of $Y$ that the pre-period order count `orders_28d` already predicts. It does not change the expected difference and it narrows the interval:

$$
Y_i^{\mathrm{adj}} = Y_i - \theta\,(X_i - \bar X), \qquad \theta = \frac{\operatorname{Cov}(Y, X)}{\operatorname{Var}(X)} \ \text{(pooled within arm)}
$$

$$
\widehat\Delta = p\left(\bar Y^{\mathrm{adj}}_{Z=1,\,D=1} - \bar Y^{\mathrm{adj}}_{Z=0,\,D=1}\right), \qquad \mathrm{SE} = p\sqrt{\frac{s_1^2}{n_1} + \frac{s_0^2}{n_0}}, \qquad 95\%\ \mathrm{CI} = \widehat\Delta \pm 1.96\,\mathrm{SE}
$$

Coupon cost, net contribution, and the post-campaign order rate use the same estimator. The plain stratified difference in means over all assigned customers is reported next to it as a check. Cost per extra primary outcome uses the same CUPED-adjusted triggered customers. Its standard error uses the delta method, and its interval uses Fieller's method, which stays valid when the outcome difference is noisy:

$$
R = \frac{\Delta C}{\Delta Y}, \qquad \operatorname{Var}(\hat R) \approx \frac{\operatorname{Var}(\Delta C) - 2R\,\operatorname{Cov}(\Delta C, \Delta Y) + R^2 \operatorname{Var}(\Delta Y)}{(\Delta Y)^2}
$$

### 5.3 Decision rules

| Decision | Rule |
|---|---|
| Investigate | A data or execution check fails: sample ratio mismatch, balance, delivery failure above 5%, checkout error above 2%, cancel or refund above 3%, logged cost above an arm's reserved budget, more than 5% of customers outside training support, or feature PSI above 0.20 |
| Revert | Primary upper bound < −0.5 pp, or post-campaign order rate upper bound < −3 pp, or net contribution upper bound < −$0.04 per customer |
| Wait | An outcome window is still open |
| Advance | Primary lower bound > 0, post-campaign order rate lower bound ≥ −3 pp, and net contribution lower bound ≥ −$0.04 per customer |
| Hold | None of the above: no harm, but no proven gain. Keep the incumbent |

There are two reads. The **early read** comes when the primary outcome matures; it can only stop the test for harm (revert or investigate). The **final read** comes when the post-campaign guardrail matures, and only the final read can advance. Because the early read cannot advance, looking twice does not raise the chance of a false "advance". Harm is checked at both reads, which raises the chance of a false "revert" from about 2.5% to about 4%; this is accepted for a safety stop.

Shadow scoring must trigger the same share of customers in both policy arms. A chi-square test of the triggered counts against the arm sizes (p below 0.001) sends the test to **investigate**, because a mismatch means broken scoring or logging.

**Note on the guardrail margins.** The post-campaign margin (3 pp) and the harm margin (0.5 pp) are wide next to the 0.3 pp MDE. A guardrail can then be clearly negative and still pass. The readout flags any guardrail whose whole interval is below zero. Set these margins from business value before the next test, not after seeing a result.

**Flags for review (added in v1.4, 2026-12-02, after the run006 result was seen).** The readout flags an outcome whose whole 95% interval lies on its harmful side (below zero; above zero for cancellations, refunds, churn and support tickets): each non-descriptive outcome at maturity, and each weekly guardrail over days 0–97. A single week is flagged only when its Bonferroni-adjusted interval across the weeks lies on the harmful side, because 3 guardrails × 14 weeks at plain 95% would flag something by chance. A flag asks a reviewer to look before any ramp; it does not change the decision above. Outcomes that mature after the final read can be flagged, and are labeled as such.

An advance moves the candidate up one rollout stage. It does not mean full launch.

## 6. Parameters

### 6.1 Policy and budget

| Setting | Value |
|---|---|
| Coverage cap per policy arm | Candidate: stage 7's cap for its recommended strategy, as a share of the customers assigned to that arm (100% for the full-budget strategy). Incumbent: 20% |
| Budget per policy arm | $1.00 × the customers assigned to that arm |
| Incumbent coupon | 15% coupon, top 20% by churn risk |
| Coupon validity after issuance | 7 days |

Freeze the model and the candidate policy (`candidate_policy.json`) before randomization; log the version ID `<release>/<model>@<model hash>+<policy hash>` for every policy-arm customer. Record the [`coupon_30d_retention_01`](coupon_30d_retention_01.md) run that produced the model. Before randomization, reload the frozen model and policy file and check that they choose exactly the same action for every customer (shadow scoring parity).

### 6.2 Sample size and power

The first version of this plan used 50,000 customers (21,250 per policy arm). With a plain comparison, that gives about 8% power to detect a 0.2 pp lift; a test with that power cannot answer the question. The sample size below comes from a power calculation instead.

| Input | Value | Source (all known before the test) |
|---|---|---|
| Smallest lift worth detecting (MDE) | +0.3 pp per assigned customer | About half of the optimizer's predicted lift (+0.67 pp), because offline estimates tend to overstate the online gain |
| Baseline rate $p_0$ | about 24% | First experiment, training data |
| Triggered share $p$ | about 36% | Shadow scoring of the test cohort |
| Outcome variance $\sigma^2$ and CUPED $R^2$ with `orders_28d` | computed on first-experiment customers who would be triggered | First experiment, training data, scored by both policies |
| Two-sided α / power | 5% / 80% | |

$$
n_{\mathrm{arm}} = \frac{2\,p\,(1-R^2)\,\sigma^2\,(z_{1-\alpha/2} + z_{1-\beta})^2}{\mathrm{MDE}^2}, \qquad \sigma^2 = \operatorname{Var}(Y \mid D = 1)
$$

With all-customer inputs ($\sigma^2 = p_0(1-p_0)$, $R^2 \approx 0.16$) this gives about 96,000 customers per policy arm, or about 225,000 in the whole test with 42.5% per policy arm. The pipeline repeats the calculation at assignment time with the triggered-customer inputs ($\sigma^2 \approx 0.189$, $R^2 \approx 0.14$ in the simulation) and reports it on the Online Test page: about 100,000 per arm, or about 236,000 in the whole test. The plan uses **240,000**, which leaves a margin. Without triggering and CUPED, the same MDE would need about 323,000 customers per arm.

| Setting | Value |
|---|---|
| Planned online sample | 240,000 |
| Candidate / incumbent / no-coupon holdout / exploration | 42.5% / 42.5% / 5% / 10% (102,000 / 102,000 / 12,000 / 24,000) |

The power covers the primary metric only; the guardrails must also pass, so the chance to advance is somewhat lower. The test is sized for +0.3 pp. A true gain smaller than that has a lower chance of showing a lower bound above zero, and the right result is then **hold**. Use the simulator levels to test the pipeline, not to plan the live sample: recompute $p_0$, $p$ and $R^2$ from live data before launch.

### 6.3 Dates

| Event | Time (simulation) |
|---|---|
| Assignment and snapshot cutoff | 2026-05-09 00:00 America/New_York (04:00 UTC); campaign 2026-05-09 to 2026-05-15 |
| Early read: primary outcome mature (37 days + 24 h lag) | 2026-06-16 |
| Final read: post-campaign guardrail mature (67 days + 24 h lag) | 2026-07-16 |

[`coupon_30d_retention_01`](coupon_30d_retention_01.md) section 5.3 derives these dates from its `campaign_start_date`.

### 6.4 Data checks

| Setting | Value |
|---|---|
| Sample ratio mismatch p-value cutoff | 0.001 |
| Largest standardized mean difference | 0.10 |
| Maximum share outside training support | 5% |
| Maximum feature PSI | 0.20 |
| Minimum users per arm and cell | 100 (also the minimum triggered customers per policy arm) |

Verify eligibility, coverage, budget, feature timing, and assignment-to-delivery logs. Apply the same outcome and reporting windows to both policy arms. Never count an outcome that has not matured as zero. The simulator saves order-level timestamps and 30-day labels and plants a coupon effect on later orders ([`coupon_30d_retention_01`](coupon_30d_retention_01.md) section 5.2).

## 7. Design considerations

| Issue | What this test does |
|---|---|
| Interference | Coupons are personal and each arm has its own budget, so one arm's coupons do not use up the other arm's resources. If delivery capacity or restaurant supply becomes tight, switch to randomization by delivery zone and time block. |
| Repeated treatment | One campaign per customer in this test. Record each customer's coupon history in the refreshed snapshot for the next round. |
| Delayed feedback | Read each outcome only after its window closes plus the 24-hour lag, with the same rule in both arms. |
| Long-term effect | The post-campaign order rate is a guardrail. A coupon can pull orders forward, so a gain during the campaign can come with fewer orders later. The long-term holdout tracks this over time. |
| Context | The campaign runs in one week. A different season or a large promotion can change the effect; report the campaign week with the result. |

## 8. Rollout and rollback

| Stage | Traffic | Passes when |
|---|---|---|
| Shadow | 0% (scores only) | Frozen model reproduces scores; both policies stay within budget and cap; share outside training support ≤ 5% |
| Canary | about 1% | Delivery, logging and cost checks pass; no sample ratio mismatch |
| Policy test (this plan) | 85% of eligible customers split 50 / 50 | Decision rules in section 5.3 |
| Ramp | 20% → 50% → 100% minus holdout and exploration | Each step repeats the guardrail checks, with reviewer approval |

**Rollback.** The policy is a versioned configuration, so a rollback switches back to the incumbent policy without a code release. Any revert decision, or a breached execution limit, triggers it. Coupons already sent cannot be recalled; a rollback only stops new ones. Record the version, stage and metric that triggered the rollback.
