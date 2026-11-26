# coupon_30d_retention_top20_02: experiment plan

## Background

The food delivery app has run a randomized coupon experiment to estimate how different offers affect customer ordering and retention. The next experiment tests whether an uplift policy can improve 30-day retention by targeting up to 20% of eligible customers within the same promotional budget as the existing policy. [`coupon_30d_retention_01`](coupon_30d_retention_01.md)

## 1. Question

- Does the top-20% uplift policy improve the 30-day reorder rate compared with the existing coupon policy under the same budget and coverage cap?

## 2. Treatment and control

$$
\text{treatment\_uplift} = \left\{
  \begin{aligned}
     0 &\quad \text{Incumbent coupon policy (control)} \\
     1 &\quad \text{Top-20\% uplift policy (treatment)} \\
    -1 &\quad \text{Long-term no-coupon holdout} \\
    -2 &\quad \text{Randomized exploration}
  \end{aligned}
\right.
$$

- **Treatment (candidate).** Use the frozen uplift model to select coupons for up to 20% of assigned customers within budget. [`coupon_30d_retention_01`](coupon_30d_retention_01.md)
- **Control (incumbent).** Use the existing policy with the same budget and 20% cap. The simulator uses risk-based targeting with a fixed 15% coupon. Confirm the live policy before launch.
- **Unit.** Randomize eligible customers into policy arms before either policy selects recipients. Use a fresh cohort that did not participate in `coupon_30d_retention_01`. [`coupon_30d_retention_01`](coupon_30d_retention_01.md)
- **Held out.** The configured 5% no-coupon holdout is a separate benchmark.
- **Exploration.** Randomly assign eligible actions within the 10% exploration arm. Report this arm separately.

Compare outcomes by `treatment_uplift`. Within each policy group, `action` records the coupon selected using `coupon_30d_retention_01`’s coupon codes, and `actual_action` records the coupon delivered. [`coupon_30d_retention_01`](coupon_30d_retention_01.md)

## 3. Index

<table>
<thead><tr><th>Category</th><th>Variable name</th><th>Definition</th></tr></thead>
<tbody>
<tr><th scope="rowgroup" rowspan="2">Primary Index</th><td><code>30_day_reorder_rate</code></td><td>$$ \frac{ \substack{ \text{Number of customers who complete a second order within 30 days} \\ \text{of their first completed order during the campaign} } }{ \text{Number of customers who complete at least one order during the campaign} } \times 100\% $$</td></tr>
<tr><td><code>30_day_churn_rate</code></td><td>$$ \frac{ \substack{ \text{Number of customers who complete an order during the campaign} \\ \text{and place no further completed order within 30 days of their first campaign order} } }{ \text{Number of customers who complete at least one order during the campaign} } \times 100\% $$</td></tr>
<tr><th scope="rowgroup" rowspan="3">Secondary Index</th><td><code>coupon_redemption_rate</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the policy arm who use their assigned} \\ \text{coupon on a food delivery order completed during the 7-day} \\ \text{campaign} } }{ \text{Total number of customers allocated a coupon by that policy} } \times 100\% $$</td></tr>
<tr><td><code>order_rate</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the arm who complete at least one} \\ \text{qualifying food delivery order during the 7-day campaign} } }{ \text{Total number of customers assigned to that arm} } \times 100\% $$</td></tr>
<tr><td><code>retention_rate_7d</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the arm who complete a first food delivery} \\ \text{order during the 7-day campaign and complete a second order within} \\ \text{seven days of that first order} } }{ \substack{ \text{Number of customers in the arm who complete at least one food} \\ \text{delivery order during the 7-day campaign} } } \times 100\% $$</td></tr>
<tr><th scope="rowgroup" rowspan="4">Guardrail</th><td><code>cancellation_rate</code></td><td>$$ \frac{ \substack{ \text{Number of food delivery orders placed by customers in the arm} \\ \text{during the 7-day campaign that are canceled} } }{ \substack{ \text{Total number of food delivery orders placed by customers in the} \\ \text{arm during the 7-day campaign} } } \times 100\% $$</td></tr>
<tr><td><code>refund_rate</code></td><td>$$ \frac{ \substack{ \text{Number of food delivery orders completed by customers in the arm} \\ \text{during the 7-day campaign that receive a partial or full refund} } }{ \substack{ \text{Total number of food delivery orders completed by customers in the} \\ \text{arm during the 7-day campaign} } } \times 100\% $$</td></tr>
<tr><td><code>manual_support_ticket_volume</code></td><td>$$ \text{Number of distinct support tickets handled by a human agent} $$<br>Count tickets opened during the 7-day campaign by customers assigned to the arm.</td></tr>
<tr><td><code>average_profit_per_user</code></td><td>$$ \frac{ \substack{ \text{Platform revenue before platform-funded discounts} \\ -\ \text{Platform-funded coupon costs} - \text{Variable order costs} } }{ \text{Total number of customers assigned to that arm} } $$</td></tr>
<tr><th scope="rowgroup" rowspan="2">Long-Term Index</th><td><code>post_campaign_order_rate_31_60d</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the arm who complete at least one food delivery order} \\ \text{on days 31–60 after the campaign ends} } }{ \text{Total number of customers originally assigned to the arm} } \times 100\% $$</td></tr>
<tr><td><code>post_campaign_order_rate_31_90d</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the arm who complete at least one food delivery order} \\ \text{on days 31–90 after the campaign ends} } }{ \text{Total number of customers originally assigned to the arm} } \times 100\% $$</td></tr>
</tbody>
</table>

Report each applicable metric by assigned policy. Compare the candidate with the incumbent. The ordering cohorts in the two policies can differ, so the primary cohort reorder rate describes the customers who ordered. Also report the share of all users assigned to each policy who complete a campaign order and a second order within 30 days of it to estimate the effect of policy assignment on that joint outcome.

**Reporting lag:** Allow 24 hours after each outcome window closes for order records to arrive.

## 4. User Feature

| Metric input | Required fields |
|---|---|
| Feature snapshot | `snapshot_time`, `feature_at`, `available_at` |
| Customer | `user_id`, `account_days`, `member`, `signup_channel`, `delivery_zone` |
| Policy assignment and action | `treatment_uplift`, `policy_version`, `action`, `actual_action` |
| Campaign window | `campaign_window`, `campaign_start_at`, `campaign_end_at`, `city_time_zone` |
| Historical order activity | `lifetime_orders`, `order_recency_days`, `orders_7d`, `orders_28d`, `orders_90d`, `usual_order_day_of_week`, `usual_order_time` |
| Historical spend and engagement | `subtotal_mean_90d`, `subtotal_median_90d`, `threshold_usd`, `threshold_hit_share`, `active_days_7d`, `coupon_order_share_28d` |
| Customer segments | `history_group`, `threshold_band`, `lifecycle`, `member` |
| Orders and retention | `order_id`, `user_id`, `order_date`, `order_placed_at`, `order_completed_at`, `order_status`, `is_qualifying_order` |
| Coupon eligibility and redemption | `user_id`, `orders_90d`, `subtotal_mean_90d`, `coupon_id`, `coupon_amount_usd`, `coupon_redeemed_at`, `order_id` |
| Cancellations and refunds | `order_id`, `is_canceled`, `canceled_at`, `refund_status`, `refunded_at`, `prior_cancellation_count`, `prior_refund_count` |
| Manual support | `ticket_id`, `user_id`, `ticket_opened_at`, `handled_by_human`, `prior_support_ticket_count` |
| Profit | `order_id`, `platform_revenue_before_discounts`, `platform_funded_coupon_cost`, `variable_order_cost` |
| Market and calendar context | `delivery_zone`, `local_date`, `local_time`, `is_holiday`, `major_local_event`, `severe_weather`, `concurrent_promotion`, `restaurant_availability`, `delivery_capacity` |
| Uplift scoring and ranking | `model_version`, `uplift_score_by_coupon`, `uplift_rank`, `policy_eligible` |
| Allocation and cost | `policy_budget_usd`, `coverage_cap`, `expected_coupon_cost_usd`, `actual_coupon_cost_usd`, `allocation_reason` |
| Audit timing | `snapshot_time`, `feature_at`, `available_at`, `treatment_time`, `outcome_window_end`, `label_mature_time` |

Use `snapshot_time` for the decision-time snapshot. The pipeline records `feature_at` for the feature timestamp and `available_at` for when it became available. Build scores from information available by the decision time. The additional policy variables describe planned logging fields.

## 5. Parameters

### 5.1 Policy and budget

| Setting | Value |
|---|---|
| Coverage cap per policy arm | 20% |
| Simulation budget per assigned customer | $1.00 |
| Coupon validity after issuance | 7 days |

Freeze the model and policy versions before randomization. Record the `coupon_30d_retention_01` run that produced the model. [`coupon_30d_retention_01`](coupon_30d_retention_01.md)

### 5.2 Sizes and design

| Setting | Value |
|---|---|
| Planned online sample | 50,000 |
| Candidate / incumbent / no-coupon holdout / exploration | 42.5% / 42.5% / 5% / 10% |
| Campaign dates | Pending |

Recalculate power using the incumbent’s expected 30-day reorder rate and the expected number of customers who order during the campaign.

### 5.3 Data checks and analysis

| Setting | Value |
|---|---|
| Sample ratio mismatch p-value cutoff | 0.001 |
| Largest standardized mean difference | 0.10 |
| Maximum share outside training support | 5% |
| Maximum feature PSI | 0.20 |
| Minimum users per arm and cell | 100 |

Verify eligibility, coverage, budget, feature timing, and assignment-to-delivery logs. Apply the same outcome and reporting windows to both policy arms. The simulator evaluates 7-day ordering. The live 30-day read requires order-level timestamps and 30-day outcome labels.
