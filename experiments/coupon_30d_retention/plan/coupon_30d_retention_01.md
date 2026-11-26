# coupon_30d_retention: experiment plan

> Generated from `plan.yaml` by `python -m pipelines.run_pipeline render-plan coupon_30d_retention`. Edit `plan.yaml`, not this file.

Experiment `coupon_30d_retention` · plan version `v1.3-simulation` · simulated data (`experiments.coupon_30d_retention.data.simulator:CouponSimulator`, seed 20261124)

## Background

A food delivery app plans to test a coupon campaign with 50,000 eligible customers in a large city. The campaign will run for seven days and offer coupons to customers in the treatment groups. The experiment will test whether the coupon campaign improves customer retention.

## 1. Question

- **Question:** Does the coupon campaign increase the 30-day reorder rate?

**Coupon**

- The coupon campaign runs for seven days, from 2026-2-1 to 2026-2-7.
- Single-use discount = 5%, 15%, or 25% of the customer's average historical spend per order.
- If the customer has no order history, use $25 as their average spend per order.

**30-day reorder rate:**

$$
\frac{
  \substack{
  \text{Number of customers who complete a second order within 30 days} \\
  \text{of their first completed order during the campaign}
  }
}{
  \text{Number of customers who complete at least one order during the campaign}
} \times 100\%
$$

Calculate the rate separately for each group over the same seven-day campaign window. Count orders regardless of coupon use.


## 2. Treatment and control

$$
\text{treatment\_coupon} = \left\{
  \begin{aligned}
    0 &\quad \text{No coupon} \\
    1 &\quad \text{Receive a 5\% coupon} \\
    2 &\quad \text{Receive a 15\% coupon} \\
    3 &\quad \text{Receive a 25\% coupon} \\
   -1 &\quad \text{Long-term no-coupon holdout}
  \end{aligned}
\right.
$$

- **Coupon**
  - Each coupon provides a single-use discount in US dollars, calculated as the assigned percentage of the customer's average historical spend per order.
  - If the customer has no order history, use $25 as their average spend per order.
  - The coupon is valid for 7 days.

- **Unit:** user
- **Control:** Customers in the no-coupon arm.
- **Held out:** 5% of users set aside before assignment and reported separately.

| Arm | Share of the main experiment | Share of eligible users |
|---|---|---|
| No coupon | 25% | 23.75% |
| 5% coupon | 25% | 23.75% |
| 15% coupon | 25% | 23.75% |
| 25% coupon | 25% | 23.75% |

## 3. Index

<table>
<thead><tr><th>Category</th><th>Variable name</th><th>Definition</th></tr></thead>
<tbody>
<tr><th scope="rowgroup" rowspan="2">Primary Index</th><td><code>30_day_reorder_rate</code></td><td>$$ \frac{ \substack{ \text{Number of customers who complete a second order within 30 days} \\ \text{of their first completed order during the campaign} } }{ \text{Number of customers who complete at least one order during the campaign} } \times 100\% $$</td></tr>
<tr><td><code>30_day_churn_rate</code></td><td>$$ \frac{ \substack{ \text{Number of customers who complete an order during the campaign} \\ \text{and place no further completed order within 30 days of their first campaign order} } }{ \text{Number of customers who complete at least one order during the campaign} } \times 100\% $$</td></tr>
<tr><th scope="rowgroup" rowspan="3">Secondary Index</th><td><code>coupon_redemption_rate</code></td><td>$$ \frac{ \substack{ \text{Number of customers in the coupon arm who use their assigned} \\ \text{coupon on a food delivery order completed during the 7-day} \\ \text{campaign} } }{ \text{Total number of customers assigned to that coupon arm} } \times 100\% $$</td></tr>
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

Report each applicable metric separately for each experiment arm.

**Reporting lag:** Allow 24 hours after each outcome window closes for order records to arrive.

## 4. User Feature

| Metric input | Required fields |
|---|---|
| Feature snapshot | `snapshot_time`, `feature_at`, `available_at` |
| Customer | `user_id`, `account_days`, `member`, `signup_channel`, `delivery_zone` |
| Treatment assignment | `treatment_coupon`, `action`, `actual_action` |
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

## 5. Parameters

### 5.1 Simulated True Effect

| Coupon arm | Value before clipping and delivery failure |
|---|---|
| No coupon | 0 |
| 5% coupon | 0.46 × response |
| 15% coupon | response |
| 25% coupon | 1.22 × response − 0.009 × high-threshold indicator |

| Quantity | Value |
|---|---|
| Simulated outcome | 7-day completed-order probability |
| Response | Base lift plus responsive lift, minus the applicable engagement and threshold penalties |
| True treatment effect | Delivery probability × (clipped arm probability − clipped control probability) |
| True average treatment effect | Mean of the customer-level true effects in the analysis cohort |

| YAML parameter | Value | Applies when |
|---|---|---|
| `base_lift` | 0.015 | Every customer |
| `responsive_lift` | 0.08 | 2–4 active days and prior coupon order share above 20% |
| `low_engagement_penalty` | 0.028 | At most one active day |
| `high_threshold_penalty` | 0.014 | Minimum order subtotal of at least $35 |
| `delivery_probability` | 98.5% | An assigned coupon is delivered |

### 5.2 Sizes and design

| Setting | Value |
|---|---|
| Users in the first experiment | 50,000 |
| Initial experiment holdout share | 5% |
| Planning base rate | 25% |
| Planning lift (for power) | 2 pp |
| Bootstrap replicates | 500 |

### 5.3 Policy and budget

| Setting | Value |
|---|---|
| Coverage cap | 20% |
| Budget per user | $1.00 |
| Effect threshold for the threshold policy | 3 pp |
| Incumbent policy action | 15% coupon |

### 5.4 Data checks

| Check | Limit |
|---|---|
| Sample ratio mismatch: stop if p is below | 0.001 |
| Largest standardized mean difference | 0.1 |
| Share of users outside training support | 5% |
| Feature drift (PSI) per feature | 0.2 |
| Minimum users per arm and cell | 100 |

### 5.5 Online policy test

| Setting | Value |
|---|---|
| Users in the online policy test | 50,000 |
| Candidate / incumbent / holdout / exploration | 42.5% / 42.5% / 5% / 10% |
| Minimum primary-outcome lift to advance | 0.2 pp |
| Primary-outcome harm margin | 0.5 pp |
| Long-window outcome margin | 0.03 per user |
| Net contribution margin | $0.04 per user |
| Maximum delivery failure | 5% |
| Maximum checkout error | 2% |
| Maximum cancel or refund | 3% |

### 5.6 Monitoring

6 production weeks of 20,000 new users each after the online test.

## 6. Follow-up experiment

The second-round experiment tests whether the top-20% uplift policy improves 30-day retention under the same coupon budget and coverage cap as the existing policy.

[`coupon_30d_retention_top20_02`](coupon_30d_retention_top20_02.md)
