# coupon_30d_retention: experiment plan

> Generated from `plan.yaml` by `python -m pipelines.run_pipeline render-plan coupon_30d_retention`. Edit `plan.yaml`, not this file.

Experiment `coupon_30d_retention` · plan version `v1.5-simulation` · simulated data (`experiments.coupon_30d_retention.data.simulator:CouponSimulator`, seed 20261124)

## Background

A food delivery app plans to test a coupon campaign with 50,000 eligible customers in a large city. The campaign will run for seven days and offer coupons to customers in the treatment groups. The experiment will test whether the coupon campaign improves customer retention.

## 1. Question

- **Question:** Does the coupon campaign increase the 30-day reorder rate?

**Coupon**

- The coupon campaign runs for seven days, from 2026-03-01 to 2026-03-07
  (city time, from midnight at the start of the first day to midnight at the end of the last).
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
| Timing | `snapshot_time`, `feature_time`, `available_time`, `assigned_time`, `delivered_time`, `outcome_window_end_time`, `primary_available_time`, `long_available_time` (UTC; in this order: feature_time ≤ available_time ≤ snapshot_time ≤ assigned_time ≤ delivered_time; outcome_window_end_time = assigned_time + primary_hours; primary_available_time = outcome_window_end_time + label_lag_hours) |
| Customer | `user_id`, `account_days`, `member`, `signup_channel`, `delivery_zone` |
| Treatment assignment | `treatment_coupon`, `action`, `actual_action` |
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
| Order details | `order_id`, `restaurant_id`, `courier_id`, `fulfillment_type`, `item_count`, `restaurant_accepted_time`, `prep_started_time`, `food_ready_time`, `courier_pickup_time`, `payment_method`, `device_category`, `delivery_fee_usd`, `tip_usd`, and one row per item in `order_items`: `order_id`, `line_number`, `item_id`, `item_category`, `item_price_usd` |

## 5. Parameters

### 5.1 Simulated True Effect

| Coupon arm | Value before clipping and delivery failure |
|---|---|
| No coupon | 0 |
| 5% coupon | 0.46 × response |
| 15% coupon | response |
| 25% coupon | 1.22 × response − 0.009 × high-spend-level indicator |

| Quantity | Value |
|---|---|
| Simulated outcome | 7-day completed-order probability |
| Response | Base lift plus responsive lift, minus the applicable engagement and spend-level penalties |
| True treatment effect | Delivery probability × (clipped arm probability − clipped control probability) |
| True average treatment effect | Mean of the customer-level true effects in the analysis cohort |

| YAML parameter | Value | Applies when |
|---|---|---|
| `base_lift` | 0.015 | Every customer |
| `responsive_lift` | 0.08 | 2–4 active days and prior coupon order share above 20% |
| `low_engagement_penalty` | 0.028 | At most one active day |
| `high_threshold_penalty` | 0.014 | Spend level (`threshold_usd`, average spend per order rounded up to $5) of at least $35 |
| `delivery_probability` | 98.5% | An assigned coupon is delivered |

### 5.2 Simulated Retention Effect

| Quantity | Value |
|---|---|
| Simulated outcome | Completed orders after the campaign; the 30-day reorder rate and post-campaign order rates are read from them |
| Post-campaign order rate without a coupon | exp(−1.85 + 0.8 × log(1 + `orders_90d`) + 0.7 × log(1 + `orders_28d`) + 0.2 × `member`) × Z orders in the 30 days after the campaign |
| Customer heterogeneity Z | Gamma with mean 1 and shape 2 |
| Days 31–90 after the campaign | 0.7 × the 30-day rate, keeping 50% of the coupon's change |
| Retention effect | The rate times the arm's factor below, for customers whose coupon was delivered (redeemed or not) |
| True retention effect | Delivery probability × (factor − 1) × the no-coupon rate |

| Coupon arm | New or dormant customer | Active customer |
|---|---|---|
| No coupon | 1 | 1 |
| 5% coupon | 1.06 = 1 + 0.4 × (0.06 + 0.1) | 0.992 = 1 + 0.4 × (0.06 − 0.08) |
| 15% coupon | 1.16 = 1 + 0.06 + 0.1 | 0.98 = 1 + 0.06 − 0.08 |
| 25% coupon | 1.24 = 1 + 1.5 × (0.06 + 0.1) | 0.97 = 1 + 1.5 × (0.06 − 0.08) |

| YAML parameter | Value | Meaning |
|---|---|---|
| `carryover_lift` | 0.06 | Reminder effect of a delivered coupon after it expires |
| `new_customer_habit_lift` | 0.1 | Extra lift for new and dormant customers, who form a habit from a discounted order |
| `established_pull_forward` | 0.08 | Loss for active customers, who move orders into the campaign and wait for the next deal |
| `persistence` | 50% | Share of the change that remains on days 31–90 |

| Customer lifecycle | Planned no-coupon 30-day reorder rate |
|---|---|
| new | 25% |
| dormant | 35% |
| active | 70% |

**Basis for the levels**

- Order frequency: Grubhub customers place about 9–10 orders per active diner per year (248 million orders from 24.6 million diners in 2023, [Grubhub statistics](https://expandedramblings.com/index.php/grubhub-facts-statistics); 262 million orders from 31 million diners, [FTC complaint, 2024](https://www.ftc.gov/system/files/ftc_gov/pdf/2024-12-17-GrubhubComplaint.pdf)). DoorDash had over 42 million monthly active users in December 2024 ([Q4 2024 results](https://www.businesswire.com/news/home/20250211272599/en)) and about 2.6 billion orders that year, roughly 5 orders per monthly active user per month (our calculation).
- First orders: about 70% of first-time food-app customers never place a second order (industry estimate, [Deonde](https://deonde.co/blog/?p=10688)), so new customers have the lowest reorder rate.
- Carryover: in 70 randomized experiments, discount offers raised spending in the week after they expired, and 90% of the gain did not come through redemption ([Sahni, Zou and Chintagunta 2017](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.2016.2450)). The simulator applies the effect to every delivered coupon, redeemed or not.
- New versus established customers: deeper discounts raised later purchases by first-time customers and lowered them for established customers ([Anderson and Simester 2004](https://ideas.repec.org/a/inm/ormksc/v23y2004i1p4-20.html)).
- After the promotion: a field experiment with more than 100 million Alibaba customers found higher purchase incidence in the month after a discount program ([Zhang et al. 2020](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.2019.3316)).

### 5.3 Campaign calendar

| Setting | Value |
|---|---|
| Campaign dates (`campaign_start_date`) | 2026-03-01 to 2026-03-07 (7 days) |
| City time zone (`city_time_zone`) | America/New_York |
| First assignment and feature snapshot cutoff | 2026-03-01 00:00 city time (2026-03-01 05:00 UTC). Features use only data from before 2026-03-01. |
| First read (primary and long-window labels mature) | 2026-05-08 |
| Online policy test assignment and snapshot cutoff | 2026-05-09 00:00 city time; its campaign runs 2026-05-09 to 2026-05-15 |
| Online policy test final read | 2026-07-16 |
| Refreshed snapshot cutoff | 2026-07-17 00:00 city time |
| First monitoring cohort cutoff | 2026-07-24 00:00 city time, then every 7 days for 6 weeks |

### 5.4 Sizes and design

| Setting | Value |
|---|---|
| Users in the first experiment | 50,000 |
| Initial experiment holdout share | 5% |
| Planning base rate | 25% |
| Planning lift (for power) | 2 pp |
| Bootstrap replicates | 500 |

### 5.5 Policy and budget

| Setting | Value |
|---|---|
| Coverage cap | 20% |
| Budget per user | $1.00 |
| Effect threshold for the threshold policy | 3 pp |
| Incumbent policy action | 15% coupon |

### 5.6 Data checks

| Check | Limit |
|---|---|
| Sample ratio mismatch: stop if p is below | 0.001 |
| Largest standardized mean difference | 0.1 |
| Share of users outside training support | 5% |
| Feature drift (PSI) per feature | 0.2 |
| Minimum users per arm and cell | 100 |

### 5.7 Online policy test

| Setting | Value |
|---|---|
| Users in the online policy test | 240,000 |
| Candidate / incumbent / holdout / exploration | 42.5% / 42.5% / 5% / 10% |
| Minimum detectable primary lift (sets the sample size) | 0.3 pp |
| Planned power at a two-sided 5% level | 80% |
| Rule to advance | Primary lower bound > 0, guardrails within their margins |
| Primary-outcome harm margin | 0.5 pp |
| Long-window outcome margin | 0.03 per user |
| Net contribution margin | $0.04 per user |
| Maximum delivery failure | 5% |
| Maximum checkout error | 2% |
| Maximum cancel or refund | 3% |

### 5.8 Monitoring

6 production weeks of 20,000 new users each after the online test.

## 6. Follow-up experiment

The second-round experiment tests whether the uplift policy recommended by stage 7 (Budget optimize) improves 30-day retention against the existing policy, with the same coupon budget per customer.

[`coupon_30d_retention_top20_03`](coupon_30d_retention_top20_03.md)
