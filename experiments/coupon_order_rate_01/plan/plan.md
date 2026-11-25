# Restaurant coupon order rate: experiment plan

> Generated from `plan.yaml` by `python -m pipelines.run_pipeline render-plan coupon_order_rate_01`. Edit `plan.yaml`, not this file.

Experiment `coupon_order_rate_01` · plan version `v1.2-simulation` · simulated data (`experiments.coupon_order_rate_01.data.simulator:CouponSimulator`, seed 20261124)

## 1. Question and decision

- **Question:** Does a 5%, 15% or 25% threshold coupon raise the share of users who order within 7 days?
- **Hypothesis:** A coupon lowers the effective price and may increase orders, but may also just subsidize orders.
- **Decision rule:** Roll out only if the order rate rises and net contribution and the long-window orders guardrail also hold.

## 2. Treatment and control

Treatment W is the coupon arm assigned to a user: one single-use, fixed-amount restaurant coupon worth 5%, 15% or 25% of the user's personal order threshold (US$ off an order at or above the threshold, rounded to $0.50, minimum $1.00), issued at assignment and valid for 168 hours. W = 0 is no coupon. The unit of randomization, treatment and analysis is the user.

- **Unit:** user
- **Control:** The No coupon arm, plus a long-term holdout of 5% of eligible users set aside before assignment and reported separately.

| Arm | Share of the main experiment | Share of eligible users |
|---|---|---|
| No coupon | 25% | 23.75% |
| 5% coupon | 25% | 23.75% |
| 15% coupon | 25% | 23.75% |
| 25% coupon | 25% | 23.75% |

Long-term holdout: 5% of eligible users, set aside before the arms.

## 3. Outcomes and windows

- **Primary outcome:** At least one qualifying completed restaurant order within 168 hours (window 168 hours)
- **Long-window outcome:** Qualifying completed restaurant orders per assigned user over 28 days (window 672 hours)
- **Data lag before a read:** 24 hours

## 4. Metrics

| Metric | Definition |
|---|---|
| order_rate | users with at least one qualifying order in 168 h / assigned users |
| order_rate_uplift | order rate of a coupon arm - order rate of No coupon |
| orders_per_user | qualifying orders in 168 h / assigned users |
| coupon_cost_per_user | redeemed coupon cost / assigned users |
| net_contribution_per_user | ($13.50 x qualifying orders - coupon cost) / assigned users |
| long_orders_per_user | qualifying orders in 28 days / assigned users |

## 5. Business targets

- **North Star:** Order rate. Increase. It is the experiment's primary metric; no company-wide North Star is defined. (`primary` = At least one qualifying completed restaurant order within 168 hours)

### Business goals

| Goal | Rule | Checked with |
|---|---|---|
| Coupon arm lift | At least one arm's Bonferroni-corrected interval lies above 0 | `planning_treatment_lift` = 0.02 |
| Policy lift | Candidate minus incumbent order rate, lower bound >= +0.2 pp | `online.minimum_lift` = 0.002 |
| Net contribution | Candidate minus incumbent, lower bound >= -$0.04 per user | `online.profit_margin` = 0.04 |
| Budget | At most $1.00 per user and 20% of users | `budget_per_user` = 1.0 |

### Guardrails

| Guardrail | Rule | Checked with |
|---|---|---|
| Long-window orders | Lower bound >= -0.03 orders per user | `online.long_margin` = 0.03 |
| Order-rate harm | Interval entirely below -0.5 pp triggers a revert | `online.harm_margin` = 0.005 |
| Delivery failure | At most 5% | `online.max_delivery_failure` = 0.05 |
| Checkout errors | At most 2% | `online.operating_limits.checkout_error` = 0.02 |
| Cancel or refund | At most 3% | `online.operating_limits.cancel_or_refund` = 0.03 |

## 6. User features

Feature version `coupon-features-v1`, frozen at the assignment cutoff: `account_days`, `lifetime_orders`, `order_recency_days`, `orders_7d`, `orders_28d`, `subtotal_median_90d`, `threshold_hit_share`, `active_days_7d`, `coupon_order_share_28d`, `member`.

- **CUPED covariate:** `orders_28d`
- **Segments:** `history_group`, `threshold_band`, `lifecycle`, `member`

## 7. Sizes and design

| Setting | Value |
|---|---|
| Users in the first experiment | 50,000 |
| Long-term holdout share | 5% |
| Planning base rate | 25% |
| Planning lift (for power) | 2 pp |
| Bootstrap replicates | 500 |

## 8. Policy and budget

| Setting | Value |
|---|---|
| Coverage cap | 20% |
| Budget per user | $1.00 |
| Effect threshold for the threshold policy | 3 pp |
| Incumbent policy action | 15% coupon |

## 9. Data checks

| Check | Limit |
|---|---|
| Sample ratio mismatch: stop if p is below | 0.001 |
| Largest standardized mean difference | 0.1 |
| Share of users outside training support | 5% |
| Feature drift (PSI) per feature | 0.2 |
| Minimum users per arm and cell | 100 |

## 10. Online policy test

| Setting | Value |
|---|---|
| Users | 50,000 |
| Candidate / incumbent / holdout / exploration | 42.5% / 42.5% / 5% / 10% |
| Minimum primary-outcome lift to advance | 0.2 pp |
| Primary-outcome harm margin | 0.5 pp |
| Long-window outcome margin | 0.03 per user |
| Net contribution margin | $0.04 per user |
| Maximum delivery failure | 5% |
| Maximum checkout error | 2% |
| Maximum cancel or refund | 3% |

## 11. Monitoring

6 production weeks of 20,000 new users each after the online test.
