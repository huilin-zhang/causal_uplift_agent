# Coupon order rate: how the data is generated

The users and outcomes in this experiment are simulated. No real customer data is used. The simulator is
[simulator.py](simulator.py) (`CouponSimulator`), named by `adapter` in [../plan/plan.yaml](../plan/plan.yaml). The
pipeline calls it at fixed points and never sees its formulas: it only sees user tables and outcome tables, as it
would with real data. The true effect is known, so the Evaluate step can check whether the models recover it.

All numbers below are read from `simulator.py` and the pipeline code. `S` is the `seed` in `plan.yaml`.

## Who calls the simulator, and when

| Pipeline step | Simulator call | Users | Seed | Saved as (in `data/<release>/`) |
|---|---|---|---|---|
| ETL | `snapshot("first")` | `first_users` (50,000) | S | `first_snapshot.csv.gz` |
| ETL | `snapshot("online")` | `online.users` (50,000) | S+105 | `online_snapshot.csv.gz` |
| ETL | `screening()` | counts only | S+1 | in the ETL and Treatment reports |
| Treatment | `observe()` on the first cohort | same users | S+3 | `first_assignments`, `first_delivery`, `first_outcomes` |
| Online test | `observe()` on the online cohort | same users | S+102 | `online_assignments`, `online_delivery`, `online_outcomes` |
| Record | `snapshot("refresh")` | size of the online cohort | S+115 | `refreshed_snapshot.csv.gz` |
| Monitor | `snapshot("week")` then `observe()`, for weeks 1–6 | `weekly_users` (20,000) each | S+200+w, S+300+w | not saved; summarized in the Monitor report |
| Evaluate | `truth()` on the test split | test users | none | not saved; used for PEHE and calibration against the truth |

The pipeline, not the simulator, does the random assignment (seed S+2 for the first experiment, S+100 for the
online test, S+250+w for monitoring weeks) and the train/validation/test split (seed S+4, 60/20/20). The
pipeline also saves `train.csv.gz`, `validation.csv.gz` and `test.csv.gz` in the same data folder.

Every cohort is an independent draw. User IDs encode the cutoff date and the cohort type, so the first, online,
refresh and weekly cohorts never share a user. The pipeline checks this before the online test.

## Dates in one round

- `first_at`: first assignment (the `--first-at` argument).
- First read: `first_at` + 28 days (`long_hours`) + 24 hours (`label_lag_hours`), when the 28-day label is mature.
- `online_at`: first read + 1 day. The online cohort's features are frozen at this time.
- Final read: `online_at` + 28 days + 24 hours.
- Refresh cutoff: final read + 1 day.

Each user's feature row has `feature_at` = cutoff − 2 hours and `available_at` = cutoff − 1 hour. The ETL step
rejects any row whose features are dated after the cutoff.

## User snapshot

Each user gets a lifecycle type first, and the other columns depend on it.

| Column | How it is drawn |
|---|---|
| `lifecycle` | new 25%, lapsed 25%, active 50% |
| `orders_90d` | new: 0; lapsed: Poisson(1.4); active: Poisson(6.0) |
| `orders_28d` | Binomial(`orders_90d`, p), p = 0 for lapsed, 0.45 otherwise |
| `orders_7d` | Binomial(`orders_28d`, 0.26) |
| `subtotal_mean_90d` | Normal(28, 9) clipped to $9–$55 when the user has orders, else 0 |
| `subtotal_median_90d` | the mean plus Normal(0, 2), floored at 0; 0 with no orders |
| `threshold_usd` | users with orders: mean rounded up to the next $5, at least $15; no orders: $25 |
| `threshold_band` | `threshold_usd` capped at $40 (used for strata) |
| `order_recency_days` | 1–7 if any order in 7 days; 8–28 if any in 28 days; 29–90 if any in 90 days; else 91 |
| `active_days_7d` | Binomial(7, p), p = 0.44 new, 0.22 lapsed, 0.58 active |
| `account_days` | new: 1–29; others: 30–1,499 |
| `lifetime_orders` | `orders_90d` + Poisson(0 new, 2 lapsed, 8 active) |
| `threshold_hit_share` | Beta(3, 5) with orders, else 0 |
| `coupon_order_share_28d` | Beta(2, 5) when `orders_28d` > 0, else 0 |
| `member` | Bernoulli(0.06) for new users, Bernoulli(0.22) for others |
| `history_group` | "0", "1–2" or "3+" orders in 90 days |
| `stratum` | `threshold_band` : `lifecycle` (randomization strata) |
| `prior_delivery_count`, `days_since_delivery` | 0 and 365 (no earlier experiment coupons) |

`screening()` returns made-up counts of users removed before the snapshot: opted out of promotions 3.1%, fraud or
payment review 0.4%, outside delivery regions 1.2%, active in another coupon experiment 1.8%. These users are
not modeled.

## Coupon terms

The discount is `threshold × rate` for rates 0%, 5%, 15% and 25%, rounded to $0.50 (halves round up), with a
$1 minimum. Control gets $0. Example: a $25 threshold gives $1.50, $4.00 and $6.50.

## The planted response (the "truth")

Order probability without a coupon:

    base = sigmoid(−1.8 + 0.41·active_days_7d + 0.26·log(1 + orders_28d)
                   − 0.44·[lapsed] − 0.65·[new] + 0.35·member)

How much a user responds to a coupon:

    response = 0.015 + 0.080·[responsive] − 0.028·[low engagement] − 0.014·[stretch]

- responsive: `active_days_7d` between 2 and 4 and `coupon_order_share_28d` > 0.20
- low engagement: `active_days_7d` ≤ 1
- stretch: `threshold_usd` ≥ $35

Order probability within 7 days, by arm (clipped to 0.001–0.999):

| Arm | Probability |
|---|---|
| No coupon | base |
| 5% coupon | base + 0.46·response |
| 15% coupon | base + response |
| 25% coupon | base + 1.22·response − 0.009·[stretch] |

So the effect differs by user. Responsive users gain about 9.5 points from the 15% coupon. Users with low
engagement and a high threshold have a negative response (0.015 − 0.028 − 0.014 = −0.027): a coupon lowers their
chance of ordering. What drives the baseline (activity, recent orders) is different from what drives the response
(mid activity plus past coupon use), so ranking users by risk is not the same as ranking them by uplift.

`truth()` gives the expected 7-day order probability for each arm after delivery failures:
`p(no coupon) + 0.985 × (p(arm) − p(no coupon))`.

## Outcomes of one assignment (`observe()`)

For each assigned user, in this order:

1. Delivered: a coupon arm is delivered with probability 0.985. A failed delivery means the user is actually
   treated as no coupon. Delivery time is assignment + 1 minute.
2. Shown: 78% of delivered coupons. Claimed: 75% of shown coupons.
3. Ordered within 7 days (`outcome`): Bernoulli with the probability of the arm actually received.
4. Orders in 7 days: 1 + Poisson(0.16) for users who ordered, else 0.
5. Redeemed: claimed, ordered, and a draw with probability 0.35 + 0.4·`threshold_hit_share`.
6. Coupon cost: the discount of the assigned arm when redeemed, else $0.
7. Orders in 28 days (`long_outcome`): 7-day orders + Poisson(0.35 + 2.6·base). The coupon changes 28-day
   orders only through the 7-day orders.
8. Gross value: $13.50 per order. Net contribution = gross value − coupon cost.
9. Checkout error (0.8%) and cancel or refund (1%): random, the same in every arm.
10. Label timing: the 7-day label is available 168 + 24 hours after assignment; the 28-day label 672 + 24 hours
    after assignment.

## Online test data

The online cohort is a fresh `snapshot("online")` drawn with the same rules as the first cohort. The pipeline
splits it into exploration 10%, long-term holdout 5%, incumbent policy 42.5% and candidate policy 42.5%. The
incumbent and candidate policies choose each user's coupon from the frozen model. Exploration users get a random
coupon with the design probabilities. `observe()` then generates the outcomes with the same response model as in
the first experiment.

## Refreshed snapshot and monitoring weeks

`snapshot("refresh")` keeps 90% of the online users and adds 10% new users. For kept users it moves
`active_days_7d` by −1, 0 or +1 (kept within 0–7) and records the coupons delivered before the cutoff in
`prior_delivery_count` and `days_since_delivery`. The response model does not use these two columns.

Each of the six monitoring weeks draws a new `snapshot("week")` of 20,000 users. The pipeline splits it into
exploration 10%, holdout 5% and serving 85%, serves the policy, and calls `observe()`. Nothing is shifted on
purpose, so any drift alert comes from sampling noise.

## Limits of this data

- Results show whether the pipeline finds the planted effect. They say nothing about how real users respond to
  coupons.
- The response model is fixed in code. A model can only find structure the simulator contains.
- The Airflow schedule adds the run date to the seed, so each weekly run draws new users. A run started from the
  command line or the web app uses the seed in `plan.yaml` and draws the same users each time.
