# coupon_30d_retention: how the data is generated

The customers, coupons and orders in this experiment are simulated. No real customer data is used. The simulator
is [simulator.py](simulator.py) (`CouponSimulator`), named by `adapter` in [../plan/plan.yaml](../plan/plan.yaml).
It produces the data that the plan [`coupon_30d_retention_01`](../plan/coupon_30d_retention_01.md) asks for:
the customer snapshot, the coupon assignment and redemption, an order log, support tickets, and per-user
summaries of every index in section 3 of the plan. The pipeline calls the simulator at fixed points and never sees
its formulas: it only sees tables, as it would with real data. The true effect is known, so the Evaluate step can
check whether the models recover it.

All numbers below are read from `simulator.py` and the pipeline code. `S` is the `seed` in `plan.yaml`.

## Who calls the simulator, and when

| Pipeline step | Simulator call | Users | Seed | Saved as (in `data/<release>/`) |
|---|---|---|---|---|
| ETL | `snapshot("first")` | `first_users` (50,000) | S | `first_snapshot.parquet` |
| ETL | `history()` on the first cohort | same users | S, stream `[S, 0, 9]` | `first_history_orders`, `first_history_users`, `first_history_activity` |
| ETL | `snapshot("online")` | `online.users` (240,000) | S+105 | `online_snapshot.parquet` |
| ETL | `screening()` | counts only | S+1 | in the ETL and Treatment reports |
| Treatment | `observe()` on the first cohort | same users | S+3 | `first_assignments`, `first_delivery`, `first_outcomes`, `first_orders`, `first_order_items`, `first_support_tickets` |
| Online test | `observe()` on the online cohort | same users | S+102 | `online_assignments`, `online_delivery`, `online_outcomes`, `online_orders`, `online_order_items`, `online_support_tickets` |
| Record | `snapshot("refresh")` | size of the online cohort | S+115 | `refreshed_snapshot.parquet` |
| Monitor | `snapshot("week")` then `observe()`, for weeks 1–6 | `weekly_users` (20,000) each | S+200+w, S+300+w | `week<w>_snapshot`, `week<w>_assignments`, `week<w>_delivery`, `week<w>_outcomes`, `week<w>_orders`, `week<w>_order_items`, `week<w>_support_tickets` |
| Evaluate | `truth()` and `retention_truth()` on the test split | test users | none | `test_truth.parquet`: `user_id`, one `true_<action>` column per action (expected primary outcome, `order_and_reorder_30d`; used for PEHE and calibration) and one `true_later_orders_<action>` column per action (expected orders in the 30 days after the campaign) |

Every file is a Parquet table (`<name>.parquet`). The pipeline, not the simulator, does the random assignment
(seed S+2 for the first experiment, S+100 for the online test, S+250+w for monitoring weeks) and the
train/validation/test split (seed S+4, 60/20/20). It writes the arm to `treatment_coupon` in the first
experiment (0–3 for the arms, −1 for the long-term holdout) and to `treatment_uplift` in the online test. The
pipeline also saves `train.parquet`, `validation.parquet` and `test.parquet` in the same data folder.

Every table the simulator produces in a run is saved in this experiment's own folder,
`experiments/coupon_30d_retention/data/<release>/`, and `manifest.json` in `results/<release>/` records the
hash of each file. Nothing generated is written outside the experiment folder. The Airflow `prepare_data` task
stages its snapshots in `data/.staging/<release>/` and removes them once the release is recorded.

Every cohort is an independent draw. User IDs encode the cutoff date and the cohort type, so the first, online,
refresh and weekly cohorts never share a user. The pipeline checks this before the online test.

## What the plan tells the simulator

`plan.yaml` names the outcomes and their windows; the simulator only produces the columns.

| Setting | Value | Meaning |
|---|---|---|
| `campaign_hours` | 168 (7 days) | the coupon is valid and the campaign runs for this long after assignment |
| `primary_column` | `order_and_reorder_30d` | copied into `outcome`, the pipeline's primary outcome |
| `primary_hours` | 888 (7 + 30 days) | `outcome` is complete at this time; `primary_available_time` = assignment + 888 + 24 hours |
| `long_column` | `ordered_31_60d` | copied into `long_outcome`, the pipeline's long-window guardrail |
| `long_hours` | 1,608 (7 + 60 days) | `long_outcome` is complete at this time; `long_available_time` = assignment + 1,608 + 24 hours |

The simulator accepts `ordered` or `order_and_reorder_30d` as `primary_column`, and `orders_in_28_days`,
`ordered_31_60d` or `ordered_31_90d` as `long_column`. It refuses a plan whose window ends before the outcome it
names is complete.

## Dates in one round

- `first_at`: first assignment (the `--first-at` argument). The campaign starts at assignment and lasts
  `campaign_hours` (7 days). `plan.yaml` sets `campaign_start_date: 2026-03-01` and
  `city_time_zone: America/New_York`, so the campaign runs from 2026-03-01 to 2026-03-07 in the city. The website
  and `run_pipeline run` start the round at local midnight of that date (2026-03-01T05:00:00Z) unless
  `--first-at` names another time. Any other date only moves the calendar.
- First read: `first_at` + 67 days (`long_hours`) + 24 hours (`label_lag_hours`), when both labels are mature.
- `online_at`: the local midnight that opens the day after the first read (2026-05-09 for the plan's dates). The
  online cohort's features are frozen at this time, and its 7-day campaign runs 2026-05-09 to 2026-05-15.
- Early online read: `online_at` + 37 days + 24 hours, when the primary outcome is mature and the long-window
  guardrail is still pending.
- Final read: `online_at` + 67 days + 24 hours.
- Refresh cutoff: the local midnight that opens the day after the final read. Weekly monitoring cohorts start
  7 days later. `plan.md` section 5.3 lists every date.

Each user's feature row has `feature_time` = cutoff − 2 hours and `available_time` = cutoff − 1 hour. The ETL step
rejects any row whose features are dated after the cutoff.

## User snapshot

Each user gets a lifecycle type first, and the other columns depend on it.

| Column | How it is drawn |
|---|---|
| `lifecycle` | new 25%, dormant 25%, active 50% |
| `orders_90d` | new: 0; dormant: Poisson(1.4); active: Poisson(6.0) |
| `orders_28d` | Binomial(`orders_90d`, p), p = 0 for dormant, 0.45 otherwise |
| `orders_7d` | Binomial(`orders_28d`, 0.26) |
| `subtotal_mean_90d` | average historical spend per order: Normal(28, 9) clipped to $9–$55 when the user has orders, else 0 |
| `subtotal_median_90d` | the mean plus Normal(0, 2), floored at 0; 0 with no orders |
| `threshold_usd` | spend level: users with orders: mean rounded up to the next $5, at least $15; no orders: $25 |
| `threshold_band` | `threshold_usd` capped at $40 (used for strata) |
| `order_recency_days` | 1–7 if any order in 7 days; 8–28 if any in 28 days; 29–90 if any in 90 days; else 91 |
| `active_days_7d` | Binomial(7, p), p = 0.44 new, 0.22 dormant, 0.58 active |
| `account_days` | new: 1–29; others: 30–1,499 |
| `lifetime_orders` | `orders_90d` + Poisson(0 new, 2 dormant, 8 active) |
| `threshold_hit_share` | Beta(3, 5) with orders, else 0 |
| `coupon_order_share_28d` | Beta(2, 5) when `orders_28d` > 0, else 0 |
| `member` | Bernoulli(0.06) for new users, Bernoulli(0.22) for others |
| `prior_order_count_90d` | Prior 90-day order count band: "0 orders", "1–2 orders" or "3+ orders" |
| `stratum` | `threshold_band` : `lifecycle` (randomization strata) |
| `prior_delivery_count`, `days_since_delivery` | 0 and 365 (no earlier experiment coupons) |
| `signup_channel` | organic 45%, paid_search 25%, referral 15%, social 15% |
| `delivery_zone` | one of 12 zones, `Z01`–`Z12`, equally likely |
| `usual_order_day_of_week` | users with orders: Mon–Sun, weighted toward Friday–Sunday; no orders: `none` |
| `usual_order_time` | users with orders: an hour as `HH:00`, lunch 11–13 (35%), dinner 17–20 (about 55%), late 21–23; no orders: `none` |
| `prior_cancellation_count` | Poisson(0.02 × `lifetime_orders`) |
| `prior_refund_count` | Poisson(0.03 × `lifetime_orders`) |
| `prior_support_ticket_count` | Poisson(0.02 + 0.04 × `lifetime_orders`) |
| `snapshot_time` | the cutoff |
| `campaign_start_time`, `campaign_end_time` | the cutoff, and the cutoff + 7 days (end not included) |
| `campaign_window` | first and last local campaign dates, e.g. `2026-03-01/2026-03-07` |
| `city_time_zone` | `America/New_York` (assumed; the plan names no city) |

The columns from `signup_channel` to `prior_support_ticket_count` come from a second random stream, so adding them
did not change any of the earlier columns. The model features are the ten listed under `features` in
`plan.yaml`; the other columns are descriptive and do not change any outcome.

`screening()` returns made-up counts of users removed before the snapshot: opted out of promotions 3.1%, fraud or
payment review 0.4%, outside delivery regions 1.2%, active in another coupon experiment 1.8%. These users are
not modeled.

## Order history before the campaign

The prediction baseline (stage 4.1) is trained on a week before the campaign, so it needs orders from before the
cutoff. The snapshot only has counts, so `history()` back-fills a log of completed orders for the first cohort that
keeps those counts exactly. It uses its own random stream (`[S, 0, 9]`), so no other column or table changes.

- Bands, in days before the cutoff C: `orders_7d` orders fall in (0, 7], `orders_28d − orders_7d` in (7, 28],
  `orders_90d − orders_28d` in (28, 90], and `lifetime_orders − orders_90d` from day 90 back to signup. Times are
  uniform inside a band. This is the exact conditional distribution if a user's order rate is constant within the
  band.
- The most recent order lands on day `order_recency_days`, so the recency rebuilt from the log matches the snapshot.
- No order falls before signup. Days 28–90 are cut at signup. When a user's older orders cannot fit (an account
  under 90 days old with orders older than 90 days), they fall on days 90–120 and the signup date moves back to
  just before the oldest order. In the 2026-03-01 draw this happens for 1,516 of 50,000 users.
- Each order gets a subtotal of Normal(average spend, 0.2 × average spend), clipped to 0.5–2 times it (users with
  no 90-day average draw a spend from Normal(28, 9), clipped to $9–$55). It also gets a coupon flag
  (probability `coupon_order_share_28d`, or Beta(2, 5) when that is 0) and a threshold flag (probability
  `threshold_hit_share`, or Beta(3, 5)). Completion times are whole seconds; the order is placed 25–60 minutes
  earlier.
- History order ids count down from `<user_id>999`, so they never meet the campaign order ids, which count up
  from `<user_id>000`.
- App activity (`active_days_7d`) is not an order, so it is drawn. At C it is the snapshot value. At each earlier
  time the pipeline asks for (the label-week start H), it is the number of days with an order in the 7 days
  before, or a fresh Binomial(7, p) draw by lifecycle if that is larger. That uses the lifecycle known at C, which
  is a small use of later information. Users who signed up after H get 0.
- `member` is the snapshot value at every time; users who had not signed up get 0.

The pipeline (`app/agents/estimate_baseline.py`) rebuilds the ten plan features from this log at any time:
order counts in 7, 28 and 90 days, lifetime orders, recency (capped at 91), the 90-day median subtotal, the 90-day
threshold share and the 28-day coupon share. At C, the counts, recency, lifetime orders, activity and membership
match the snapshot exactly (a test checks this). The median subtotal and the two shares come from the per-order
draws, so they track the snapshot's values without equalling them. In the 2026-02-01 draw their correlations with
the snapshot were 0.97, 0.71 and 0.67.

Limits: before the cutoff, Y depends only on these counts and where the orders fall. `member` and `active_days_7d`
change the campaign outcome (see the planted response below), but they have no effect on orders before the
campaign. A model trained on the pre-campaign week can only learn from the order history.

| Table | Columns |
|---|---|
| `first_history_orders` | `order_id`, `user_id`, `order_placed_time`, `order_completed_time`, `order_subtotal_usd`, `coupon_used`, `threshold_hit`, `order_status` (`completed`), `is_qualifying_order`, `record_available_time` |
| `first_history_users` | `user_id`, `signup_time`, `member` |
| `first_history_activity` | `user_id`, `activity_time`, `active_days_7d` |

The pipeline also saves `baseline_training.parquet` (features at H, the label `y`, and the split) and
`baseline_scores.parquet` (`user_id`, `score` on the features at C, and `baseline_chosen`).

## Coupon terms

The coupon is a single-use discount in US dollars, valid during the 7-day campaign. Its value is the arm's rate
(5%, 15% or 25%) times the customer's average historical spend per order (`subtotal_mean_90d`), rounded half-up to
the cent. A customer with no order history (`orders_90d` = 0) counts as spending $25 per order. Control gets $0.
There is no minimum order. Examples: no history gives $1.25, $3.75 and $6.25; a $30.10 average gives $1.51, $4.52
and $7.53. The pipeline reads these values from `limits()` for the budget, and `coupon_amount_usd` records them.

## The planted response (the "truth")

Order probability without a coupon:

    base = sigmoid(−1.8 + 0.41·active_days_7d + 0.26·log(1 + orders_28d)
                   − 0.44·[dormant] − 0.65·[new] + 0.35·member)

How much a user responds to a coupon (parameters under `simulated_true_effect` in `plan.yaml`):

    response = 0.015 + 0.080·[responsive] − 0.028·[low engagement] − 0.014·[stretch]

- responsive: `active_days_7d` between 2 and 4 and `coupon_order_share_28d` > 0.20
- low engagement: `active_days_7d` ≤ 1
- stretch (high spend level): `threshold_usd` ≥ $35

Probability of at least one completed order during the 7-day campaign, by arm (clipped to 0.001–0.999):

| Arm | Probability |
|---|---|
| No coupon | base |
| 5% coupon | base + 0.46·response |
| 15% coupon | base + response |
| 25% coupon | base + 1.22·response − 0.009·[stretch] |

So the effect differs by user. Responsive users gain about 9.5 points from the 15% coupon. Users with low
engagement and a high spend level have a negative response (0.015 − 0.028 − 0.014 = −0.027): a coupon lowers
their chance of ordering. What drives the baseline (activity, recent orders) is different from what drives the
response (mid activity plus past coupon use), so ranking users by risk is not the same as ranking them by uplift.

`order_truth()` gives the expected campaign order probability for each arm after delivery failures:
`p(no coupon) + 0.985 × (p(arm) − p(no coupon))`. `truth()` gives the expected primary outcome; for
`order_and_reorder_30d` see the planted retention effect below.

## The planted retention effect

Section 5.2 of the plan sets these values under `simulated_retention_effect` in `plan.yaml`.

Orders after the campaign. Without a coupon, a customer completes

    organic = exp(−1.85 + 0.80·log(1 + orders_90d) + 0.70·log(1 + orders_28d) + 0.20·member)

orders on average in the 30 days after the campaign. Each customer's own rate is `organic × Z`, where Z ~
Gamma(shape 2, mean 1) makes some customers heavier than others with the same history. On days 31–90 after the
campaign the rate is 0.70 times that, because ordering slows after a month. Z is independent of the campaign
order, so a customer's history, not the campaign order, predicts later ordering.

The coupon's effect. A delivered coupon (redeemed or not) multiplies the customer's post-campaign rate by a
factor that depends on the arm and on the lifecycle:

| Arm | New or dormant customer | Active customer |
|---|---|---|
| No coupon | 1 | 1 |
| 5% coupon | 1 + 0.4·(0.06 + 0.10) = 1.064 | 1 + 0.4·(0.06 − 0.08) = 0.992 |
| 15% coupon | 1 + 0.06 + 0.10 = 1.16 | 1 + 0.06 − 0.08 = 0.98 |
| 25% coupon | 1 + 1.5·(0.06 + 0.10) = 1.24 | 1 + 1.5·(0.06 − 0.08) = 0.97 |

- `carryover_lift` 0.06: a delivered coupon reminds customers of the app after it expires.
- `new_customer_habit_lift` 0.10: new and dormant customers form a habit from a discounted order.
- `established_pull_forward` 0.08: active customers move orders into the campaign and wait for the next deal.
- The 5% and 25% arms scale the change by 0.4 and 1.5. A failed delivery gives factor 1.
- On days 31–90 only half the change remains (`persistence` 0.5).

`retention_truth()` gives the expected post-campaign 30-day orders per arm after delivery failures:
`organic × (1 + 0.985 × (factor − 1))`. The coupon also changes the 30-day reorder rate through the campaign:
it adds campaign orders, and it changes which customers order.

`truth()` for the primary outcome `order_and_reorder_30d` is exact for the simulator:

    J(arm) = p(arm) × R(arm)
    R(arm) = 1 − exp(−0.16) × mean over the first order's hour u of (1 + a(u)/2)^−2
    a(u)   = organic × factor(arm) / 30 × (21 + (u + 48) / 24)
    truth  = J(no coupon) + 0.985 × (J(arm) − J(no coupon))

Here 0.16 is the mean number of further campaign orders, which always fall in the window. a(u) is the expected
number of post-campaign orders placed within 30 days of a first order at hour u: all of days 7–28 plus the part of
days 28–37 before u + 30 days. (1 + a/2)^−2 is the chance of none under Z ~ Gamma(2). The mean over u uses 32
Gauss–Legendre nodes. A second order is a completed order placed after the first one that completes within 30 days
of the first completion. On 200,000 users per seed the simulated joint rate matches `truth()` in every arm within
the sampling error.

The levels are calibrated to the plan's no-coupon 30-day reorder rates: new 25%, dormant 35%, active 70%. A test
checks them within 3 points on 60,000 users. Sources for the levels and the directions of the effect are listed
in section 5.2 of the plan. No study reports a coupon's retention lift on a food delivery app in percentage
points, so the effect sizes are assumptions chosen to be small, as in the published experiments.

## Outcomes of one assignment (`observe()`)

For each assigned user, in this order:

1. Delivered: a coupon arm is delivered with probability 0.985. A failed delivery means the user is actually
   treated as no coupon. Delivery time is assignment + 1 minute.
2. Shown: 78% of delivered coupons. Claimed: 75% of shown coupons.
3. Ordered during the campaign (`ordered`): Bernoulli with the probability of the arm actually received.
4. Completed campaign orders (`orders`): 1 + Poisson(0.16) for users who ordered, else 0.
5. Redeemed: claimed, ordered, and a draw with probability 0.35 + 0.4·`threshold_hit_share`. The coupon is used
   on the first completed campaign order.
6. Coupon cost (`cost`): the coupon value of the assigned arm when redeemed, else $0. The platform funds all of it.
7. Later orders: Z ~ Gamma(2, mean 1), then `later_rate` = organic × Z × factor of the arm actually received / 30
   completed orders per day (see the planted retention effect). Days 7–28 after assignment: Poisson(21 ×
   `later_rate`). Days 28–37: Poisson(9 × `later_rate`). Days 37–97: Poisson(60 × 0.70 × organic × Z × (1 + 0.5
   × (factor − 1)) / 30). Times are uniform within each span.
8. Orders in 28 days (`orders_in_28_days`): campaign orders plus the day 7–28 orders.
9. Checkout error (`checkout_error`): 0.8% of users, the same in every arm.
10. Label timing: each column is available 24 hours after its window closes (see the outcomes table below).

Steps 1–6 use the same random draws as earlier releases, so `ordered` and `orders` did not change. The order
log and tickets come from a second random stream. `outcome` and `long_outcome` are then copied from the columns
the plan names (see "What the plan tells the simulator").

### Order log (`<prefix>_orders`)

One row per order placed from the start of the campaign to 90 days after it ends.

- The first campaign order is placed at a uniform time in the campaign (ending at least an hour before the
  campaign ends). Other campaign orders are placed at uniform times after it. Each order is completed 25–60
  minutes after it is placed.
- Before 2% of completed orders, the customer places an order that is then canceled, 10–40 minutes earlier
  (`order_status` = `canceled`, `canceled_time` 2–15 minutes after placing). A canceled order is not a completed
  order and does not count in `orders`.
- Order subtotal: Normal(average spend, 0.2 × average spend), clipped to 0.5–2 times the average spend.
- Refunds of completed orders: full 0.5%, partial (30% of the subtotal) 2.0%, 1–48 hours after completion.
- Platform revenue before discounts: 0.30 × subtotal + $11.00 per completed order. Variable order cost: $6.00
  plus any refund. Canceled orders have neither.
- `is_qualifying_order` is true for completed orders. Every simulated order is a food delivery order
  (`fulfillment_type` = `delivery`); the plan's indexes count food delivery orders only, so no pickup orders are drawn.
- `in_campaign` marks orders placed during the campaign. `coupon_id` and `platform_funded_coupon_cost` are set on
  the order that redeemed the coupon.
- Market and calendar context, by local date and zone: `is_holiday` (US federal holidays), `severe_weather` (5%
  of days, citywide), `concurrent_promotion` (10% of days, citywide), `major_local_event` (3% of zone-days),
  `restaurant_availability` (share of restaurants open, Beta(30, 4)), `delivery_capacity` (courier capacity
  ratio, Normal(1, 0.08) clipped to 0.7–1.3). The draws depend on the plan seed and the date, so every cohort sees
  the same day the same way. The context does not change any outcome.
- Order details, from their own random stream (the seed with `2` appended), so they change no outcome and no other
  column:
  - `restaurant_id` (`<zone>-R01`…`R25`, 25 restaurants per zone, lower numbers more popular) and `courier_id`
    (`<zone>-C01`…`C15`; empty for canceled orders, which never reach a courier).
  - Kitchen and courier times, in order inside the placed-to-completed span: `restaurant_accepted_time`,
    `prep_started_time`, `food_ready_time`, `courier_pickup_time`. Prep takes the largest share of the span. Empty for
    canceled orders.
  - `payment_method`: credit card 50%, debit card 22%, digital wallet 23%, gift card or credit 5%.
    `device_category`: iOS app 45%, Android app 38%, mobile web 9%, desktop web 8%.
  - `delivery_fee_usd`: $0 (10%), $1.99, $2.99, $3.99 or $4.99; members pay $0 with probability 0.7; $0 on canceled
    orders. `tip_usd`: 80% of completed orders, 10–25% of the subtotal. The platform revenue above still uses the
    fixed $11.00 fee and ignores both columns.
  - `item_count` (1–6) and the `order_items` table (below).
- `record_available_time`: the last event of the order (completion, cancellation or refund) + 24 hours.

Columns: `order_id`, `user_id`, `order_placed_time`, `order_completed_time`, `order_date`, `local_date`,
`local_time`, `order_status`, `is_qualifying_order`, `in_campaign`, `is_canceled`, `canceled_time`,
`refund_status`, `refunded_time`, `refund_amount_usd`, `order_subtotal_usd`, `coupon_id`,
`platform_revenue_before_discounts`, `platform_funded_coupon_cost`, `variable_order_cost`, `delivery_zone`, the
six context columns, the order details (`restaurant_id`, `courier_id`, `fulfillment_type`, `item_count`,
`payment_method`, `device_category`, `delivery_fee_usd`, `tip_usd` and the four kitchen and courier times) and
`record_available_time`.

### Order items (`<prefix>_order_items`)

One row per item line of every order in the log, canceled orders included. Columns: `order_id`, `line_number`,
`item_id` (`<restaurant_id>-` plus a category letter and a number), `item_category` (main, side, drink, dessert) and
`item_price_usd`. The first line is always a main dish. Each line's price is its share of `order_subtotal_usd`, and
the lines of an order add up to it to the cent.

### Support tickets (`<prefix>_support_tickets`)

Tickets opened during the campaign: Poisson(0.01 + 0.02 × orders placed in the campaign + 0.25 × [a campaign
order was canceled or refunded]) per user, opened at uniform times in the campaign. A human agent handles 45% of
them. Columns: `ticket_id`, `user_id`, `ticket_opened_time`, `handled_by_human`, `record_available_time`.

### Delivery table (`<prefix>_delivery`)

`delivered`, `delivered_time`, `actual_action`, `shown`, `claimed`, `redeemed`, `cost`, `coupon_id` (delivered
coupons only), `coupon_amount_usd` (value of the assigned coupon), `coupon_redeemed_time` and `order_id` (the order
that used the coupon).

### Outcomes table (`<prefix>_outcomes`)

| Column | Meaning | Available at (after assignment) |
|---|---|---|
| `outcome` | the pipeline's primary outcome: a copy of `primary_column` (`order_and_reorder_30d`) | `primary_available_time` (37 days + 24 h) |
| `long_outcome` | the pipeline's long-window outcome: a copy of `long_column` (`ordered_31_60d`) | `long_available_time` (67 days + 24 h) |
| `ordered`, `orders` | at least one completed campaign order; completed campaign orders | 7 days + 24 h |
| `gross_value` | platform revenue before discounts − variable order cost, campaign orders | 7 days + 24 h |
| `checkout_error`, `cancel_or_refund` | checkout error; any canceled or refunded campaign order | 7 days + 24 h |
| `first_order_time` | completion time of the first campaign order | 7 days + 24 h |
| `placed_orders`, `canceled_orders`, `refunded_orders` | campaign orders placed, canceled, refunded | 7 days + 24 h |
| `revenue`, `variable_cost` | the two parts of `gross_value` | 7 days + 24 h |
| `manual_tickets` | campaign tickets handled by a human | 7 days + 24 h |
| `orders_in_28_days` | completed orders in 28 days | 28 days + 24 h |
| `reorder_7d`, `reorder_30d` | another completed order within 7 or 30 days of the first campaign order; empty when the user did not order | 37 days + 24 h (`retention_available_time`) |
| `order_and_reorder_30d` | a campaign order and a second order within 30 days, for every assigned user | 37 days + 24 h |
| `ordered_31_60d` | a completed order on days 31–60 after the campaign ends | 67 days + 24 h |
| `ordered_31_90d` | a completed order on days 31–90 after the campaign ends | 97 days + 24 h (`post_campaign_available_time`) |

The pipeline reads `outcome`, `orders`, `long_outcome`, `gross_value`, `cost`, `checkout_error`,
`cancel_or_refund` and their timestamps. Its profit, `gross_value − cost`, equals the plan's
`average_profit_per_user` per user.

## Plan index → saved data

Group the rows by `treatment_coupon` (first experiment) or `treatment_uplift` (online test) from the assignments
table, joined on `user_id`.

| Plan index | Computation |
|---|---|
| `30_day_reorder_rate` | mean of `reorder_30d` over users with `ordered` = 1 |
| `30_day_churn_rate` | 1 − `30_day_reorder_rate` |
| `coupon_redemption_rate` | mean of `redeemed` in the coupon arm |
| `order_rate` | mean of `ordered` |
| `retention_rate_7d` | mean of `reorder_7d` over users with `ordered` = 1 |
| `cancellation_rate` | sum of `canceled_orders` / sum of `placed_orders` |
| `refund_rate` | sum of `refunded_orders` / sum of `orders` |
| `manual_support_ticket_volume` | sum of `manual_tickets` (or count tickets with `handled_by_human`) |
| `average_profit_per_user` | mean of `gross_value − cost` |
| `post_campaign_order_rate_31_60d`, `_31_90d` | mean of `ordered_31_60d`, `ordered_31_90d` |

The joint outcome that [`coupon_30d_retention_top20_02`](../plan/coupon_30d_retention_top20_02.md) asks for is the
mean of `order_and_reorder_30d`, which is also the pipeline's primary outcome `outcome`.

Levels in one draw of 50,000 users with equal arms (first cohort, seed S, `--first-at 2026-02-01T05:00:00Z`):

| Index | No coupon | 5% | 15% | 25% |
|---|---|---|---|---|
| `order_rate` | 38.8% | 40.3% | 40.4% | 41.1% |
| `30_day_reorder_rate` | 59.2% | 60.8% | 60.5% | 60.8% |
| `30_day_churn_rate` | 40.8% | 39.2% | 39.5% | 39.2% |
| `retention_rate_7d` | 26.8% | 26.1% | 27.4% | 26.4% |
| `order_and_reorder_30d` (primary `outcome`) | 23.0% | 24.5% | 24.5% | 25.0% |
| `coupon_redemption_rate` | — | 10.8% | 11.2% | 11.1% |
| Coupon cost per user | $0.00 | $0.15 | $0.46 | $0.77 |
| `average_profit_per_user` | $5.88 | $5.91 | $5.63 | $5.39 |
| `cancellation_rate` / `refund_rate` | 2.0% / 2.2% | 1.8% / 2.3% | 1.9% / 2.6% | 1.9% / 2.3% |
| `post_campaign_order_rate_31_60d` | 36.9% | 38.3% | 38.0% | 38.8% |
| `post_campaign_order_rate_31_90d` | 50.9% | 52.7% | 52.3% | 52.8% |

Arm differences in one draw include sampling noise of about ±1 point. In 200,000 users the 15% and 25% coupons
raise the 30-day reorder rate among orderers by about 0.8 and 2.1 points, and the joint outcome by about 1.8 and
2.5 points. Dormant customers gain the most (about 3 and 5 points); active customers are about flat.

## Online test data

The online cohort is a fresh `snapshot("online")` drawn with the same rules as the first cohort. The pipeline
splits it into exploration 10%, long-term holdout 5%, incumbent policy 42.5% and candidate policy 42.5%. The
incumbent and candidate policies choose each user's coupon from the frozen model. Exploration users get a random
coupon with the design probabilities. `observe()` then generates the outcomes, orders and tickets with the same
model as in the first experiment.

## Refreshed snapshot and monitoring weeks

`snapshot("refresh")` keeps 90% of the online users and adds 10% new users. For kept users it moves
`active_days_7d` by −1, 0 or +1 (kept within 0–7) and records the coupons delivered before the cutoff in
`prior_delivery_count` and `days_since_delivery`. The response model does not use these two columns. The snapshot
and campaign columns are set again at the new cutoff.

Each of the six monitoring weeks draws a new `snapshot("week")` of 20,000 users. The pipeline splits it into
exploration 10%, holdout 5% and serving 85%, serves the policy, and calls `observe()`. Nothing is shifted on
purpose, so any drift alert comes from sampling noise.

## Limits of this data

- Results show whether the pipeline finds the planted effect. They say nothing about how real users respond to
  coupons.
- The response model is fixed in code. A model can only find structure the simulator contains.
- The pipeline models the joint outcome (a campaign order and a reorder within 30 days) for every assigned user.
  The 30-day reorder rate itself is defined only for customers who ordered, so it compares different customers
  across arms; report it next to the joint outcome, as the plans ask.
- The retention effect sizes are assumptions. Published experiments give their direction and show that they are
  small, but no food delivery study reports them in percentage points.
- `ordered_31_90d` matures 97 days + 24 hours after assignment, after the pipeline's final read (67 days + 24
  hours). It is in the saved tables, but no pipeline report uses it.
- The Airflow schedule adds the run date to the seed, so each weekly run draws new users. A run started from the
  command line or the web app uses the seed in `plan.yaml` and draws the same users each time.
