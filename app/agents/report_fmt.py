"""Report · number formats and labels shared by every stage report (moved from app/ui/stages.py)."""

from __future__ import annotations

FEATURES = {
    "account_days": "Days since the account was created",
    "lifetime_orders": "Completed restaurant orders since sign-up",
    "order_recency_days": "Days since the last completed order (91 = none in 90 days)",
    "orders_7d": "Completed orders in the 7 days before the cutoff",
    "orders_28d": "Completed orders in the 28 days before the cutoff (also the CUPED covariate)",
    "subtotal_median_90d": "Median food subtotal of orders in the last 90 days, US$",
    "threshold_hit_share": "Share of past orders that reached the user's threshold",
    "active_days_7d": "Days with an app session in the last 7 days",
    "coupon_order_share_28d": "Share of last-28-day orders that used a coupon",
    "member": "Paid membership at the cutoff (1 = yes)",
}
MODEL_LABELS = {"constant": "Constant effect", "cluster": "k-means segment uplift", "s_learner": "S-Learner",
                "t_learner": "T-Learner", "x_learner": "X-Learner", "uplift_tree": "Uplift tree (honest)",
                "causal_forest": "Causal forest", "h2o_uplift_forest": "H2O uplift random forest",
                "risk": "Risk ranking (incumbent)"}


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def pct(value, digits=1) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def pp(value, digits=2) -> str:
    return "—" if value is None else f"{value * 100:+.{digits}f} pp"


def ci(stat: dict | None, scale: float = 100, digits: int = 2, unit: str = "pp") -> str:
    if not stat:
        return "Pending"
    point = stat.get("effect", stat.get("estimate"))
    return f"{point * scale:+.{digits}f} [{stat['lower'] * scale:+.{digits}f}, {stat['upper'] * scale:+.{digits}f}] {unit}".strip()


def money(value, digits=2) -> str:
    return "—" if value is None else f"${value:,.{digits}f}"


def check(ok: bool) -> str:
    return "✓ Pass" if ok else "× Fail"


def num(value, digits: int = 2) -> str:
    """A plain number cell, as the web tables showed raw values: integers whole, floats to `digits`."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else f"{value:.{digits}f}"
    return str(value)


def when(text: str | None) -> str:
    return text[:16].replace("T", " ") if text else "—"
