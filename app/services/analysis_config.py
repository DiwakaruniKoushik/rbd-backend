"""Analysis-level fleet/warranty configuration (defaults + helpers)."""

DEFAULT_CONFIG = {
    "fleet": 4800,
    "warranty_years": 2.0,
    "hours_per_day": 20.0,
    "cost_per_claim": 1500.0,
}


def get_config(analysis: dict) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(analysis.get("config") or {})
    return cfg


def warranty_hours(cfg: dict) -> float:
    return float(cfg["warranty_years"]) * 365.0 * float(cfg["hours_per_day"])
