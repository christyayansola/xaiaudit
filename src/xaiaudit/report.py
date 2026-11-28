"""Self-contained HTML report (no external files or scripts)."""
from __future__ import annotations

from html import escape

STATUS = {"good": ("Good", "good"), "caution": ("Caution", "caution"), "poor": ("Poor", "poor"),
          "fail": ("Fail", "poor"), "skipped": ("Skipped", "skipped")}

CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--card:#f6f8fa;--good:#1a7f37;--caution:#9a6700;
--poor:#cf222e;--skipped:#59636e;--shap:#4c72b0;--lime:#dd8452}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#3d444d;--card:#151b23;
--good:#3fb950;--caution:#d29922;--poor:#f85149;--skipped:#9198a1}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0}
main{max-width:960px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 8px}.muted{color:var(--muted)}
.cards{display:grid;gap:12px;margin-top:16px}
.card{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--c);border-radius:8px;padding:12px 16px}
.card h3{font-size:15px;margin:0 0 4px;display:flex;justify-content:space-between;gap:12px}
.badge{font-size:12px;font-weight:600;color:var(--c);white-space:nowrap}
.good{--c:var(--good)}.caution{--c:var(--caution)}.poor{--c:var(--poor)}.skipped{--c:var(--skipped)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}
th{color:var(--muted);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:8px;border-radius:4px;display:inline-block;vertical-align:middle}
.wrap{overflow-x:auto}ul{padding-left:20px}
"""


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}"
    if isinstance(v, dict):
        return ", ".join(f"{escape(str(k))}: {_fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    return escape(str(v))


def render_html(report, title: str) -> str:
    cards = []
    for f in report.findings:
        label, cls = STATUS.get(f.status, (f.status, "skipped"))
        details = "".join(f"<li><span class='muted'>{escape(k.replace('_', ' '))}:</span> {_fmt(v)}</li>"
                          for k, v in f.details.items())
        cards.append(f"<div class='card {cls}'><h3>{escape(f.check)}<span class='badge'>{label}</span></h3>"
                     f"<div>{escape(f.headline)}</div>{f'<ul class=muted>{details}</ul>' if details else ''}</div>")

    gi = report.global_importance
    smax, lmax = gi.shap_importance.max() or 1, gi.lime_importance.max() or 1
    rows = "".join(
        f"<tr><td>{escape(str(r.feature))}</td>"
        f"<td class='num'>{int(r.shap_rank)} <span class='muted'>({r.shap_rank_lo:.0f}–{r.shap_rank_hi:.0f})</span></td>"
        f"<td><span class='bar' style='background:var(--shap);width:{120 * r.shap_importance / smax:.0f}px'></span> "
        f"{r.shap_importance:.4f}</td>"
        f"<td class='num'>{int(r.lime_rank)} <span class='muted'>({r.lime_rank_lo:.0f}–{r.lime_rank_hi:.0f})</span></td>"
        f"<td><span class='bar' style='background:var(--lime);width:{120 * r.lime_importance / lmax:.0f}px'></span> "
        f"{r.lime_importance:.4f}</td></tr>"
        for r in gi.itertuples())
    notes = "".join(f"<li>{escape(n)}</li>" for n in report.notes)
    c = report.config
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>{CSS}</style></head><body><main>
<h1>{escape(title)}</h1>
<div class="muted">{report.metrics['n_explained']} instances · {report.metrics['n_features']} features ·
SHAP (interventional TreeSHAP, {c.background_sets} background sets) vs LIME ({c.lime_seeds} seeds) · xaiaudit 0.1.0</div>
<p>Each check is reported separately; there is no single reliability score. "Good", "Caution" and "Poor" use the
thresholds documented in the package README and set in <code>AuditConfig</code>.</p>
<div class="cards">{''.join(cards)}</div>
<h2>Global feature importance</h2>
<p class="muted">Mean absolute attribution; rank intervals from {c.n_bootstrap} bootstrap resamples of the explained instances.</p>
<div class="wrap"><table><thead><tr><th>Feature</th><th>SHAP rank</th><th>SHAP importance</th><th>LIME rank</th>
<th>LIME importance</th></tr></thead><tbody>{rows}</tbody></table></div>
{f'<h2>Notes</h2><ul>{notes}</ul>' if notes else ''}
</main></body></html>"""
