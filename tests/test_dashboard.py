import json
from pathlib import Path


def test_operations_dashboard_has_five_panels_covering_required_signals() -> None:
    dashboard_path = (
        Path(__file__).parents[1]
        / "grafana"
        / "dashboards"
        / "ai-service.json"
    )
    dashboard = json.loads(dashboard_path.read_text())
    panels = dashboard["panels"]

    assert len(panels) == 5
    panel_queries = [
        target["expr"]
        for panel in panels
        for target in panel["targets"]
    ]
    queries = "\n".join(panel_queries)
    assert "http_requests_total" in queries
    assert "ai_rate_limit_rejections_total" in queries
    assert "ai_request_latency_seconds_bucket" in queries
    assert "ai_request_max_latency_seconds" in queries
    assert 'status="4xx"' in queries
    assert 'status="5xx"' in queries
    assert 'increase(ai_rate_limit_rejections_total[$__range])' in queries
    assert "booking_service_errors_total" in queries
    assert "increase(booking_service_errors_total[$__range])" in queries
    assert "ai_llm_token_usage_total" in queries
    assert "ai_agent_tool_calls_total" in queries
    assert all(panel["title"] for panel in panels)
    assert all(
        panel["fieldConfig"]["defaults"].get("unit")
        for panel in panels
    )
    assert all(
        target["legendFormat"]
        for panel in panels
        for target in panel["targets"]
    )
    assert panels[0]["fieldConfig"]["defaults"]["unit"] == "reqps"
    assert panels[0]["targets"][0]["expr"].startswith(
        "sum by (handler) (rate(http_requests_total"
    )
    assert "rate(ai_rate_limit_rejections_total[$__rate_interval])" in (
        panels[0]["targets"][1]["expr"]
    )
    assert panels[0]["targets"][2]["instant"] is True
    assert panels[0]["targets"][2]["range"] is False
    assert panels[1]["fieldConfig"]["defaults"]["unit"] == "s"
    assert panels[2]["fieldConfig"]["defaults"]["unit"] == "percent"
    assert "histogram_quantile(0.95" in panels[1]["targets"][1]["expr"]
    assert 'handler!="/metrics"' in panels[2]["targets"][0]["expr"]
    assert 'handler!="/metrics"' in panels[2]["targets"][1]["expr"]
    assert "/ clamp_min(sum by (handler)" in panels[2]["targets"][0]["expr"]
    assert "/ clamp_min(sum by (handler)" in panels[2]["targets"][1]["expr"]
    assert panels[3]["targets"][0]["instant"] is True
    assert "sum by (model) (increase(ai_llm_token_usage_total[$__range]))" == (
        panels[3]["targets"][0]["expr"]
    )
    assert panels[4]["targets"][0]["instant"] is True
    assert "sum by (tool) (increase(ai_agent_tool_calls_total[$__range]))" == (
        panels[4]["targets"][0]["expr"]
    )
    assert panels[2]["targets"][2]["instant"] is True
    assert panels[2]["targets"][2]["range"] is False
    assert panels[0]["fieldConfig"]["overrides"][0]["properties"][0]["value"] == "short"
    assert panels[2]["fieldConfig"]["overrides"][0]["properties"][0]["value"] == "short"
    assert "[$__range]" in panels[4]["targets"][0]["expr"]
