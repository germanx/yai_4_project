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
    assert "ai_booking_service_requests_total" in queries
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
    assert panels[1]["fieldConfig"]["defaults"]["unit"] == "s"
    assert panels[2]["fieldConfig"]["defaults"]["unit"] == "percent"
    assert panels[3]["targets"][0]["instant"] is True
    assert panels[4]["targets"][0]["instant"] is True
    assert "group_left" in panels[2]["targets"][2]["expr"]
    assert "status" in panels[2]["targets"][2]["legendFormat"]
    assert "[$__range]" in panels[4]["targets"][0]["expr"]
