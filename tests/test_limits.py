"""Лимит ходов агента на открытом демо-стенде: на IP (минута, час) и на стенд в сутки."""
import json
import sqlite3

from app.limits import AgentLimiter
from tests.test_api import client_for, of_type, sse  # noqa: F401  (фикстура client_for)


def test_per_ip_limit_does_not_block_other_ip():
    limiter = AgentLimiter(per_minute=2, per_hour=0, per_day=0)
    assert limiter.check("a") is None and limiter.check("a") is None
    assert limiter.check("a") == ("ip", AgentLimiter.MSG_IP)
    assert limiter.check("b") is None


def test_hour_limit():
    limiter = AgentLimiter(per_minute=0, per_hour=3, per_day=0)
    assert [limiter.check("a") for _ in range(3)] == [None] * 3
    assert limiter.check("a")[0] == "ip"


def test_daily_limit_for_whole_stand_resets_next_day():
    day = ["2026-12-01"]
    limiter = AgentLimiter(per_minute=0, per_hour=0, per_day=2, today=lambda: day[0])
    assert limiter.check("a") is None and limiter.check("b") is None
    assert limiter.check("c") == ("daily", AgentLimiter.MSG_DAILY)
    day[0] = "2026-12-02"
    assert limiter.check("c") is None


def test_denied_by_ip_does_not_spend_daily():
    limiter = AgentLimiter(per_minute=1, per_hour=0, per_day=2)
    assert limiter.check("a") is None
    assert limiter.check("a")[0] == "ip"           # отказ — не ход, суточный счётчик не растёт
    assert limiter.check("b") is None


def test_zero_disables_all_limits():
    limiter = AgentLimiter(per_minute=0, per_hour=0, per_day=0)
    assert all(limiter.check("a") is None for _ in range(100))


def test_api_returns_429_without_calling_model_and_logs_event(client_for, settings):
    client, model, app = client_for("Ответ.", agent_rate_per_minute=1)
    body = {"vehicle_id": "B418HK98", "session_id": "S-0009", "message": "Вопрос"}
    assert of_type(sse(client.post("/api/chat", json=body)), "done")
    calls = len(model.calls)

    r = client.post("/api/diagnose", json={"vehicle_id": "B418HK98", "session_id": "S-0009"})
    assert r.status_code == 429 and r.json()["detail"] == AgentLimiter.MSG_IP
    assert len(model.calls) == calls                                    # модель не вызывалась

    with sqlite3.connect(app.state.settings.db_path) as conn:
        rows = conn.execute("SELECT vehicle_id, data FROM events WHERE event_type = 'rate_limited'").fetchall()
    assert len(rows) == 1 and rows[0][0] == "B418HK98" and json.loads(rows[0][1])["scope"] == "ip"


def test_api_bad_request_does_not_spend_limit(client_for):
    client, _, _ = client_for("Ответ.", agent_rate_per_minute=1)
    assert client.post("/api/chat", json={"conversation_id": "нет-такого", "message": "?"}).status_code == 404
    body = {"vehicle_id": "B418HK98", "session_id": "S-0009", "message": "Вопрос"}
    assert client.post("/api/chat", json=body).status_code == 200
