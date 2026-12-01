"""Лимит запросов к агенту на открытом демо-стенде (после хакатона стенд без пароля).

Каждый ход агента — вызов LLM, то есть деньги. Ограничиваем:
- на один IP: не больше N ходов в минуту и M в час (скользящее окно, RateLimiter);
- на весь стенд: не больше K ходов в сутки (сутки — по UTC).
0 в любом лимите — лимит выключен. Счётчики в памяти процесса: перезапуск их обнуляет,
для демо этого достаточно. Модель здесь не нужна, на правила продукта лимит не влияет.
"""
import threading
from datetime import datetime, timezone
from typing import Callable

from app.retrieval.pages import RateLimiter


class AgentLimiter:
    MSG_IP = "Демо-стенд: слишком много запросов — подождите минуту и повторите"
    MSG_DAILY = "Демо-стенд: дневной лимит запросов к агенту исчерпан — попробуйте завтра"

    def __init__(self, per_minute: int, per_hour: int, per_day: int,
                 today: Callable[[], str] = lambda: datetime.now(timezone.utc).date().isoformat()):
        self._minute = RateLimiter(per_minute, 60.0) if per_minute > 0 else None
        self._hour = RateLimiter(per_hour, 3600.0) if per_hour > 0 else None
        self._per_day = per_day
        self._today = today
        self._day = ""
        self._count = 0
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[str, str] | None:
        """None — ход разрешён и учтён; иначе (scope, сообщение механику)."""
        with self._lock:
            day = self._today()
            if day != self._day:
                self._day, self._count = day, 0
            if self._per_day > 0 and self._count >= self._per_day:
                return "daily", self.MSG_DAILY
            # минутное окно проверяем первым: отказ по нему не тратит часовой лимит
            for limiter in (self._minute, self._hour):
                if limiter is not None and not limiter.allow(client_key):
                    return "ip", self.MSG_IP
            self._count += 1
            return None
