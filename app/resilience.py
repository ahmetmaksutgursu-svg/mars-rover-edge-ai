from __future__ import annotations

import threading
import time

from . import config


class EdgeAnalysisError(Exception):
    pass


class CircuitBreakerOpenError(EdgeAnalysisError):
    pass


class CircuitBreaker:

    def __init__(
        self,
        failure_threshold: int = config.CIRCUIT_BREAKER_FAIL_THRESHOLD,
        reset_timeout: float = config.CIRCUIT_BREAKER_RESET_TIMEOUT_SEC,
    ):
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.failure_count = 0
        self.state = "CLOSED"
        self.last_state_change = time.time()
        self._lock = threading.Lock()

    def can_execute(self) -> bool:
        with self._lock:
            now = time.time()
            if self.state == "OPEN":
                if now - self.last_state_change >= self.reset_timeout:
                    self.state = "HALF_OPEN"
                    self.last_state_change = now
                    return True
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self.failure_count = 0
            self.state = "CLOSED"
            self.last_state_change = time.time()

    def record_failure(self) -> None:
        with self._lock:
            self.failure_count += 1
            if self.state == "HALF_OPEN" or self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                self.last_state_change = time.time()
