"""Monotonic deadlines and request backoff within the active research budget."""
from email.utils import parsedate_to_datetime
from contextvars import copy_context
import math
import queue
import threading
import time

from ..model import ModelError


def retry_delay(error, consecutive_failures):
    """Exponential backoff; a valid Retry-After is a minimum, never shortened."""
    delay = float(2 ** (consecutive_failures - 1))
    value = error.rate_limit_headers.get('retry-after')
    if value is not None:
        try:
            seconds = float(value)
        except (ValueError, TypeError):
            try:
                parsed = parsedate_to_datetime(value)
                seconds = parsed.timestamp() - time.time() if parsed.tzinfo else 0
            except (ValueError, TypeError, OverflowError):
                seconds = 0
        if math.isfinite(seconds) and seconds >= 0:
            delay = max(delay, seconds)
    return delay


class Deadline:
    def __init__(self, seconds, cleanup_seconds):
        self.started = time.monotonic()
        self.end = self.started + seconds
        self.reserve = cleanup_seconds

    def remaining(self, *, cleanup=False):
        value = self.end - time.monotonic() - (0 if cleanup else self.reserve)
        if value <= 0:
            raise TimeoutError('research case deadline exhausted')
        return value


class DeadlineModel:
    """One in-flight request; an outer deadline permanently stops this wrapper.

    The daemon thread cannot execute tools. HTTP timeout is also reduced, but the
    outer deadline protects against slow streaming and custom model transports.
    Completed transport failures may be retried by the child Agent; a still-running
    request after an outer deadline must never overlap a replacement request.
    """
    def __init__(self, model, deadline):
        self.wrapped, self.deadline = model, deadline
        self.name, self.config, self.timeout = model.name, model.config, model.timeout
        self.last_usage = None
        self.last_response_metadata = None
        self.failed = False

    def complete(self, history, tools=None):
        if self.failed:
            raise ModelError('deadline model stopped after ambiguous request')
        remaining = self.deadline.remaining()
        original_timeout = self.wrapped.timeout
        self.wrapped.timeout = min(self.timeout, remaining)
        result = queue.Queue(maxsize=1)
        def request():
            try:
                result.put((True, self.wrapped.complete(history, tools=tools)))
            except BaseException as exc:
                result.put((False, exc))
        threading.Thread(target=copy_context().run, args=(request,), daemon=True, name='ama-research-model').start()
        self.last_usage = None
        self.last_response_metadata = None
        try:
            ok, value = result.get(timeout=remaining)
        except queue.Empty:
            self.failed = True
            self.last_response_metadata = {'ambiguous_timeout': True, 'usage_unknown': True}
            raise ModelError('case deadline during model request; no replay') from None
        self.wrapped.timeout = original_timeout
        self.last_usage = getattr(self.wrapped, 'last_usage', None)
        self.last_response_metadata = getattr(self.wrapped, 'last_response_metadata', None)
        if not ok:
            raise value
        return value
