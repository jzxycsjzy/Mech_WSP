"""Bound resident graph work while preserving an existing process lifetime alarm."""

import signal
import threading
import time
from contextlib import contextmanager


@contextmanager
def resident_graph_deadline(seconds):
    started = time.monotonic()
    if seconds <= 0:
        raise ValueError("Resident attribution timeout must be positive")
    supported = (
        hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    )
    if not supported:
        raise RuntimeError("Resident attribution requires a main-thread POSIX timeout")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_delay, previous_interval = signal.getitimer(signal.ITIMER_REAL)
    # An earlier process alarm already supplies the stricter bound. Leave it untouched.
    owns_alarm = not previous_delay or seconds < previous_delay

    def expired(_signum, _frame):
        raise TimeoutError("Resident attribution graph deadline exceeded")

    if owns_alarm:
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
        if time.monotonic() - started >= seconds:
            raise TimeoutError("Resident attribution graph deadline exceeded")
    finally:
        if owns_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            if previous_delay:
                # Preserve the old absolute deadline, including an already-due alarm.
                remaining = max(0.000001, previous_delay - (time.monotonic() - started))
                signal.setitimer(signal.ITIMER_REAL, remaining, previous_interval)
