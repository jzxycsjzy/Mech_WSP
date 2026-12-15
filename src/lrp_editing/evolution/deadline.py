"""Shared expiry that excludes separately measured LRP work and queue time."""
import math


class MutableDeadline:
    def __init__(self, expires_at):
        self.expires_at=float(expires_at)

    def extend(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Attribution overhead must be finite and nonnegative')
        self.expires_at+=seconds

    def __iadd__(self, seconds):
        self.extend(seconds)
        return self

    def __sub__(self, value):
        return self.expires_at-value

    def __le__(self, value):
        return self.expires_at<=value

    def __gt__(self, value):
        return self.expires_at>value
