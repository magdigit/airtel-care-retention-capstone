from collections import deque


BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    """Return the first applicable input-guard decision."""

    if not text.strip():
        return "empty"

    if len(text) > 300:
        return "too_long"

    lowered = text.lower()

    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"

    if any(
        len(match) >= 8
        for match in _repeated_character_runs(text)
    ):
        return "repeated_chars"

    return "allow"


def _repeated_character_runs(text):
    """Yield consecutive runs of the same character."""

    if not text:
        return

    current = text[0]
    count = 1

    for char in text[1:]:
        if char == current:
            count += 1
        else:
            if count >= 8:
                yield current * count
            current = char
            count = 1

    if count >= 8:
        yield current * count


class RateLimiter:
    """Allow at most max_calls within the rolling time window."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self, timestamp):
        # Keep only allowed calls in the interval (t - window, t].
        cutoff = timestamp - self.window_seconds

        while self.timestamps and self.timestamps[0] <= cutoff:
            self.timestamps.popleft()

        if len(self.timestamps) >= self.max_calls:
            return False

        self.timestamps.append(timestamp)
        return True