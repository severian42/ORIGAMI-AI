"""Resource limits that can be converted into a structured abstention."""


class TokenBudgetExceeded(ValueError):
    """The requested presentation cannot fit within the available tokens."""
