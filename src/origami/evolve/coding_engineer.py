"""The original coding interface shares the domain-independent Evolve session."""

from .task_session import Draft, TaskSession

__all__ = ["CodingEngineer", "Draft"]


class CodingEngineer(TaskSession):
    """A verified session for inert program text. The host owns isolation and testing."""
