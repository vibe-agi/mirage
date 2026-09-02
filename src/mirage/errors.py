"""Domain errors surfaced through the Mirage interface."""


class MirageError(ValueError):
    """Raised when experiment inputs violate a declared invariant."""
