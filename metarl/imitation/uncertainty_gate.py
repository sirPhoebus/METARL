class UncertaintyGate:
    """Requests teacher help when uncertainty is high (stub)."""
    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold

    def needs_teacher(self, uncertainty: float) -> bool:
        return uncertainty >= self.threshold
