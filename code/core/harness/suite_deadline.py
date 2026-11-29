"""Cancellation signal shared by the suite timer and process launchers."""


class SuiteDeadlineExceeded(BaseException):
    """Stop a benchmark suite without entering per-target error handling."""

    def __init__(self, seconds: int) -> None:
        self.seconds = seconds
        super().__init__(f"Benchmark suite exceeded timeout of {seconds} seconds")


class SuiteDeadlineAlarm:
    def __init__(self, seconds: int) -> None:
        self.seconds = seconds

    def __call__(self, _signum, _frame) -> None:
        raise SuiteDeadlineExceeded(self.seconds)
