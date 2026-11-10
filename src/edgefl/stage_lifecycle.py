"""One finalization attempt per stage object, with no completed-output mutation."""

from functools import wraps
from threading import Lock


def initialize(stage):
    stage._finalization_lock = Lock()
    stage._finalization_started = False


def finish_once(function):
    @wraps(function)
    def guarded(stage, *args, **kwargs):
        with stage._finalization_lock:
            if (
                stage._finalization_started
                or getattr(stage, "reused", None)
                or (stage.directory / "completion.json").exists()
            ):
                raise ValueError("Stage attempt already finalized or reused")
            # A publication failure leaves an incomplete attempt. Retrying uses
            # a new attempt rather than modifying partially finalized output.
            stage._finalization_started = True
            return function(stage, *args, **kwargs)

    return guarded
