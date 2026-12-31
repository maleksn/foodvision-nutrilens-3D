"""Optional per-request observer used by the local viewer."""
from contextvars import ContextVar

observer = ContextVar("observer", default=None)


def emit(event, *args):
    callback = observer.get()
    if callback is not None:
        callback(event, *args)
