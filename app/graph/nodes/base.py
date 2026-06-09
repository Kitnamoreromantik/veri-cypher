from functools import wraps
from utils.logger import log_banner


def node(name: str):
    def decorator(fn):
        @wraps(fn)
        async def wrapper(*args, **kwargs):
            log_banner(f"NODE: {name}", fill="-", width=40)
            return await fn(*args, **kwargs)

        return wrapper

    return decorator
