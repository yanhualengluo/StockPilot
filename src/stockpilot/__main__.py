"""Start the local workbench and let its embedded databases shut down on exit."""

import os
import signal

import uvicorn

if __name__ == "__main__":
    # Uvicorn re-raises the stop signal after shutdown. Let Python run the database exit hooks.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    from . import db

    try:
        uvicorn.run("stockpilot.api:app", host="127.0.0.1", port=int(os.getenv("PORT", "8098")), workers=1)
    finally:
        # RedisLite counts pooled connections as other clients during shutdown.
        if db.cache.cache_info().currsize:
            db.cache().connection_pool.disconnect()
