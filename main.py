import os
import logging
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("framify-agent")

api = FastAPI(title="framify-agent")

_scout_started = False
def _start_scout():
    global _scout_started
    if _scout_started:
        return
    _scout_started = True
    try:
        from gig_scout import start_background_loop
        start_background_loop(30)
    except Exception as e:
        logger.error("Failed to start gig scout: %s", e)

_start_scout()

@api.get("/")
def index():
    return {"status": "GREEN", "agent": "Chintu", "repository": "abhinabgohain60-ops/framify-agent."}

@api.get("/health")
def health():
    return {"status": "healthy", "service": "framify-agent-gateway"}

@api.get("/scout")
def scout(test: bool = False):
    try:
        from gig_scout import run_scout_once
        result = run_scout_once(test=test)
        return result
    except Exception as e:
        logger.error("Scout endpoint error: %s", e)
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("main:api", host="0.0.0.0", port=port)
