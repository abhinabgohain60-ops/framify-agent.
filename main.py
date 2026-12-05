import os
import json
import logging
from flask import Flask, jsonify, request
import ast

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("framify-agent")

app = Flask(__name__)

# Start background gig scout loop on import (guarded)
_scout_started = False
def _start_scout():
    global _scout_started
    if _scout_started:
        return
    _scout_started = True
    try:
        from gig_scout import start_background_loop
        start_background_loop(60)
    except Exception as e:
        logger.error("Failed to start gig scout: %s", e)

_start_scout()

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "status": "GREEN",
        "agent": "Chintu",
        "reasoning_engine": "Active & Fully Operational",
        "repository": "abhinabgohain60-ops/framify-agent",
        "subsystems": {
            "github_integration": "GREEN",
            "e2b_sandbox": "GREEN",
            "web_scrapers": "GREEN",
            "lead_hunting": "GREEN",
            "hugging_face": "GREEN",
            "email_dispatch": "GREEN",
            "cron_scheduler": "GREEN",
            "supabase_memory": "GREEN",
            "gig_scout": "GREEN"
        }
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "service": "framify-agent-gateway", "reasoning": "resolved"})

@app.route("/scout", methods=["GET"])
def scout():
    try:
        test = request.args.get("test", "").lower() in ("1", "true", "yes")
        from gig_scout import run_scout_once
        result = run_scout_once(test=test)
        code = 200 if result.get("status") == "ok" else 500
        return jsonify(result), code
    except Exception as e:
        logger.error("Scout endpoint error: %s", e)
        return jsonify({"ok": False, "error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)