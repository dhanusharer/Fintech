"""
run_server.py
Entrypoint to run the MULE-X FastAPI server using Uvicorn.
"""
import sys
from pathlib import Path
import uvicorn

# Ensure project root is on Python path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.core.config import settings
from src.core.logging import logger

if __name__ == "__main__":
    logger.info(f"Starting {settings.app_name} on http://{settings.host}:{settings.port}")
    logger.info(f"Interactive API Documentation: http://{settings.host}:{settings.port}/docs")
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info"
    )
