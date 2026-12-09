"""
Cooperative 5G-Radar Sensing Intelligence Platform - App Entrypoint
Re-exports the application from main.py for uvicorn app:app compatibility.
"""

from main import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
