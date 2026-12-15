"""TwinSieve REST API package (FastAPI + PyTorch Tier-1/Tier-2 Selection Service)."""

from adaptive_selector.api.server import app, create_app

__all__ = ["app", "create_app"]
