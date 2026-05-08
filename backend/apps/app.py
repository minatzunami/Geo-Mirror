"""FastAPI application entrypoint for the geo-mirror service.

Run with:
    uvicorn app:app --reload --port 8000
from this directory.
"""

import logging
import os
import uvicorn
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header, HTTPException, status

from api.service import service_lifespan, geo_mirror_router

from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    async with service_lifespan():
        yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Geo-Mirror API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-IoU",
            "X-SAM-Score",
            "X-Shapefile-Area-m2",
            "X-SAM-Area-m2",
            "X-Bounds",
            "X-Latitude",
            "X-Longitude",
            "X-Report-Filename",
            "Content-Disposition",
        ],
    )   
    
    app.include_router(geo_mirror_router)
    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
