import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import router

app = FastAPI(title="AutoValue API", description="Used-car valuation and market intelligence API.")

origins = [
    "http://localhost:3000",
    "http://localhost:5173",
    "https://autovalue-steel.vercel.app",
]
origins += [
    o.strip().rstrip("/")
    for o in os.environ.get("FRONTEND_ORIGINS", "").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
