from fastapi import APIRouter, HTTPException, Query
from typing import Any

from pydantic import BaseModel, Field

from app import processor

router = APIRouter(prefix="/api", tags=["regresi-harga-mobil"])


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        description="Gunakan GET /api/model-info untuk nama fitur dan pilihan kategorinya.",
    )


class SimulationRequest(BaseModel):
    manufacturer: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    year: int = Field(..., ge=1995, le=2026, description="Tahun produksi kendaraan.")
    odometer: int = Field(..., ge=0, le=300_000, description="Jarak tempuh dalam mil.")
    condition: str
    cylinders: str
    fuel: str
    title_status: str
    transmission: str
    drive: str
    type: str
    paint_color: str
    seller_type: str
    image_count: int = Field(10, ge=0)
    delivery_available: int = Field(0, ge=0, le=1)
    odometer_broken: int = Field(0, ge=0, le=1)
    odometer_rolled_over: int = Field(0, ge=0, le=1)
    title: str = Field("", description="Judul iklan kendaraan (opsional, untuk TF-IDF regresi v2).")


@router.get("/health", summary="Status layanan dan model")
def health() -> dict[str, Any]:
    try:
        info = processor.get_model_info()
        return {
            "status": "ready",
            "regression_model": info.get("model_name"),
            "classification_model": info["classification"]["model_name"] if info.get("classification") else None,
        }
    except processor.ModelNotAvailableError as error:
        return {"status": "model_not_available", "detail": str(error)}


@router.get("/metadata", summary="Pilihan formulir dan filter")
def metadata() -> dict[str, Any]:
    try:
        return processor.get_metadata()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/simulate", summary="Simulasi valuasi kendaraan")
def simulate(request: SimulationRequest) -> dict[str, Any]:
    try:
        return processor.simulate(request.model_dump() if hasattr(request, "model_dump") else request.dict())
    except processor.ModelNotAvailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/market-overview", summary="Ringkasan statistik pasar")
def market_overview(
    manufacturer: str | None = None,
    state: str | None = None,
    min_year: int | None = Query(None, ge=1990, le=2026),
    max_year: int | None = Query(None, ge=1990, le=2026),
    body_type: str | None = None,
) -> dict[str, Any]:
    if min_year is not None and max_year is not None and min_year > max_year:
        raise HTTPException(status_code=422, detail="min_year harus <= max_year.")
    try:
        return processor.get_market_overview(manufacturer, state, min_year, max_year, body_type)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.get("/model-info", summary="Informasi model")
def model_info() -> dict[str, Any]:
    try:
        return processor.get_model_info()
    except processor.ModelNotAvailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/predict", summary="Prediksi harga untuk kompatibilitas")
def predict(request: PredictionRequest):
    try:
        return processor.predict(request.features)
    except processor.ModelNotAvailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
