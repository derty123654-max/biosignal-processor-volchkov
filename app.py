"""HTTP API for the ECG processor."""

import csv
import math
from pathlib import PurePath

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from config import (
    ALLOWED_EXTENSIONS, DEFAULT_FS, HIGH_CUTOFF_HZ, HOST, MAX_FS,
    MAX_MULTIPART_OVERHEAD_BYTES, MAX_SAMPLES, MAX_UPLOAD_BYTES, PORT,
)
from signal_processor import process_biosignal


class ECGFeatures(BaseModel):
    sdnn_ms: float | None
    rmssd_ms: float | None
    r_peak_count: int
    rr_interval_count: int
    mean_amplitude: float
    std_amplitude: float


class AnalysisResponse(BaseModel):
    status: str
    fs: float
    raw_signal: list[float]
    filtered_signal: list[float]
    detected_events: list[float]
    calculated_features: ECGFeatures


app = FastAPI(
    title="ECG Signal Processor",
    description="ECG band-pass filtering, R-peak detection and RR variability. Variant 2.",
    version="1.0.0",
)


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"status": "error", "detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"status": "error", "detail": jsonable_encoder(exc.errors())})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "success"}


@app.middleware("http")
async def limit_upload(request: Request, call_next):
    length = request.headers.get("content-length")
    if request.url.path == "/analyze" and length is not None:
        try:
            size = int(length)
        except ValueError:
            return JSONResponse(status_code=400, content={"status": "error", "detail": "Invalid Content-Length"})
        if size > MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD_BYTES:
            return JSONResponse(status_code=413, content={"status": "error", "detail": "Request is too large"})
    return await call_next(request)


def parse_signal(filename: str, contents: bytes, column: int, header: bool) -> list[float]:
    if column < 0:
        raise ValueError("Column index must be non-negative")
    if PurePath(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Only .txt and .csv files are supported")
    try:
        lines = [line.strip() for line in contents.decode("utf-8-sig").splitlines() if line.strip()]
    except UnicodeDecodeError as exc:
        raise ValueError("File must be UTF-8 encoded") from exc
    if not lines:
        raise ValueError("File does not contain signal samples")
    first = lines[0]
    delimiter = next((sep for sep in (";", "\t", ",") if sep in first), None)
    rows = csv.reader(lines, delimiter=delimiter, strict=True) if delimiter else (line.split() for line in lines)
    data = []
    width = None
    try:
        for line_no, row in enumerate(rows, start=1):
            if width is None:
                width = len(row)
            if len(row) != width or column >= len(row):
                raise ValueError(f"Invalid column count on data row {line_no}")
            if header and line_no == 1:
                continue
            sample = float(row[column].strip())
            if not math.isfinite(sample):
                raise ValueError(f"Non-finite sample on data row {line_no}")
            data.append(sample)
            if len(data) > MAX_SAMPLES:
                raise ValueError(f"Maximum number of samples: {MAX_SAMPLES}")
    except csv.Error as exc:
        raise ValueError("Malformed CSV file") from exc
    if not data:
        raise ValueError("File does not contain signal samples")
    return data


@app.post(
    "/analyze", response_model=AnalysisResponse, summary="Analyze an uploaded ECG file",
)
async def analyze_signal(
    file: UploadFile = File(..., description="TXT or CSV signal samples"),
    fs: float = Query(DEFAULT_FS, gt=2 * HIGH_CUTOFF_HZ, le=MAX_FS, description="Sampling frequency, Hz"),
    column: int = Query(0, ge=0, description="Zero-based signal column"),
    header: bool = Query(False, description="Skip the first row as a header"),
) -> dict:
    filename = file.filename or ""
    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is too large")
    try:
        raw = await run_in_threadpool(parse_signal, filename, contents, column, header)
        result = await run_in_threadpool(process_biosignal, raw, fs)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"status": "success", "fs": fs, **result}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
