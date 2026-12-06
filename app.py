from fastapi import FastAPI

app = FastAPI(title="ECG Signal Processor", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "success"}
