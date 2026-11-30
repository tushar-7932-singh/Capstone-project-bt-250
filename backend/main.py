
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from io import BytesIO
from pathlib import Path

from backend.retrieval import retrieve_similar_images, predict_category


ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Hydroponics CBIR API",
    description="Content-Based Image Retrieval for nutrient deficiency diagnosis",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/reference", StaticFiles(directory=str(ROOT / "data" / "reference")), name="reference")


@app.get("/")
def home():
    return {"message": "Hydroponics CBIR API is running"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    results = retrieve_similar_images(image)
    prediction = predict_category(results)

    formatted_results = []

    for item in results:
        relative_path = Path(str(item["path"]).replace("\\", "/")).resolve().relative_to((ROOT / "data" / "reference").resolve())

        formatted_results.append({
            "path": str(relative_path).replace("\\", "/"),
            "label": item["label"],
            "similarity": item["similarity"]
        })

    return {
        "prediction": prediction,
        "results": formatted_results
    }
