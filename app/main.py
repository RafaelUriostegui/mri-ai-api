from fastapi import FastAPI, UploadFile, HTTPException
from PIL import UnidentifiedImageError
from app.model import predict
from app.preprocessing import preprocess_image
from fastapi.responses import RedirectResponse

app = FastAPI(
    title="MRI AI API",
    description="Classifies brain MRI slices as Alzheimer's (AD) or healthy control (HC) Educational project, not a clinical tool.",
    version="1.0.0",
)

@app.get("/")
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predicting(archivo: UploadFile):
    contenido = await archivo.read()
    if len(contenido) == 0:
        raise HTTPException(status_code=400, detail="El archivo está vacío. Envía una imagen PNG o JPG.")
    try:
        x = preprocess_image(contenido)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Archivo en formato incorrecto. Envía una imagen PNG o JPG.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    resultado = predict(x)
    return resultado