from fastapi import FastAPI, UploadFile, HTTPException
from PIL import UnidentifiedImageError
from app.model import predict
from app.preprocessing import preprocess_image
from fastapi.responses import RedirectResponse
from app.explainer import explain, DISCLAIMER

app = FastAPI(
    title="MRI AI API",
    description="Classifies brain MRI slices as Alzheimer's (AD) or healthy control (HC) Educational project, not a clinical tool.",
    version="1.1.0",
)

async def leer_y_predecir(archivo: UploadFile) -> dict:
    """Lee el archivo, lo valida, lo preprocesa y devuelve la predicción. Lanza 400 si la entrada no sirve."""
    contenido = await archivo.read()
    if len(contenido) == 0:
        raise HTTPException(status_code=400, detail="El archivo está vacío. Envía una imagen PNG o JPG.")
    try:
        x = preprocess_image(contenido)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Archivo en formato incorrecto. Envía una imagen PNG o JPG.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return predict(x)


@app.get("/")
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predicting(archivo: UploadFile):
    return await leer_y_predecir(archivo)


@app.post("/explain")
async def explaining(archivo: UploadFile):
    resultado = await leer_y_predecir(archivo)
    try:
        explicacion = explain(resultado)
    except Exception:
        raise HTTPException(status_code=503, detail="El servicio de explicación no está disponible en este momento. Intenta más tarde.")
    return {**resultado, "explanation": explicacion, "disclaimer": DISCLAIMER}