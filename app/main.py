from fastapi import FastAPI, UploadFile, HTTPException
from PIL import UnidentifiedImageError
from app.model import predict
from app.preprocessing import preprocess_image

app = FastAPI()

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