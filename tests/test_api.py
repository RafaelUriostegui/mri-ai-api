import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

# Un solo cliente para todos los tests. Al importar app.main se importa app.model,
# así que el modelo se carga una vez para toda la sesión de pruebas.
client = TestClient(app)


def subir(nombre: str, contenido: bytes, tipo: str):
    """Atajo para hacer POST /predict con un archivo, sin repetir el mismo bloque en cada test."""
    return client.post("/predict", files={"archivo": (nombre, contenido, tipo)})


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_mri_valida():
    contenido = Path("samples/hc_1_orig2.png").read_bytes()
    response = subir("hc_1_orig2.png", contenido, "image/png")

    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "HC"
    # Regresión: el valor conocido, con tolerancia por el redondeo de float32
    assert data["probabilities"]["HC"] == pytest.approx(0.746, abs=1e-3)
    # Propiedad que se cumple para cualquier imagen: softmax suma 1
    assert sum(data["probabilities"].values()) == pytest.approx(1.0)


def test_predict_archivo_vacio():
    response = subir("vacio.png", b"", "image/png")
    assert response.status_code == 400
    assert "detail" in response.json()


def test_predict_no_es_imagen():
    response = subir("notas.txt", b"esto no es una imagen", "text/plain")
    assert response.status_code == 400
    assert "detail" in response.json()


def test_predict_imagen_a_color():
    # Imagen azul de 10x10 fabricada en memoria: R=0, G=0, B=255, canales distintos
    img = Image.new("RGB", (10, 10), color=(0, 0, 255))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")

    response = subir("azul.png", buffer.getvalue(), "image/png")
    assert response.status_code == 400
    assert "detail" in response.json()

def test_root_redirige_a_docs():
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"