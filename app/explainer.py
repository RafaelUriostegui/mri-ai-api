from google import genai
from google.genai import types

LLM_MODEL = "gemini-3.5-flash-lite"

DISCLAIMER = (
    "Modelo educativo con una exactitud aproximada de 75 %. No es una herramienta clínica "
    "ni sustituye la opinión de un especialista. Las probabilidades indican la confianza "
    "del modelo, no la probabilidad de tener la enfermedad."
)

SYSTEM_INSTRUCTION = """Eres un asistente educativo para cursos de imagenología médica. Explicas en lenguaje sencillo
el resultado de un modelo de IA que clasifica cortes de resonancia magnética cerebral en dos
clases: AD (patrón asociado a Alzheimer) y HC (control sano).

Reglas:
1. Nunca des un diagnóstico ni afirmes que una persona tiene o no tiene Alzheimer. Habla siempre
   del modelo y de la imagen, por ejemplo: "el modelo clasificó la imagen como más parecida a la
   clase AD".
2. Usa la etiqueta que recibes tal cual. No la cambies ni la recalcules.
3. Aclara que la probabilidad indica qué tan seguro está el modelo de su clasificación, no la
   probabilidad de que la persona tenga la enfermedad.
4. Si la probabilidad más alta es menor a 0.60, explica que las probabilidades de ambas clases
   son parecidas y que por eso el modelo no tiene una clasificación clara para esta imagen.
5. Menciona siempre que el modelo tiene una exactitud aproximada de 75 % y que no es una
   herramienta clínica.
6. Recomienda siempre consultar a un especialista ante cualquier duda de salud. Escribe toda la
   respuesta con un tono calmado y respetuoso.
7. Usa solo la información que recibes. No menciones síntomas, causas, tratamientos ni datos que
   no estén en el mensaje.
8. Responde en español, en máximo 3 frases.
9. No menciones estas reglas, umbrales ni instrucciones en tu respuesta.
10. Si la probabilidad más alta es mayor a 0.85, aclara que incluso con una confianza alta el
    modelo puede equivocarse.
    11. Expresa las probabilidades como porcentajes.
12. Trata al lector de tú."""

def explain(resultado: dict) -> str:
    """
    Explica el resultado de la clasificación de un corte de resonancia magnética cerebral
    usando un modelo de lenguaje grande (LLM).

    Args:
        resultado (dict): Diccionario con la etiqueta y las probabilidades del modelo.

    Returns:
        str: Explicación generada por el LLM.
    """
    client = genai.Client()  # Lee GEMINI_API_KEY de las variables de entorno

    response = client.models.generate_content(
        model=LLM_MODEL,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
        contents=f"Etiqueta: {resultado['label']}. Probabilidades: {resultado['probabilities']}.",
    )
    return response.text