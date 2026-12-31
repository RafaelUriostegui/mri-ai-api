from google import genai

client = genai.Client()  #Lee GEMINI_API_KEY de las variables de entorno

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explica en una frase qué es una red neuronal convolucional."
)
print(response.text)