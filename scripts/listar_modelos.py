from google import genai

client = genai.Client()  #Lee GEMINI_API_KEY de las variables de entorno

for modelo in client.models.list():
    if "generateContent" in (modelo.supported_actions or []):
        print(modelo.name)