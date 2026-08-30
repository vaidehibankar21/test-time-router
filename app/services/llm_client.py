from google import genai
from app.core.config import settings


client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)

def call_gemini(query: str, model_name: str) -> str:
    if 'flash' in model_name.lower():
        model = genai.GenerativeModel('gemini-2.5-flash')

    else:
        model = genai.GenerativeModel('gemini-2.5-.pro')


    response = model.generate_content(query)
    return response.text