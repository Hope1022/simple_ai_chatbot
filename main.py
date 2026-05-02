from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

client = InferenceClient(api_key=os.getenv("HF_TOKEN"))

class Message(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/chat")
def chat(message: Message):
    try:
        completion = client.chat.completions.create(
            model="zai-org/GLM-5:novita",  # free/testable model
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": message.text}
            ],
            max_tokens=150
        )
        reply_text = completion.choices[0].message["content"]

    except Exception as e:
        reply_text = f"Error: {str(e)}"

    return {"reply": reply_text}
