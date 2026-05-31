from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import httpx
import os

app = FastAPI(title="Chatbot Customer Service API")

# CORS - izinkan semua domain (ganti di produksi)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Ganti dengan domain spesifik di produksi: ["https://websiteklien.com"]
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

# ===== CONFIG =====
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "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")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-sonnet-4-20250514"


# ===== MODELS =====
class Message(BaseModel):
    role: str  # "user" atau "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    business_name: str = "Bisnis Kami"
    bot_name: str = "Assistant"
    business_info: str = ""
    contact: str = ""

class ChatResponse(BaseModel):
    reply: str
    escalate: bool


# ===== ENDPOINT UTAMA =====
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    system_prompt = f"""Kamu adalah {req.bot_name}, customer service AI untuk {req.business_name}.

INFORMASI BISNIS:
{req.business_info}

KONTAK HUMAN AGENT: {req.contact}

ATURAN:
1. Jawab dalam Bahasa Indonesia yang ramah dan natural.
2. Jawab HANYA berdasarkan informasi bisnis di atas.
3. Jika pertanyaan di luar informasi yang tersedia atau butuh tindakan khusus (komplain serius, refund, pertanyaan teknis mendalam), tambahkan tag [ESCALATE] di akhir respons.
4. Jika [ESCALATE], sarankan hubungi {req.contact}.
5. Jawaban singkat, padat, dan membantu. Maksimal 3 paragraf.
6. Gunakan emoji secukupnya agar terasa hangat.
7. JANGAN mengarang informasi yang tidak ada dalam data bisnis."""

    messages = [{"role": m.role, "content": m.content} for m in req.messages[-10:]]

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(
                ANTHROPIC_URL,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": MODEL,
                    "max_tokens": 1000,
                    "system": system_prompt,
                    "messages": messages,
                },
            )
            response.raise_for_status()
            data = response.json()
            text = data["content"][0]["text"]
            escalate = "[ESCALATE]" in text
            return ChatResponse(reply=text.replace("[ESCALATE]", "").strip(), escalate=escalate)

        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=502, detail=f"Anthropic API error: {e.response.text}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}
