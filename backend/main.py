"""
AI Resume Analyzer - FastAPI backend.

Flow:
  Frontend uploads a PDF resume + pastes a job description
    -> extract text from PDF
    -> send resume text + job description to an LLM with a structured prompt
    -> return match score, missing skills, and improvement suggestions as JSON
"""

from dotenv import load_dotenv
load_dotenv()  # load optional OLLAMA_BASE_URL / OLLAMA_MODEL overrides from .env if present

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from pdf_utils import extract_text_from_pdf
from llm_service import analyze_resume

app = FastAPI(
    title="AI Resume Analyzer",
    description="Upload a resume PDF + job description, get an AI-powered match analysis.",
    version="1.0.0",
)

# Wide-open CORS for local dev / demo purposes. Lock this down to your
# actual frontend origin before deploying anywhere public.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


@app.get("/")
def health_check():
    return {"status": "ok", "message": "AI Resume Analyzer API is running"}


@app.post("/analyze")
async def analyze(
    resume: UploadFile = File(..., description="Resume file, PDF only"),
    job_description: str = Form(..., description="Target job description text"),
):
    # --- validate inputs -------------------------------------------------
    if not resume.filename or not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file (.pdf)")

    pdf_bytes = await resume.read()

    if len(pdf_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 10 MB)")

    if not job_description or not job_description.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty")

    # --- extract text ------------------------------------------------------
    try:
        resume_text = extract_text_from_pdf(pdf_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not resume_text.strip():
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in this PDF. It may be a scanned "
            "image without a text layer.",
        )

    # --- run LLM analysis ----------------------------------------------
    try:
        result = analyze_resume(resume_text, job_description)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return JSONResponse(content=result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
