import os
import shutil
import subprocess
from fastapi import FastAPI, Request, Form, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv
from pinecone import Pinecone  # Updated Pinecone import

# ---------------------------
# Load .env
# ---------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

HF_TOKEN = os.getenv("HF_TOKEN")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENV")
INDEX_NAME = os.getenv("INDEX_NAME", "amar-sahayak")

# ---------------------------
# FastAPI app initialization
# ---------------------------
app = FastAPI()

# Static files (CSS, JS)
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(ROOT_DIR, "admin_portal", "static")),
    name="static"
)

# Templates
templates = Jinja2Templates(directory=os.path.join(ROOT_DIR, "admin_portal", "templates"))

# ---------------------------
# Admin credentials
# ---------------------------
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "password123"

# ---------------------------
# Initialize Pinecone client
# ---------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

# ---------------------------
# Routes
# ---------------------------
@app.get("/", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": ""})

@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
        return RedirectResponse(url="/dashboard", status_code=302)
    return templates.TemplateResponse("login.html", {"request": request, "error": "Invalid credentials"})

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request, message: str = ""):
    return templates.TemplateResponse("dashboard.html", {"request": request, "message": message})

@app.post("/upload-pdf")
async def upload_pdf(request: Request, files: list[UploadFile] = File(...)):
    # Directory to save PDFs
    save_dir = os.path.join(ROOT_DIR, "admin_portal", "data")
    os.makedirs(save_dir, exist_ok=True)

    saved_files = []
    pinecone_status = []

    # Path to your venv Python and cr_m.py
    VENV_PYTHON = os.path.abspath(os.path.join(ROOT_DIR, "ml-venv", "Scripts", "python.exe"))
    cr_m_path = os.path.join(ROOT_DIR, "ml-amar-sahayak-7", "cr_m.py")

    for file in files:
        # Save PDF locally
        save_path = os.path.join(save_dir, file.filename)
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_files.append(file.filename)

        # Process PDF immediately using cr_m.py
        # Pass the saved PDF path to cr_m.py if it supports arguments
        result = subprocess.run(
            [VENV_PYTHON, cr_m_path, save_path],
            capture_output=True,
            text=True,
            cwd=os.path.join(ROOT_DIR, "ml-amar-sahayak-7")
        )

        print(result.stdout)
        print(result.stderr)

        # Check Pinecone for this PDF
        pdf_id = os.path.splitext(file.filename)[0]  # Assuming filename without extension is the vector ID
        fetch_result = index.fetch(ids=[pdf_id])
        if fetch_result['vectors']:
            pinecone_status.append(f"{file.filename}: ✅ Stored in Pinecone")
        else:
            pinecone_status.append(f"{file.filename}: ❌ Not found in Pinecone")

    message = (
        "Uploaded PDFs: " + ", ".join(saved_files) + "<br>"
        "Pinecone Status:<br>" + "<br>".join(pinecone_status)
    )

    return templates.TemplateResponse("dashboard.html", {"request": request, "message": message})
