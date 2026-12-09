import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(".env", override=True)
load_dotenv("rag.env", override=True)

SERVER = "http://127.0.0.1:8000"
PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
FOLDER = Path("data")

if not PASSWORD:
    sys.exit("ADMIN_PASSWORD is not set in .env or rag.env")

pdfs = sorted(FOLDER.glob("*.pdf"))
if not pdfs:
    sys.exit("No PDF files found in the 'data' folder")

for pdf in pdfs:
    print(f"Uploading {pdf.name} ...", end=" ", flush=True)
    try:
        with open(pdf, "rb") as f:
            r = requests.post(
                f"{SERVER}/upload",
                headers={"X-Admin-Key": PASSWORD},
                files={"file": (pdf.name, f, "application/pdf")},
                timeout=300,
            )
        if r.ok:
            print("done,", r.json().get("chunks"), "chunks")
        else:
            print("failed:", r.status_code, r.text[:150])
    except Exception as e:
        print("error:", str(e)[:150])