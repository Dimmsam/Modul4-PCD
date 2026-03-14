import os
from uuid import uuid4
from fastapi import FastAPI, File, UploadFile, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

import numpy as np
import cv2

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

os.makedirs("static/uploads", exist_ok=True)
os.makedirs("dataset", exist_ok=True)
os.makedirs("processed_dataset", exist_ok=True)


# ============================================================
# FUNGSI DARI STREAMLIT (dikonversi)
# ============================================================

def detect_faces(image):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    return faces

def add_salt_pepper_noise(image, salt_prob=0.02, pepper_prob=0.02):
    noisy = image.copy()
    total_pixels = image.shape[0] * image.shape[1]
    # Salt (putih)
    num_salt = int(total_pixels * salt_prob)
    coords_row = np.random.randint(0, image.shape[0], num_salt)
    coords_col = np.random.randint(0, image.shape[1], num_salt)
    noisy[coords_row, coords_col] = [255, 255, 255]
    # Pepper (hitam)
    num_pepper = int(total_pixels * pepper_prob)
    coords_row = np.random.randint(0, image.shape[0], num_pepper)
    coords_col = np.random.randint(0, image.shape[1], num_pepper)
    noisy[coords_row, coords_col] = [0, 0, 0]
    return noisy

def remove_noise(image):
    return cv2.medianBlur(image, 3)

def sharpen_image(image):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)


# ============================================================
# HELPER
# ============================================================

def read_image(file_bytes: bytes):
    np_array = np.frombuffer(file_bytes, np.uint8)
    return cv2.imdecode(np_array, cv2.IMREAD_COLOR)

def save_image(image, prefix):
    filename = f"{prefix}_{uuid4()}.png"
    path = os.path.join("static/uploads", filename)
    cv2.imwrite(path, image)
    return f"/static/uploads/{filename}"


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    # Ambil daftar nama di folder dataset
    persons = []
    if os.path.exists("dataset"):
        persons = [d for d in os.listdir("dataset")
                   if os.path.isdir(os.path.join("dataset", d))]
    return templates.TemplateResponse("home.html", {
        "request": request,
        "persons": persons
    })


@app.post("/add_face/", response_class=HTMLResponse)
async def add_face(
    request: Request,
    file: UploadFile = File(...),
    person_name: str = Form(...)
):
    """
    Konversi dari Streamlit: menerima upload foto (pengganti webcam),
    mendeteksi wajah, crop, dan simpan ke folder dataset/{person_name}.
    """
    if not person_name.strip():
        return templates.TemplateResponse("home.html", {
            "request": request,
            "error": "Silakan masukkan nama orang baru.",
            "persons": []
        })

    save_path = os.path.join("dataset", person_name)
    os.makedirs(save_path, exist_ok=True)

    img = read_image(await file.read())
    if img is None:
        return templates.TemplateResponse("home.html", {
            "request": request,
            "error": "Gambar tidak dapat dibaca.",
            "persons": []
        })

    faces = detect_faces(img)
    saved_faces = []
    original_path = save_image(img, "original")

    if len(faces) == 0:
        # Tampilkan gambar meski tidak ada wajah terdeteksi
        return templates.TemplateResponse("result_face.html", {
            "request": request,
            "person_name": person_name,
            "original_path": original_path,
            "saved_faces": [],
            "message": "Tidak ada wajah terdeteksi pada gambar ini."
        })

    for i, (x, y, w, h) in enumerate(faces):
        face_crop = img[y:y+h, x:x+w]
        # Simpan ke dataset
        face_filename = f"img_{uuid4()}.jpg"
        face_save_path = os.path.join(save_path, face_filename)
        cv2.imwrite(face_save_path, face_crop)
        # Simpan juga ke static untuk ditampilkan
        face_url = save_image(face_crop, f"face_{person_name}_{i}")
        saved_faces.append(face_url)
        # Gambar kotak pada gambar asli
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    annotated_path = save_image(img, "annotated")

    return templates.TemplateResponse("result_face.html", {
        "request": request,
        "person_name": person_name,
        "original_path": original_path,
        "annotated_path": annotated_path,
        "saved_faces": saved_faces,
        "message": f"{len(saved_faces)} wajah berhasil disimpan ke dataset/{person_name}."
    })


@app.post("/process/", response_class=HTMLResponse)
async def process_image(
    request: Request,
    file: UploadFile = File(...),
    salt_prob: float = Form(0.02),
    pepper_prob: float = Form(0.02)
):
    """
    Pipeline pengolahan citra wajah:
    1. Tambah salt & pepper noise
    2. Hilangkan noise (median filter)
    3. Pertajam citra (sharpening)
    """
    img = read_image(await file.read())
    if img is None:
        return templates.TemplateResponse("home.html", {
            "request": request,
            "error": "Gambar tidak dapat dibaca.",
            "persons": []
        })

    original_path = save_image(img, "original")

    noisy      = add_salt_pepper_noise(img, salt_prob, pepper_prob)
    denoised   = remove_noise(noisy)
    sharpened  = sharpen_image(denoised)

    noisy_path     = save_image(noisy,    "noisy")
    denoised_path  = save_image(denoised, "denoised")
    sharpened_path = save_image(sharpened,"sharpened")

    # Hitung MSE sebagai metrik kualitas
    mse_noisy    = float(np.mean((img.astype(float) - noisy.astype(float))**2))
    mse_denoised = float(np.mean((img.astype(float) - denoised.astype(float))**2))

    return templates.TemplateResponse("result_process.html", {
        "request": request,
        "original_path":  original_path,
        "noisy_path":     noisy_path,
        "denoised_path":  denoised_path,
        "sharpened_path": sharpened_path,
        "salt_prob":      salt_prob,
        "pepper_prob":    pepper_prob,
        "mse_noisy":      round(mse_noisy, 2),
        "mse_denoised":   round(mse_denoised, 2),
    })
