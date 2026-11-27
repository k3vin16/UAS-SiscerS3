import os
import io
import base64
import joblib
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
from torchvision import models, transforms
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
import random
from django.http import JsonResponse, FileResponse

load_dotenv(os.path.join(settings.BASE_DIR, ".env"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Data edukatif lengkap: Nama Latin, Asal Daerah, dan Kegunaan
DETAIL_REMPAH = {
    "jahe": {"latin": "Zingiber officinale", "asal": "Asia Tenggara / Nusantara", "kegunaan": "Rimpang hangat pedas untuk minuman herbal (wedang jahe), tumisan, dan penghilang bau amis."},
    "kunyit": {"latin": "Curcuma longa", "asal": "Asia Selatan & Nusantara", "kegunaan": "Rimpang kaya kurkumin sebagai pewarna kuning alami, jamu, bumbu opor, dan gulai."},
    "lengkuas": {"latin": "Alpinia galanga", "asal": "Indonesia & Asia Tenggara", "kegunaan": "Rimpang berserat beraroma segar; bumbu wajib rendang, sayur asem, soto, dan ayam lengkuas."},
    "kencur": {"latin": "Kaempferia galanga", "asal": "Indonesia & India", "kegunaan": "Rimpang kecil beraroma khas tajam; bahan utama seblak, pecel, urap, dan jamu beras kencur."},
    "bawang merah": {"latin": "Allium cepa var. aggregatum", "asal": "Asia Tengah & Tenggara", "kegunaan": "Umbi lapis merah keunguan; bumbu dasar hampir semua masakan Nusantara dan bawang goreng."},
    "bawang putih": {"latin": "Allium sativum", "asal": "Asia Tengah", "kegunaan": "Umbi putih beraroma kuat; bumbu dasar tumisan, sup, dan penambah cita rasa gurih alami."},
    "bawang bombai": {"latin": "Allium cepa", "asal": "Asia Barat & Tengah", "kegunaan": "Umbi besar berasa manis lembut; cocok untuk tumisan, saus, dan masakan panggang."},
    "kemiri": {"latin": "Aleurites moluccanus", "asal": "Kepulauan Maluku & Nusantara", "kegunaan": "Biji kaya minyak; pengental alami dan penambah rasa gurih pada bumbu halus."},
    "serai": {"latin": "Cymbopogon citratus", "asal": "Asia Tenggara Tropis", "kegunaan": "Batang beraroma sitrus segar; digunakan pada soto, pepes, rendang, dan minuman hangat."},
    "cengkeh": {"latin": "Syzygium aromaticum", "asal": "Kepulauan Maluku, Indonesia", "kegunaan": "Kuncup bunga kering beraroma kuat; bumbu semur, gulai, kue, serta bahan minuman tradisional."},
    "kayu manis": {"latin": "Cinnamomum burmannii", "asal": "Sumatra & Nusantara", "kegunaan": "Kulit batang kering manis hangat; campuran gulai, kari, kolak, dan kue."},
    "bunga lawang": {"latin": "Illicium verum", "asal": "Asia Timur & Tenggara", "kegunaan": "Rempah berbentuk bintang delapan; memberikan aroma khas pada semur, kari, dan sup daging."},
    "kapulaga": {"latin": "Amomum compactum", "asal": "Jawa & Sumatra, Indonesia", "kegunaan": "Polong biji beraroma harum segar; bumbu masakan bersantan seperti gulai dan kari."},
    "pala": {"latin": "Myristica fragrans", "asal": "Kepulauan Banda, Maluku", "kegunaan": "Biji aromatik hangat; bumbu penyedap sup, semur, dan olahan daging."},
    "lada": {"latin": "Piper nigrum", "asal": "Bangka, Lampung & Kalimantan", "kegunaan": "Biji pedas hangat; penyedap universal untuk berbagai hidangan berkuah maupun tumisan."},
    "biji ketumbar": {"latin": "Coriandrum sativum", "asal": "Mediterania & Asia", "kegunaan": "Biji bulat kecil harum ringan; bumbu utama tempe goreng, bacem, dan opor."},
    "jinten": {"latin": "Cuminum cyminum", "asal": "Mediterania Timur", "kegunaan": "Biji kecil lonjong beraroma tajam; pelengkap bumbu kari, gulai, dan opor."},
    "adas": {"latin": "Foeniculum vulgare", "asal": "Mediterania & Jawa", "kegunaan": "Biji aromatik berasa manis ringan; digunakan pada gulai dan bahan jamu tradisional."},
    "asam jawa": {"latin": "Tamarindus indica", "asal": "Afrika Tropis & Nusantara", "kegunaan": "Daging buah cokelat kehitaman berasa asam segar; bumbu sayur asem dan minuman."},
    "kluwek": {"latin": "Pangium edule", "asal": "Nusantara / Asia Tenggara", "kegunaan": "Biji fermentasi berwarna hitam pekat; bahan utama rawon dan brongkos."},
    "saffron": {"latin": "Crocus sativus", "asal": "Asia Barat Daya", "kegunaan": "Putik bunga kering merah keemasan; pewarna dan pemberi aroma mewah pada nasi kebuli/briyani."},
    "vanili": {"latin": "Vanilla planifolia", "asal": "Meksiko & Nusantara", "kegunaan": "Polong hitam harum; penambah aroma pada kue, roti, es krim, dan minuman manis."},
    "wijen": {"latin": "Sesamum indicum", "asal": "Afrika & Asia", "kegunaan": "Biji kecil pipih gurih; taburan onde-onde, kue, dan bahan minyak wijen."},
    "andaliman": {"latin": "Zanthoxylum acanthopodium", "asal": "Sumatra Utara (Tanah Batak)", "kegunaan": "Rempah khas Batak dengan sensasi kelu/getir di lidah; bumbu utama arsik dan sambal tuktuk."},
    "daun salam": {"latin": "Syzygium polyanthum", "asal": "Indonesia & Asia Tenggara", "kegunaan": "Daun aromatik; pengharum alami masakan berkuah, tumisan, dan nasi uduk."},
    "daun jeruk": {"latin": "Citrus hystrix", "asal": "Asia Tenggara", "kegunaan": "Daun beraroma sitrus tajam; penyegar aroma soto, rendang, dan sambal."},
    "daun kemangi": {"latin": "Ocimum basilicum", "asal": "Asia & Nusantara", "kegunaan": "Daun wangi segar; lalapan, pepes ikan, dan sayur bening."},
    "daun ketumbar": {"latin": "Coriandrum sativum", "asal": "Asia & Mediterania", "kegunaan": "Daun segar beraroma khas; taburan sup, tom yum, dan hidangan Asia."},
    "kayu secang": {"latin": "Biancaea sappan", "asal": "Asia Tenggara & Nusantara", "kegunaan": "Serutan kayu yang menghasilkan warna merah cerah saat diseduh; bahan utama wedang uwuh."},
    "bukan rempah": {"latin": "Non-Spice Object", "asal": "-", "kegunaan": "Objek pada gambar bukan termasuk kategori rempah-rempah dapur."}
}

MODEL_PATH = os.path.join(settings.BASE_DIR, "models", "mobilenet_spices.pth")
EVAL_PATH = os.path.join(settings.BASE_DIR, "models", "eval_metrics.joblib")

CNN_MODEL = None
CLASS_NAMES = []

if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=torch.device("cpu"))
    CLASS_NAMES = checkpoint["class_names"]
    CNN_MODEL = models.mobilenet_v2(weights=None)
    in_features = CNN_MODEL.classifier[1].in_features
    CNN_MODEL.classifier[1] = nn.Linear(in_features, len(CLASS_NAMES))
    CNN_MODEL.load_state_dict(checkpoint["model_state_dict"])
    CNN_MODEL.eval()

TRANSFORM_INFER = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def get_candidate_groq_models():
    if not groq_client:
        return []
    try:
        all_ids = [m.id for m in groq_client.models.list().data]
        excluded = ("whisper", "guard", "tts", "orpheus", "playai", "distil")
        text_models = [m for m in all_ids if not any(b in m.lower() for b in excluded)]
        preferred = ("llama", "qwen", "gemma", "mistral", "gpt-oss", "deepseek")
        prioritized = [m for m in text_models if any(g in m.lower() for g in preferred)]
        others = [m for m in text_models if m not in prioritized]
        return prioritized + others
    except Exception:
        return ["llama-3.1-8b-instant"]

def generate_ai_spice_insight(spice_name, confidence):
    if not groq_client:
        return ""
    prompt = (
        f"Sistem Computer Vision mendeteksi rempah Indonesia '{spice_name}' "
        f"(keyakinan {confidence:.1f}%). Berikan 3 poin singkat padat dalam bahasa Indonesia "
        f"tanpa tanda bintang markdown:\n"
        f"1. Senyawa aktif & manfaat kesehatan\n"
        f"2. 2 masakan/minuman Nusantara yang memakainya\n"
        f"3. Tips singkat penyimpanan agar awet"
    )
    for model_id in get_candidate_groq_models():
        try:
            completion = groq_client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": "Kamu adalah pakar rempah Nusantara dan kuliner Indonesia."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=260
            )
            return completion.choices[0].message.content.strip()
        except Exception:
            continue
    return ""

def index(request):
    metrics = None
    if os.path.exists(EVAL_PATH):
        eval_data = joblib.load(EVAL_PATH)
        row = eval_data["summary_df"].iloc[0]
        metrics = {
            "algoritma": row["Algoritma"],
            "accuracy": round(float(row["Accuracy"]) * 100, 2),
            "precision": round(float(row["Precision"]) * 100, 2),
            "recall": round(float(row["Recall"]) * 100, 2),
            "f1": round(float(row["F1-Score"]) * 100, 2),
            "total_kelas": len(CLASS_NAMES),
        }
    return render(request, "classifier/index.html", {
        "metrics": metrics,
        "class_names": CLASS_NAMES,
    })

@csrf_exempt
def predict_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Metode harus POST"}, status=405)

    if CNN_MODEL is None:
        return JsonResponse({"error": "Model mobilenet_spices.pth tidak ditemukan."}, status=500)

    try:
        pil_img = None
        if "image_file" in request.FILES:
            pil_img = Image.open(request.FILES["image_file"]).convert("RGB")
        elif "image_base64" in request.POST:
            data_url = request.POST["image_base64"]
            _, encoded = data_url.split(",", 1)
            img_bytes = base64.b64decode(encoded)
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        else:
            return JsonResponse({"error": "Tidak ada gambar yang dikirim."}, status=400)

        input_tensor = TRANSFORM_INFER(pil_img).unsqueeze(0)
        with torch.no_grad():
            logits = CNN_MODEL(input_tensor)
            probs = torch.softmax(logits, dim=1)[0].numpy()

        top3_idx = np.argsort(probs)[::-1][:3]
        best_idx = int(top3_idx[0])
        pred_label = CLASS_NAMES[best_idx]
        confidence = float(probs[best_idx] * 100)

        is_non_spice = pred_label.lower() == "bukan rempah"
        is_low_conf = confidence < 60.0
        info = DETAIL_REMPAH.get(pred_label.lower(), {
            "latin": "Species Nusantara",
            "asal": "Indonesia",
            "kegunaan": "Rempah-rempah khas kuliner Nusantara."
        })

        ai_insight = generate_ai_spice_insight(pred_label, confidence) if (not is_non_spice and confidence >= 45.0) else ""

        top3_list = [
            {"label": CLASS_NAMES[int(i)].upper(), "raw": CLASS_NAMES[int(i)].lower(), "prob": round(float(probs[int(i)] * 100), 2)}
            for i in top3_idx
        ]

        return JsonResponse({
            "is_non_spice": is_non_spice,
            "is_low_conf": is_low_conf,
            "prediction": pred_label.upper(),
            "raw_label": pred_label.lower(),
            "confidence": round(confidence, 2),
            "latin": info["latin"],
            "asal": info["asal"],
            "kegunaan": info["kegunaan"],
            "ai_insight": ai_insight,
            "top3": top3_list
        })

    except UnidentifiedImageError:
        return JsonResponse({
            "error": "Format gambar tidak didukung (.jxl/.avif). Gunakan JPG, PNG, WEBP, atau Kamera Langsung."
        }, status=400)
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)

def get_sample_image(request, spice_name):
    """Mengambil 1 contoh gambar asli secara acak dari folder dataset_rempah untuk simulasi cepat."""
    base_dataset = os.path.join(settings.BASE_DIR, "dataset_rempah")
    if not os.path.exists(base_dataset):
        # Cek jika folder dataset berada di dalam sub-folder
        alt_dataset = os.path.join(settings.BASE_DIR, "Indonesian Spices Dataset")
        if os.path.exists(alt_dataset):
            base_dataset = alt_dataset

    target_dir = None
    if os.path.exists(base_dataset):
        for folder in os.listdir(base_dataset):
            if folder.lower() == spice_name.lower():
                target_dir = os.path.join(base_dataset, folder)
                break

    if not target_dir or not os.path.isdir(target_dir):
        return JsonResponse({"error": f"Folder sampel '{spice_name}' tidak ditemukan di dataset."}, status=404)

    valid_exts = (".jpg", ".jpeg", ".png", ".webp")
    images = [f for f in os.listdir(target_dir) if f.lower().endswith(valid_exts)]
    if not images:
        return JsonResponse({"error": f"Tidak ada gambar di folder '{spice_name}'."}, status=404)

    chosen_file = os.path.join(target_dir, random.choice(images))
    return FileResponse(open(chosen_file, "rb"), content_type="image/jpeg")