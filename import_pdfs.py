import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

load_dotenv()

PDF_FOLDER = Path("data/pdfs")
KB_PATH = Path("data/rare_disease_knowledge_base.json")

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=api_key)

def extract_pdf_text(pdf_path: Path, max_chars: int = 25000) -> str:
    # Windows uzun yol sınırını (260 karakter) aşmak için \\?\ öneki
    abs_path = str(pdf_path.resolve())
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        abs_path = "\\\\?\\" + abs_path

    reader = PdfReader(abs_path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text.append(page_text)
        if sum(len(t) for t in text) >= max_chars:
            break
    return "\n".join(text)[:max_chars]

def main():
    with open(KB_PATH, "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    rd_nums = [int(item["id"].split("-")[1]) for item in kb_data if item["id"].startswith("RD-")]
    lit_nums = [int(item["id"].split("-")[1]) for item in kb_data if item["id"].startswith("LIT-")]
    next_rd = max(rd_nums, default=10) + 1
    next_lit = max(lit_nums, default=15) + 1

    pdf_files = list(PDF_FOLDER.rglob("*.pdf"))
    print(f"Toplam {len(pdf_files)} PDF bulundu.\n")

    for pdf_path in pdf_files:
        if "rarearena" in pdf_path.name.lower():
            print(f"[Atlandı - Zaten var] {pdf_path.name}")
            continue

        print(f"[İşleniyor] {pdf_path.name}...")
        try:
            raw_text = extract_pdf_text(pdf_path)
            if not raw_text.strip():
                print("  -> Metin okunamadı (taranmış görsel PDF olabilir), atlandı.")
                continue

            prompt = f"""
Aşağıdaki akademik tıp/yapay zeka makalesi metnini analiz et ve verilen JSON şemasına birebir uygun TEK bir JSON nesnesi üret.
Kurallar:
- Eğer makale spesifik bir hastalık veya klinik vaka raporuysa "record_type": "RD" yap, "orpha_code" ve "gene" alanlarını gerçek tıbbi karşılıklarıyla doldur.
- Eğer makale genel bir yapay zeka/LLM metodolojisi veya sistem çalışmasıysa "record_type": "LIT" yap.
- Tüm açıklamalar Türkçe, bilimsel ve kısa-öz olsun. Sadece geçerli JSON döndür.

Şema:
{{
  "record_type": "RD veya LIT",
  "disease_name": "Hastalık adı veya makale konu başlığı (Yazar vd., Yıl)",
  "orpha_code": "ORPHA:XXXX veya KISA-KOD-YIL",
  "gene": "İlgili gen/mekanizma veya yöntem özeti",
  "hpo_phenotypes": ["bulgu veya temel katkı 1", "bulgu veya temel katkı 2", "bulgu veya temel katkı 3"],
  "differential_clues": "Ayırıcı tanı ipucu veya temel klinik çıkarım",
  "recommended_tests": "Önerilen tanı testi veya doğrulama yöntemi",
  "literature_ref": "Tam akademik kaynakça (Yazar, Yıl, Başlık, Dergi/arXiv)"
}}

Makale Metni:
{raw_text}
"""
            res = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            entry = json.loads(res.text)
            rec_type = entry.pop("record_type", "LIT")

            if rec_type == "RD":
                entry["id"] = f"RD-{next_rd:03d}"
                next_rd += 1
            else:
                entry["id"] = f"LIT-{next_lit:03d}"
                next_lit += 1

            ordered_entry = {"id": entry["id"], **{k: v for k, v in entry.items() if k != "id"}}
            kb_data.append(ordered_entry)
            print(f"  -> Eklendi: {ordered_entry['id']} - {ordered_entry['disease_name']}")
            time.sleep(2)

        except Exception as e:
            print(f"  -> Hata oluştu ({pdf_path.name}): {e}")

    with open(KB_PATH, "w", encoding="utf-8") as f:
        json.dump(kb_data, f, ensure_ascii=False, indent=2)

    print(f"\nTamamlandı! Güncel toplam kayıt sayısı: {len(kb_data)}")

if __name__ == "__main__":
    main()