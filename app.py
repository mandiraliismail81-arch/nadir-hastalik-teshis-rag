import os
from dotenv import load_dotenv
from google import genai
import gradio as gr

from src.layer1_knowledge import load_disease_corpus
from src.layer2_3_rag import ClinicalPhenotypeRAG
from src.layer4_diagnostic_agents import DiagnosticAgentOrchestrator

load_dotenv(override=True)

EXAMPLE_CASES = [
    [
        "4 aylık, Erkek bebek",
        "Doğumdan itibaren belirgin gevşeklik (hipotoni), başını tutamama, kurbağa bacağı pozisyonunda yatış, emme güçlüğü ve dilde hafif seğirmeler (fasikülasyon) mevcut. Diz refleksleri alınamıyor ancak göz teması ve çevreye ilgisi tamamen normal.",
    ],
    [
        "14 yaş, Erkek çocuk",
        "Çocukluktan beri özellikle ateş yükseldiğinde veya sıcak havalarda el ve ayak tabanlarında şiddetli yanıcı ağrılar oluyor. Neredeyse hiç terlemiyor, göbek çevresinde küçük koyu kırmızı cilt lekeleri var ve son idrar tahlilinde protein kaçağı saptandı.",
    ],
    [
        "19 yaş, Kadın hasta",
        "Son 6 aydır ellerde titreme, konuşmada peltekleşme ve okul başarısında ani düşüş şikayetiyle başvurdu. Kan tahlilinde karaciğer enzimleri (AST/ALT) hafif yüksek bulundu, göz muayenesinde kornea çevresinde kahverengimsi halka görüldü.",
    ],
]


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "BURAYA_API_ANAHTARINIZI_YAZIN":
        raise ValueError(
            "GEMINI_API_KEY bulunamadı! Lütfen .env dosyasını oluşturup API anahtarınızı ekleyin."
        )
    return genai.Client(api_key=api_key)


def diagnose_rare_disease(age_sex: str, symptoms_text: str):
    if not symptoms_text.strip():
        yield "⚠️ Lütfen hastanın klinik bulgularını ve semptomlarını girin."
        return

    try:
        client = get_client()
        rag_engine = ClinicalPhenotypeRAG(client)
        agents = DiagnosticAgentOrchestrator(client)

        yield "⏳ **1/3 (Katman 1 & 2 - Bilgi Tabanı & Vektör İndeksleme):** Nadir hastalık literatür korpusu yükleniyor..."
        corpus = load_disease_corpus()
        rag_engine.build_index(corpus)

        yield "⏳ **2/3 (Katman 3 & 4A - Fenotip Çıkarımı & RAG Eşleştirme):** Semptomlar HPO formatına dönüştürülüp en yakın hastalık profilleri aranıyor..."
        structured_phenotypes = agents.extract_clinical_phenotypes(symptoms_text, age_sex)
        rag_results = rag_engine.retrieve_candidates(
            f"{age_sex} | {structured_phenotypes}", top_k=4
        )

        context_blocks = []
        matched_names = []
        for doc, meta in zip(rag_results["documents"][0], rag_results["metadatas"][0]):
            context_blocks.append(f"[{meta['id']} | {meta['orpha_code']}]\n{doc}")
            matched_names.append(f"{meta['disease_name']} ({meta['orpha_code']})")
        context_str = "\n\n---\n\n".join(context_blocks)

        yield "⏳ **3/3 (Katman 4B - RareSeek R1 Muhakeme Ajanı):** Ayırıcı tanı ve genetik test önerileri oluşturuluyor..."
        diagnosis_report = agents.generate_differential_diagnosis(
            structured_phenotypes, context_str
        )

        summary_banner = (
            f"> **RAG Vektör Eşleşmesiyle Getirilen Adaylar:** {', '.join(matched_names)}\n\n"
            f"### 📋 Çıkarılan Klinik Fenotip Özeti\n{structured_phenotypes}\n\n---\n\n"
        )
        yield summary_banner + diagnosis_report

    except Exception as e:
        yield f"❌ **Sistem Hatası:** `{str(e)}`"


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Nadir Hastalık Teşhis & Klinik Karar Destek Sistemi") as demo:
        gr.Markdown(
            "# 🧬 Nadir Hastalık Teşhis ve Klinik Karar Destek Sistemi (Agentic RAG)\n"
            "### *2024–2026 Nadir Hastalık Literatürü (LatentDx & RareSeek R1 Yaklaşımı) Tabanlı Ayırıcı Tanı Prototipi*"
        )
        with gr.Row():
            age_sex_input = gr.Textbox(
                label="Hasta Yaşı ve Cinsiyeti",
                value="4 aylık, Erkek bebek",
                scale=1,
            )
            symptoms_input = gr.Textbox(
                label="Klinik Bulgular, Semptomlar ve Laboratuvar Sonuçları",
                placeholder="Hastanın şikayetlerini, başlangıç yaşını ve muayene bulgularını yazın...",
                lines=4,
                scale=3,
            )

        analyze_btn = gr.Button("Klinik Analizi ve Ayırıcı Tanıyı Başlat", variant="primary")

        gr.Examples(
            examples=EXAMPLE_CASES,
            inputs=[age_sex_input, symptoms_input],
            label="Örnek Klinik Vakalar (Tıklayıp Test Edebilirsiniz)",
        )

        output_md = gr.Markdown(value="*Ayırıcı tanı raporu ve önerilen genetik testler burada görüntülenecektir...*")

        analyze_btn.click(
            fn=diagnose_rare_disease,
            inputs=[age_sex_input, symptoms_input],
            outputs=output_md,
        )
    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(share=False)
