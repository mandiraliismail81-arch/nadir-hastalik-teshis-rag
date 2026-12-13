# 🧬 Nadir Hastalık Teşhis ve Klinik Karar Destek Sistemi (Agentic RAG)

Bu proje, **Nadir Hastalıklar Literatür Taraması (2024–2026)** kapsamında incelenen **LatentDx** (*IEEE JBHI, 2026*) ve **RareSeek R1** (*Nature Machine Intelligence, 2026*) gibi yapay zeka tabanlı klinik karar destek yaklaşımlarını temel alan, **5 katmanlı Agentic AI ve RAG** mimarisine sahip Python uygulamasıdır.

Sistem; hekim veya araştırmacı tarafından girilen hasta öyküsü ve semptomları yapılandırılmış fenotip bulgularına dönüştürür, nadir hastalık literatür bilgi tabanında vektör benzerliği (RAG) ile en yakın aday hastalıkları getirir ve adım adım klinik muhakeme (*Chain-of-Thought*) ile ayırıcı tanı ve genetik test önerileri sunar.

## 🏗️ 5 Katmanlı Sistem Mimarisi

1. **Katman 1 — Literatür & Fenotip Bilgi Tabanı (`src/layer1_knowledge.py`, `data/rare_disease_knowledge_base.json`):** ORPHA kodları, ilişkili genler, HPO uyumlu klinik fenotipler ve ayırıcı tanı kriterlerini barındıran yapılandırılmış veri katmanı.
2. **Katman 2 — Vektörleştirme ve İndeksleme (`src/layer2_3_rag.py`):** Google `gemini-embedding-001` modeliyle hastalık fenotip profillerini vektör uzayına kodlar ve ChromaDB üzerinde indeksler.
3. **Katman 3 — Anlamsal Fenotip Getirme (`src/layer2_3_rag.py`):** Hasta bulgularıyla en yüksek anlamsal benzerliğe sahip aday nadir hastalıkları geri getirir.
4. **Katman 4 — Çoklu Ajan Klinik Muhakeme (`src/layer4_diagnostic_agents.py`):**
   - *Phenotype Extractor Agent:* Serbest metin hasta şikayetlerini yapılandırılmış klinik bulgulara ayrıştırır.
   - *Differential Diagnosis Agent:* Getirilen literatür bağlamını kullanarak en olası 3 tanıyı olasılık sırası, eşleşen/eksik bulgular ve altın standart genetik testlerle raporlar.
5. **Katman 5 — Etkileşimli Klinik Arayüz (`app.py`):** Hazır örnek klinik vakalar içeren Gradio web arayüzü.

## 📁 Proje Klasör Yapısı

```text
nadir-hastalik-teshis-rag/
├── app.py                              # Ana uygulama ve Gradio arayüzü (Katman 5)
├── requirements.txt                    # Gerekli Python paketleri
├── .env.example                        # Gemini API anahtarı şablonu
├── .gitignore                          # Git hariç tutma kuralları
├── data/
│   └── rare_disease_knowledge_base.json # Nadir hastalık fenotip-genotip literatür tabanı
└── src/
    ├── __init__.py
    ├── layer1_knowledge.py             # Bilgi tabanı yükleme ve genişletme modülü (Katman 1)
    ├── layer2_3_rag.py                 # Embedding ve ChromaDB RAG modülü (Katman 2 & 3)
    └── layer4_diagnostic_agents.py     # Fenotip çıkarma ve ayırıcı tanı ajanları (Katman 4)
```

## 🚀 Kurulum ve Çalıştırma

1. Depoyu bilgisayarınıza klonlayın:
   ```bash
   git clone https://github.com/KULLANICI_ADINIZ/nadir-hastalik-teshis-rag.git
   cd nadir-hastalik-teshis-rag
   ```

2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

3. `.env.example` dosyasının adını `.env` yapın ve Google AI Studio'dan aldığınız anahtarı yazın:
   ```env
   GEMINI_API_KEY=AIzaSy...
   ```

4. Uygulamayı çalıştırın:
   ```bash
   python app.py
   ```
