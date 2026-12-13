import time
from google import genai
from google.genai import types


class DiagnosticAgentOrchestrator:
    """
    Katman 4 (Agentic Clinical Reasoning Layer):
    1. Phenotype Extractor Agent: Serbest metin hasta hikayesini yapılandırılmış klinik/HPO bulgularına dönüştürür.
    2. Differential Diagnosis Agent (RareSeek R1 tarzı CoT): RAG adaylarını hasta bulgularıyla kıyaslayıp
       olasılık sıralaması ve ayırıcı tanı analizi üretir.
    """

    def __init__(self, gemini_client: genai.Client, model_name: str = "gemini-3.5-flash-lite"):
        self.client = gemini_client
        self.model_name = model_name
        # API hata mesajında doğrulanmış güncel aktif modeller
        self.fallback_models = list(dict.fromkeys([
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.8-flash",
            "gemini-3.8-flash-lite",
            "gemini-2.5-flash",
            model_name,
        ]))

    def _safe_generate(self, contents: str, config: types.GenerateContentConfig, max_retries: int = 3):
        """503 yoğunluk hatası geldiğinde bekleyip otomatik tekrar dener, gerekirse yedek modele geçer."""
        last_error = None
        for current_model in self.fallback_models:
            wait_seconds = 2
            for attempt in range(1, max_retries + 1):
                try:
                    print(f"[Bilgi] {current_model} deneniyor... (Deneme {attempt}/{max_retries})")
                    return self.client.models.generate_content(
                        model=current_model,
                        contents=contents,
                        config=config,
                    )
                except Exception as e:
                    last_error = e
                    err_msg = str(e)
                    print(f"[Hata Detayı - {current_model}]: {err_msg}")
                    if "503" in err_msg or "UNAVAILABLE" in err_msg:
                        if attempt < max_retries:
                            time.sleep(wait_seconds)
                            wait_seconds *= 2
                        else:
                            break
                    elif "404" in err_msg or "NOT_FOUND" in err_msg or "429" in err_msg:
                        break
                    else:
                        raise e

        raise RuntimeError(f"Modeller yanıt vermedi. Son gerçek hata: {last_error}")

    def extract_clinical_phenotypes(self, raw_patient_notes: str, age_sex: str) -> str:
        prompt = (
            "Sen uzman bir klinik genetik fenotipleme ajanısın. Aşağıdaki hasta bilgisinden "
            "temel semptomları, başlangıç yaşını, tutulan organ sistemlerini ve varsa laboratuvar "
            "bulgularını madde madde, tıbbi terminolojiyle (HPO uyumlu) özetle.\n\n"
            f"Demografik Bilgi: {age_sex}\n"
            f"Klinik Öykü ve Semptomlar: {raw_patient_notes}"
        )
        res = self._safe_generate(
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        return res.text.strip()

    def generate_differential_diagnosis(
        self,
        structured_phenotypes: str,
        retrieved_context: str,
    ) -> str:
        system_instruction = """
Sen RareSeek R1 ve LatentDx (2024-2026) yaklaşımlarını temel alan bir Nadir Hastalık Klinik Karar Destek Ajanısın.
Görevin, hastanın yapılandırılmış fenotip bulgularını sana verilen literatür/hastalık bilgi tabanıyla karşılaştırarak
adım adım klinik muhakeme (Chain-of-Thought) ile ayırıcı tanı raporu sunmaktır.

Kurallar:
1. Yalnızca sana verilen bilgi tabanındaki hastalıkları ve bilimsel kriterleri önceliklendir.
2. En olası ilk 3 tanıyı olasılık sırasına göre (Yüksek / Orta / Düşük Olasılık) değerlendir.
3. Her aday hastalık için:
   - Eşleşen Hasta Bulguları
   - Eksik veya Ayırıcı Tanıda Dikkat Edilmesi Gereken Bulgular
   - İlgili Gen ve ORPHA Kodu
   - Kesin Tanı İçin İstenecek Altın Standart Testler
   başlıklarını açıkça yaz.
4. Raporun sonunda mutlaka bunun bir akademik/klinik karar destek prototipi olduğunu ve kesin tıbbi tanının uzman hekim ile genetik testlerle konulması gerektiğini belirt.
"""
        prompt = (
            f"### Yapılandırılmış Hasta Fenotip Özeti:\n{structured_phenotypes}\n\n"
            f"### Bilgi Tabanından Getirilen Aday Nadir Hastalık Literatürü:\n{retrieved_context}"
        )
        res = self._safe_generate(
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
            ),
        )
        return res.text