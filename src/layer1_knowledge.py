import json
import os
from typing import List, Dict, Any


def load_disease_corpus(filepath: str = "data/rare_disease_knowledge_base.json") -> List[Dict[str, Any]]:
    """
    Katman 1 (Data & Literature Knowledge Layer):
    2024-2026 nadir hastalık literatüründen (LatentDx, RareSeek R1 vb.) derlenen
    HPO fenotip, genotip ve ayırıcı tanı bilgi tabanını yükler.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Bilgi tabanı dosyası bulunamadı: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def add_custom_disease_record(
    record: Dict[str, Any],
    filepath: str = "data/rare_disease_knowledge_base.json",
) -> List[Dict[str, Any]]:
    """Kullanıcının kendi literatür taramasındaki yeni makale/hastalık kayıtlarını bilgi tabanına ekler."""
    corpus = load_disease_corpus(filepath)
    corpus.append(record)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)
    return corpus
