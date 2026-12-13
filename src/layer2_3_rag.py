from typing import List, Dict, Any
import chromadb
from google import genai


class ClinicalPhenotypeRAG:
    """
    Katman 2 (Embedding & Vector Indexing) ve Katman 3 (Semantic Phenotype Retrieval):
    LatentDx yaklaşımından esinlenerek hasta semptomlarını nadir hastalık fenotip
    vektörleriyle eşleştirir ve en olası aday hastalıkları getirir.
    """

    def __init__(self, gemini_client: genai.Client, collection_name: str = "rare_disease_cdss"):
        self.client = gemini_client
        self.chroma_client = chromadb.Client()
        self.collection_name = collection_name

    def _get_embedding(self, text: str) -> List[float]:
        response = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=text,
        )
        return response.embeddings[0].values

    def build_index(self, records: List[Dict[str, Any]]) -> int:
        try:
            self.chroma_client.delete_collection(self.collection_name)
        except Exception:
            pass

        collection = self.chroma_client.create_collection(name=self.collection_name)

        for item in records:
            phenotypes_str = "; ".join(item["hpo_phenotypes"])
            doc_text = (
                f"Hastalık: {item['disease_name']} ({item['orpha_code']})\n"
                f"İlişkili Gen: {item['gene']}\n"
                f"Klinik Fenotip ve Bulgular: {phenotypes_str}\n"
                f"Ayırıcı Tanı İpucu: {item['differential_clues']}\n"
                f"Önerilen Testler: {item['recommended_tests']}\n"
                f"Literatür Kaynağı: {item['literature_ref']}"
            )
            emb = self._get_embedding(doc_text)
            collection.add(
                ids=[item["id"]],
                embeddings=[emb],
                documents=[doc_text],
                metadatas=[
                    {
                        "id": item["id"],
                        "disease_name": item["disease_name"],
                        "orpha_code": item["orpha_code"],
                        "gene": item["gene"],
                    }
                ],
            )
        return len(records)

    def retrieve_candidates(self, patient_profile: str, top_k: int = 4) -> Dict[str, Any]:
        collection = self.chroma_client.get_collection(name=self.collection_name)
        query_emb = self._get_embedding(patient_profile)
        total = collection.count()
        return collection.query(
            query_embeddings=[query_emb],
            n_results=min(top_k, max(1, total)),
        )
