import os
import pickle
import numpy as np
import torch
import faiss
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.decomposition import PCA
import nltk

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

class BM25Search:
    def __init__(self, companies: List[Dict[str, Any]]):
        self.companies = companies
        self.ids = [c.get('id', str(i)) for i, c in enumerate(companies)]
        self.texts = [c.get('full_text_for_embedding', '') for c in companies]
        self.tokenized_corpus = [self._tokenize(doc) for doc in tqdm(self.texts, desc="BM25 tokenization", disable=True)]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _tokenize(self, text: str) -> List[str]:
        if not text: return []
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text.lower())
        except:
            return text.lower().split()

    def search(self, query: str, top_k: int = 200) -> List[Tuple[str, float]]:
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = [(self.ids[idx], float(scores[idx])) for idx in top_indices if scores[idx] > 0]
        return results

class CompressedSemanticSearch:
    def __init__(self, companies: List[Dict[str, Any]], model_name: str = "all-MiniLM-L6-v2", compress_dim: Optional[int] = 128,
                 use_ivf: bool = True, nlist: int = 1000, nprobe: int = 10, index_path: Optional[str] = "compressed.index",
                 metadata_path: Optional[str] = "compressed_meta.pkl", use_gpu: bool = True, batch_size: int = 64):
        self.companies = companies
        self.model_name = model_name
        self.compress_dim = compress_dim
        self.use_ivf = use_ivf
        self.nlist = nlist
        self.nprobe = nprobe
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.use_gpu = use_gpu and faiss.get_num_gpus() > 0
        self.batch_size = batch_size

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)
        self.orig_dim = self.model.get_sentence_embedding_dimension()

        self.pca = None
        if index_path and os.path.exists(index_path) and metadata_path and os.path.exists(metadata_path):
            self._load_index()
        else:
            self._build_index()

    def _build_index(self):
        texts = [c.get("full_text_for_embedding", "") for c in self.companies]
        ids = [c.get("id", str(i)) for i, c in enumerate(self.companies)]
        embeddings = self._encode_batch(texts)
        embeddings = np.ascontiguousarray(embeddings)

        if self.compress_dim:
            self.pca = PCA(n_components=self.compress_dim, whiten=False)
            embeddings = self.pca.fit_transform(embeddings).astype(np.float32)
            embeddings = np.ascontiguousarray(embeddings)

        faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        
        if self.use_ivf and len(embeddings) > 10000:
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)
            index.nprobe = self.nprobe
        else:
            index = faiss.IndexHNSWFlat(dim, 16)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 64

        index.add(embeddings)
        if self.use_gpu:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)

        self.index = index
        self.ids = ids
        self.dim = dim
        self._save_index()

    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i+self.batch_size]
            with torch.no_grad():
                emb = self.model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
            all_embeddings.append(emb)
        return np.vstack(all_embeddings).astype(np.float32)

    def _save_index(self):
        index_to_save = faiss.index_gpu_to_cpu(self.index) if self.use_gpu else self.index
        faiss.write_index(index_to_save, self.index_path)
        with open(self.metadata_path, "wb") as f:
            pickle.dump({"ids": self.ids, "dim": self.dim, "pca": self.pca, "orig_dim": self.orig_dim, "compress_dim": self.compress_dim}, f)

    def _load_index(self):
        index = faiss.read_index(self.index_path)
        with open(self.metadata_path, "rb") as f:
            meta = pickle.load(f)
        self.ids, self.dim, self.pca, self.orig_dim, self.compress_dim = meta["ids"], meta["dim"], meta["pca"], meta["orig_dim"], meta["compress_dim"]
        if self.use_gpu:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        self.index = index

    def search(self, query: str, top_k: int = 200) -> List[Tuple[str, float]]:
        q_emb = self.model.encode(query, convert_to_numpy=True).astype(np.float32).reshape(1, -1)
        if self.pca: q_emb = self.pca.transform(q_emb)
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb, top_k)
        return [(self.ids[idx], float(score)) for score, idx in zip(scores[0], indices[0]) if idx != -1]

class CrossEncoderReranker:
    def __init__(self, companies: List[Dict[str, Any]], model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size: int = 32):
        self.companies = companies
        self.company_dict = {c.get('id', str(i)): c for i, c in enumerate(companies)}
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=self.device)

    def rerank(self, query: str, candidates: List[Tuple[str, float]], top_n: int = 10) -> List[Tuple[str, float]]:
        if not candidates: return []
        pairs, valid_ids = [], []
        for doc_id, _ in candidates:
            company = self.company_dict.get(doc_id)
            if not company: continue
            text = company.get('full_text_for_embedding', '') or company.get('description', '')
            pairs.append([query, text])
            valid_ids.append(doc_id)
        if not pairs: return []
        
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        results = [(valid_ids[i], float(scores[i])) for i in range(len(valid_ids))]
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]

class Fusion:
    @staticmethod
    def reciprocal_rank_fusion(rankings: List[List[Tuple[str, float]]], k: int = 60, top_n: int = 100) -> List[Tuple[str, float]]:
        rrf_scores = {}
        for rank_list in rankings:
            for rank, (doc_id, _) in enumerate(rank_list):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
        sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:top_n]