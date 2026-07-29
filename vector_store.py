"""
RAG-Based PDF Chatbot - Vector Store & Embedding Engine
Generates vector representations and performs high-speed Cosine Similarity Nearest Neighbor searches over text chunks.
"""

import math
import re
from collections import Counter

class VectorStore:
    def __init__(self):
        self.vocabulary = {}
        self.idf_dict = {}

    def _tokenize(self, text):
        """Extracts normalized word tokens and n-grams from text."""
        words = re.findall(r'\b[a-zA-Z0-9+#.-]+\b', text.lower())
        tokens = [w for w in words if len(w) > 1]
        # Add bigrams for contextual phrase capture
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
        return tokens + bigrams

    def fit_transform_chunks(self, chunks):
        """
        Computes global IDF vocabulary over document chunks 
        and assigns dense/sparse float embedding vectors to each chunk.
        """
        if not chunks:
            return chunks

        # 1. Collect term document frequencies
        doc_count = len(chunks)
        df_counter = Counter()
        chunk_tokens_list = []

        for c in chunks:
            tokens = set(self._tokenize(c["text_content"]))
            chunk_tokens_list.append(self._tokenize(c["text_content"]))
            for t in tokens:
                df_counter[t] += 1

        # 2. Build vocabulary and IDF dict
        self.vocabulary = {term: idx for idx, term in enumerate(df_counter.keys())}
        self.idf_dict = {
            term: math.log((1.0 + doc_count) / (1.0 + df)) + 1.0 
            for term, df in df_counter.items()
        }

        # 3. Generate normalized vector for each chunk
        for i, c in enumerate(chunks):
            tokens = chunk_tokens_list[i]
            tf = Counter(tokens)
            vec = []
            
            for term in self.vocabulary.keys():
                score = tf.get(term, 0) * self.idf_dict[term]
                if score > 0:
                    vec.append((self.vocabulary[term], round(score, 4)))

            c["embedding_vector"] = vec

        return chunks

    def embed_query(self, query_text):
        """Converts user query string into sparse TF-IDF float vector matching vocabulary."""
        tokens = self._tokenize(query_text)
        tf = Counter(tokens)
        vec = []

        for term, term_idx in self.vocabulary.items():
            if term in tf:
                score = tf[term] * self.idf_dict.get(term, 1.0)
                vec.append((term_idx, round(score, 4)))

        return vec

    @staticmethod
    def cosine_similarity(vec1, vec2):
        """Calculates cosine similarity between two sparse vector representations [(idx, val), ...]."""
        if not vec1 or not vec2:
            return 0.0

        dict1 = dict(vec1)
        dict2 = dict(vec2)

        common_indices = set(dict1.keys()).intersection(set(dict2.keys()))
        if not common_indices:
            return 0.0

        dot_product = sum(dict1[idx] * dict2[idx] for idx in common_indices)
        mag1 = math.sqrt(sum(v ** 2 for v in dict1.values()))
        mag2 = math.sqrt(sum(v ** 2 for v in dict2.values()))

        if mag1 == 0 or mag2 == 0:
            return 0.0

        return float(dot_product / (mag1 * mag2))

    def search_similar_chunks(self, query_text, all_chunks, top_k=3, min_similarity=0.05):
        """
        Ranks document chunks by Cosine Similarity against the user query.
        Returns top-K results with match scores.
        """
        if not all_chunks:
            return []

        # Fit vector store if vocabulary is uninitialized
        if not self.vocabulary:
            self.fit_transform_chunks(all_chunks)

        query_vec = self.embed_query(query_text)
        if not query_vec:
            # Fallback simple keyword overlap ranking if vocabulary misaligns
            return self._keyword_fallback_search(query_text, all_chunks, top_k)

        scored_chunks = []
        for c in all_chunks:
            chunk_vec = c.get("embedding_vector", [])
            sim = self.cosine_similarity(query_vec, chunk_vec)
            if sim >= min_similarity:
                c_copy = dict(c)
                c_copy["similarity_score"] = round(sim * 100.0, 1)
                scored_chunks.append(c_copy)

        # Sort descending by similarity score
        scored_chunks.sort(key=lambda x: x["similarity_score"], reverse=True)

        if not scored_chunks:
            return self._keyword_fallback_search(query_text, all_chunks, top_k)

        return scored_chunks[:top_k]

    def _keyword_fallback_search(self, query_text, chunks, top_k):
        """Fallback keyword overlap search."""
        query_words = set(re.findall(r'\w+', query_text.lower()))
        scored = []
        for c in chunks:
            c_words = set(re.findall(r'\w+', c["text_content"].lower()))
            overlap = len(query_words.intersection(c_words))
            if overlap > 0:
                c_copy = dict(c)
                c_copy["similarity_score"] = round((overlap / max(1, len(query_words))) * 100.0, 1)
                scored.append(c_copy)
        scored.sort(key=lambda x: x["similarity_score"], reverse=True)
        return scored[:top_k]
