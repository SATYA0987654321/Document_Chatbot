import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config


QA_PROMPT = PromptTemplate.from_template(
    """You are a helpful document question-answering assistant.
Answer the user's question using ONLY the context provided below.
If the answer is not present in the context, respond clearly with:
"I could not find this information in the uploaded documents."
Do not use outside knowledge, and do not guess or make up facts.
When possible, mention the source document name and page number.

Context:
{context}

Question: {question}

Answer:"""
)


NOT_FOUND_PHRASES = (
    "could not find this information in the uploaded documents",
    "not present in the uploaded documents",
    "not mentioned in the uploaded documents",
    "does not provide specific details",
    "does not contain information about",
)


def is_not_found_response(answer: str) -> bool:
    """Return True when the LLM indicates the answer is missing from context."""
    lower = (answer or "").lower()
    return any(phrase in lower for phrase in NOT_FOUND_PHRASES)


def clean_text(text: str) -> str:
    """Normalize excessive whitespace while preserving paragraph breaks."""
    if not text:
        return ""
    # Normalize Windows/Mac line endings and collapse horizontal whitespace per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.replace("\r\n", "\n").splitlines()]
    normalized = "\n".join(lines)
    # Collapse 3 or more consecutive newlines into a single paragraph break
    cleaned = re.sub(r"\n{3,}", "\n\n", normalized)
    return cleaned.strip()


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline for PDF documents."""

    def __init__(
        self,
        vector_store_dir: str = config.VECTOR_STORE_FOLDER,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
        top_k: int = config.TOP_K,
        embedding_model_name: str = config.EMBEDDING_MODEL,
        llm_provider: str = config.LLM_PROVIDER,
    ):
        self.vector_store_dir = vector_store_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.embedding_model_name = embedding_model_name
        self.llm_provider = llm_provider.lower()

        os.makedirs(self.vector_store_dir, exist_ok=True)
        self.manifest_path = os.path.join(self.vector_store_dir, "documents.json")

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # Lazy-loaded heavy models so app startup stays fast
        self._embeddings = None
        self._vector_store = None
        self._gemini_llm = None
        self._local_tokenizer = None
        self._local_model = None
        self._local_is_seq2seq = False

        self.documents_manifest: Dict[str, dict] = self._load_manifest()

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Load the Sentence Transformers embedding model on first use."""
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    @property
    def vector_store(self) -> Optional[FAISS]:
        """Load existing FAISS index from disk if available."""
        if self._vector_store is None:
            index_file = os.path.join(self.vector_store_dir, "index.faiss")
            if os.path.exists(index_file):
                self._vector_store = FAISS.load_local(
                    self.vector_store_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
        return self._vector_store

    def _load_manifest(self) -> Dict[str, dict]:
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save_manifest(self) -> None:
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.documents_manifest, f, indent=2)

    def get_uploaded_documents(self) -> List[dict]:
        """Return metadata for all indexed PDF documents."""
        return list(self.documents_manifest.values())

    def clear_knowledge_base(self) -> None:
        """Remove the FAISS index and document manifest."""
        self._vector_store = None
        self.documents_manifest = {}
        for filename in os.listdir(self.vector_store_dir):
            if filename == ".gitkeep":
                continue
            path = os.path.join(self.vector_store_dir, filename)
            if os.path.isfile(path):
                os.remove(path)

    def extract_pdf_pages(self, pdf_path: str) -> Tuple[List[Document], int]:
        """Extract cleaned text per page from a PDF file."""
        filename = os.path.basename(pdf_path)
        reader = PdfReader(pdf_path)

        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise ValueError("PDF is password-protected.")
            except Exception as exc:
                raise ValueError("PDF is password-protected and cannot be read.") from exc

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise ValueError("The PDF contains 0 pages.")

        page_documents: List[Document] = []
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = clean_text(raw_text)
            if cleaned:
                page_documents.append(
                    Document(
                        page_content=cleaned,
                        metadata={"source": filename, "page": page_idx},
                    )
                )

        if not page_documents:
            raise ValueError(
                "No extractable text found. The PDF may be empty or a scanned image."
            )

        return page_documents, total_pages

    def split_documents(self, page_documents: List[Document]) -> List[Document]:
        """Split page-level documents into smaller overlapping chunks."""
        chunks = self.text_splitter.split_documents(page_documents)
        for idx, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", 0)
            chunk.metadata["chunk_id"] = f"{source}_p{page}_c{idx}"
        return chunks

    def process_pdfs(self, pdf_paths: List[str]) -> dict:
        """Process one or more PDF files and store their embeddings in FAISS."""
        start_time = time.perf_counter()
        processed_files = []
        failed_files = []
        all_new_chunks: List[Document] = []
        all_new_ids: List[str] = []

        for pdf_path in pdf_paths:
            filename = os.path.basename(pdf_path)
            try:
                page_docs, total_pages = self.extract_pdf_pages(pdf_path)
                chunks = self.split_documents(page_docs)

                if not chunks:
                    raise ValueError("No text chunks could be created from this PDF.")

                # Remove older chunks if the same filename is uploaded again
                if filename in self.documents_manifest and self.vector_store is not None:
                    old_ids = self.documents_manifest[filename].get("chunk_ids", [])
                    if old_ids:
                        self.vector_store.delete(old_ids)

                chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
                all_new_chunks.extend(chunks)
                all_new_ids.extend(chunk_ids)

                self.documents_manifest[filename] = {
                    "filename": filename,
                    "pages": total_pages,
                    "pages_with_text": len(page_docs),
                    "chunks": len(chunks),
                    "chunk_ids": chunk_ids,
                }
                processed_files.append(
                    {
                        "filename": filename,
                        "pages": total_pages,
                        "chunks": len(chunks),
                    }
                )
            except Exception as exc:
                failed_files.append({"filename": filename, "error": str(exc)})

        if all_new_chunks:
            if self.vector_store is None:
                self._vector_store = FAISS.from_documents(
                    all_new_chunks, self.embeddings, ids=all_new_ids
                )
            else:
                self._vector_store.add_documents(all_new_chunks, ids=all_new_ids)

            self._vector_store.save_local(self.vector_store_dir)
            self._save_manifest()

        elapsed_time = time.perf_counter() - start_time
        return {
            "processed": processed_files,
            "failed": failed_files,
            "total_chunks_added": len(all_new_chunks),
            "processing_time": round(elapsed_time, 4),
        }

    def retrieve_chunks(
        self, query: str, top_k: Optional[int] = None
    ) -> Tuple[List[Tuple[Document, float]], float]:
        """Retrieve the top-k most similar chunks and their cosine similarity scores."""
        if self.vector_store is None:
            return [], 0.0

        k = top_k or self.top_k
        start_time = time.perf_counter()
        results_with_l2 = self.vector_store.similarity_search_with_score(query, k=k)
        retrieval_time = time.perf_counter() - start_time

        # With unit-normalized embeddings, squared L2 distance d^2 = 2 - 2*cos(theta)
        scored_results: List[Tuple[Document, float]] = []
        for doc, l2_distance in results_with_l2:
            similarity = float(np.clip(1.0 - (float(l2_distance) / 2.0), 0.0, 1.0))
            scored_results.append((doc, similarity))

        return scored_results, retrieval_time

    def _format_context(self, retrieved: List[Tuple[Document, float]]) -> str:
        blocks = []
        for doc, _ in retrieved:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            blocks.append(f"[Source: {source}, Page {page}]\n{doc.page_content}")
        return "\n\n".join(blocks)

    def _generate_with_gemini(self, prompt_text: str) -> str:
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env file or switch LLM_PROVIDER to 'ollama' or 'local'."
            )
        if self._gemini_llm is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            self._gemini_llm = ChatGoogleGenerativeAI(
                model=config.GEMINI_MODEL,
                google_api_key=config.GEMINI_API_KEY,
                temperature=0.1,
            )
        response = self._gemini_llm.invoke(prompt_text)
        content = response.content
        if isinstance(content, list):
            return " ".join(str(part) for part in content).strip()
        return str(content).strip()

    def _generate_with_ollama(self, prompt_text: str) -> str:
        url = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/generate"
        payload = {
            "model": config.OLLAMA_MODEL,
            "prompt": prompt_text,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {config.OLLAMA_BASE_URL}. "
                "Make sure Ollama is running and the model is pulled."
            ) from exc

    def _load_local_model(self) -> None:
        if self._local_model is not None:
            return
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        model_name = config.LOCAL_LLM_MODEL
        model_config = AutoConfig.from_pretrained(model_name)
        self._local_tokenizer = AutoTokenizer.from_pretrained(model_name)

        if getattr(model_config, "is_encoder_decoder", False):
            self._local_is_seq2seq = True
            self._local_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        else:
            self._local_is_seq2seq = False
            self._local_model = AutoModelForCausalLM.from_pretrained(model_name)

    def _generate_with_local_llm(self, prompt_text: str) -> str:
        import torch

        self._load_local_model()
        tokenizer = self._local_tokenizer
        model = self._local_model

        if self._local_is_seq2seq:
            inputs = tokenizer(
                prompt_text, return_tensors="pt", truncation=True, max_length=1024
            )
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=200, do_sample=False
                )
            return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        # Causal LM (e.g., Qwen2.5-0.5B-Instruct): apply chat template if supported
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            messages = [{"role": "user", "content": prompt_text}]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = prompt_text

        inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=2048)
        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_tokens = outputs[0][input_length:]
        return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    def warm_up(self) -> None:
        """Preload embedding and local LLM models before timing queries."""
        _ = self.embeddings
        if self.llm_provider == "local":
            self._load_local_model()

    def generate_answer(self, prompt_text: str) -> Tuple[str, float]:
        """Generate an answer using the configured LLM provider."""
        start_time = time.perf_counter()

        if self.llm_provider == "gemini":
            answer = self._generate_with_gemini(prompt_text)
        elif self.llm_provider == "ollama":
            answer = self._generate_with_ollama(prompt_text)
        elif self.llm_provider == "local":
            answer = self._generate_with_local_llm(prompt_text)
        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{self.llm_provider}'. "
                "Use 'gemini', 'ollama', or 'local'."
            )

        generation_time = time.perf_counter() - start_time
        return answer, generation_time

    def answer_question(self, question: str, top_k: Optional[int] = None) -> dict:
        """Retrieve relevant document chunks and generate a grounded answer."""
        cleaned_question = clean_text(question)
        if not cleaned_question:
            raise ValueError("Please enter a valid question.")

        if self.vector_store is None:
            return {
                "answer": "Please upload and process at least one PDF document before asking questions.",
                "sources": [],
                "retrieved_chunks": [],
                "retrieval_time": 0.0,
                "generation_time": 0.0,
                "total_time": 0.0,
            }

        retrieved, retrieval_time = self.retrieve_chunks(cleaned_question, top_k=top_k)
        if not retrieved:
            return {
                "answer": "I could not find this information in the uploaded documents.",
                "sources": [],
                "retrieved_chunks": [],
                "retrieval_time": round(retrieval_time, 4),
                "generation_time": 0.0,
                "total_time": round(retrieval_time, 4),
            }

        context_text = self._format_context(retrieved)
        prompt_text = QA_PROMPT.format(context=context_text, question=cleaned_question)
        answer, generation_time = self.generate_answer(prompt_text)

        sources = []
        seen_refs = set()
        retrieved_chunks = []

        for doc, score in retrieved:
            source_name = doc.metadata.get("source", "Unknown")
            page_num = doc.metadata.get("page", 0)
            chunk_id = doc.metadata.get("chunk_id", "")

            retrieved_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source": source_name,
                    "page": page_num,
                    "score": round(score, 4),
                    "text": doc.page_content,
                }
            )

            ref_key = (source_name, page_num)
            if ref_key not in seen_refs:
                seen_refs.add(ref_key)
                snippet = doc.page_content[:220]
                if len(doc.page_content) > 220:
                    snippet += "..."
                sources.append(
                    {
                        "source": source_name,
                        "page": page_num,
                        "score": round(score, 4),
                        "snippet": snippet,
                    }
                )

        # Hide source citations when the model states the answer was not found
        if is_not_found_response(answer):
            sources_to_display = []
        else:
            sources_to_display = sources

        total_time = retrieval_time + generation_time
        return {
            "answer": answer,
            "sources": sources_to_display,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_time": round(retrieval_time, 4),
            "generation_time": round(generation_time, 4),
            "total_time": round(total_time, 4),
        }
