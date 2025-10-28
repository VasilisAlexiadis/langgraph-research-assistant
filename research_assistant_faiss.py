# research_assistant_faiss.py
import os
import json
import pickle
import hashlib
import sqlite3
import time
import requests
from typing import List, Dict, Any, Optional

import numpy as np
import faiss

from duckduckgo_search import DDGS
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
import ollama
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()


# ==============================
#           MODELS
# ==============================

class ResearchState(BaseModel):
    topic: str
    user_id: str = "default"
    subtopics: List[str] = Field(default_factory=list)
    search_queries: List[str] = Field(default_factory=list)
    search_results: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    analyzed_content: Dict[str, str] = Field(default_factory=dict)
    final_report: str = ""
    current_step: str = ""
    research_depth: str = "standard"  # quick, standard, deep
    memory_context: Dict[str, Any] = Field(default_factory=dict)


# ==============================
#     MEMORY (SQLite + FAISS)
# ==============================

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

class ResearchMemory:
    """
    Hybrid memory:
      - SQLite: sessions + findings (text)
      - FAISS + pickle: vector store for semantic recall (content embeddings)
    """
    def __init__(
        self,
        db_path="research_memory.db",
        faiss_index_path="faiss.index",
        faiss_meta_path="faiss_meta.pkl",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.db_path = db_path
        self.faiss_index_path = faiss_index_path
        self.faiss_meta_path = faiss_meta_path

        # Init SQLite
        self._init_database()

        # Init embeddings + FAISS store (384-dim for MiniLM-L6-v2)
        self.embedder = SentenceTransformer(embedding_model_name)
        self.dimension = 384
        self.index = None  # faiss.Index
        self.meta: Dict[int, Dict[str, Any]] = {}  # row_id -> metadata
        self._load_or_create_vector_store()

    # ---------- SQLite ----------
    def _init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS research_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                topic TEXT,
                subtopics TEXT,
                report_preview TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS research_findings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                subtopic TEXT,
                content_hash TEXT,
                content TEXT,
                source_url TEXT,
                confidence_score REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES research_sessions (id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id TEXT PRIMARY KEY,
                preferred_depth TEXT DEFAULT 'standard',
                trusted_sources TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    def get_user_preferences(self, user_id: str) -> Dict[str, Any]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT preferred_depth, trusted_sources FROM user_preferences WHERE user_id = ?",
            (user_id,),
        )
        row = cursor.fetchone()
        conn.close()
        if row:
            return {
                "preferred_depth": row[0],
                "trusted_sources": row[1].split(",") if row[1] else [],
            }
        return {"preferred_depth": "standard", "trusted_sources": []}

    def save_research_session(self, state: ResearchState):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO research_sessions (user_id, topic, subtopics, report_preview)
            VALUES (?, ?, ?, ?)
            """,
            (
                state.user_id,
                state.topic,
                json.dumps(state.subtopics),
                (state.final_report or "")[:500],
            ),
        )
        session_id = cursor.lastrowid

        # Save findings and index in FAISS
        for subtopic, content in state.analyzed_content.items():
            content_hash = _sha256(content)
            cursor.execute(
                """
                INSERT INTO research_findings
                (session_id, subtopic, content_hash, content, source_url, confidence_score)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, subtopic, content_hash, content, None, 0.8),
            )
            # Add to vector store
            self.add_to_vector_store(
                text=content,
                metadata={
                    "session_id": session_id,
                    "topic": state.topic,
                    "subtopic": subtopic,
                    "hash": content_hash,
                },
            )

        conn.commit()
        conn.close()

        # Persist FAISS after each session
        self._save_vector_store()

    def get_related_research(self, topic: str, user_id: str, limit: int = 3):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT topic, subtopics, report_preview, created_at
            FROM research_sessions
            WHERE user_id = ? AND topic LIKE ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (user_id, f"%{topic}%", limit),
        )
        rows = cursor.fetchall()
        conn.close()

        results = []
        for t, subs, preview, created in rows:
            try:
                subtopics = json.loads(subs)
            except Exception:
                subtopics = []
            results.append(
                {"topic": t, "subtopics": subtopics, "preview": preview, "date": created}
            )
        return results

    # ---------- FAISS ----------
    def _load_or_create_vector_store(self):
        """
        Loads FAISS index + metadata if present; otherwise creates a fresh index.
        We use cosine similarity: normalize vectors then IndexFlatIP.
        """
        if os.path.exists(self.faiss_index_path) and os.path.exists(self.faiss_meta_path):
            try:
                self.index = faiss.read_index(self.faiss_index_path)
                with open(self.faiss_meta_path, "rb") as f:
                    self.meta = pickle.load(f)
                # Ensure index dimensions match
                if self.index.d != self.dimension:
                    raise ValueError("Stored FAISS index dimension mismatch")
                return
            except Exception as e:
                print(f"[FAISS] Load failed, creating fresh index. Reason: {e}")

        # Fresh index
        self.index = faiss.IndexFlatIP(self.dimension)
        self.meta = {}

    def _save_vector_store(self):
        try:
            faiss.write_index(self.index, self.faiss_index_path)
            with open(self.faiss_meta_path, "wb") as f:
                pickle.dump(self.meta, f)
        except Exception as e:
            print(f"[FAISS] Save failed: {e}")

    def _embed(self, texts: List[str]) -> np.ndarray:
        """
        Returns L2-normalized embeddings (float32) for cosine similarity via inner product.
        """
        embs = self.embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        embs = embs.astype("float32")
        # Normalize to unit length
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
        return embs / norms

    def add_to_vector_store(self, text: str, metadata: Dict[str, Any]):
        vec = self._embed([text])
        # assign id = current size
        row_id = self.index.ntotal
        self.index.add(vec)  # adds one vector
        self.meta[row_id] = metadata

    def search_similar(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        q = self._embed([query])
        D, I = self.index.search(q, top_k)  # cosine similarity (since vectors are normalized)
        hits = []
        for idx, score in zip(I[0], D[0]):
            if idx == -1:
                continue
            md = self.meta.get(int(idx))
            if not md:
                continue
            hits.append({"score": float(score), **md})
        return hits


# ==============================
#        WEB / SCRAPER
# ==============================

# class InternetResearch:
#     def __init__(self):
#         self.session = requests.Session()
#         self.session.headers.update(
#             {
#                 "User-Agent": (
#                     "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
#                     "AppleWebKit/537.36 (KHTML, like Gecko) "
#                     "Chrome/123.0.0.0 Safari/537.36"
#                 )
#             }
#         )

#     def search_web(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
#         """
#         DDG free search with a few quick retries to soften 202/301 rate-limit bursts.
#         """
#         for attempt in range(3):
#             try:
#                 with DDGS() as ddgs:
#                     results = list(ddgs.text(query, max_results=max_results))
#                 cleaned = []
#                 for r in results:
#                     cleaned.append(
#                         {
#                             "title": r.get("title", ""),
#                             "url": r.get("href", "") or r.get("link", ""),
#                             "snippet": r.get("body", ""),
#                         }
#                     )
#                 return cleaned
#             except Exception as e:
#                 print(f"[search_web] Error (attempt {attempt+1}/3): {e}")
#                 time.sleep(2 * (attempt + 1))  # 2s, 4s, 6s backoff
#         return []

#     def fetch_page_content(self, url: str, timeout: int = 15) -> Optional[str]:
#         try:
#             r = self.session.get(url, timeout=timeout)
#             r.raise_for_status()

#             soup = BeautifulSoup(r.content, "html.parser")
#             for tag in soup(["script", "style", "noscript"]):
#                 tag.decompose()

#             main = (
#                 soup.find("main")
#                 or soup.find("article")
#                 or soup.find("div", class_=["content", "main", "post", "entry-content"])
#             )
#             text = (main or soup).get_text(separator="\n", strip=True)

#             lines = (line.strip() for line in text.splitlines())
#             chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
#             cleaned = " ".join(chunk for chunk in chunks if chunk)

#             return cleaned[:7000] if cleaned else None

#         except requests.exceptions.RequestException as e:
#             print(f"[fetch_page_content] Request error for {url}: {e}")
#         except Exception as e:
#             print(f"[fetch_page_content] Parse error for {url}: {e}")
#         return None

#     def intelligent_search(
#         self, topic: str, subtopics: List[str], depth: str = "standard"
#     ) -> Dict[str, List[Dict[str, Any]]]:
#         cfg = {
#             "quick": {"max_results": 3, "fetch": False},
#             "standard": {"max_results": 5, "fetch": True},
#             "deep": {"max_results": 8, "fetch": True},
#         }[depth]

#         def dedupe(res: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
#             seen = set()
#             out = []
#             for r in res:
#                 u = r.get("url")
#                 if u and u not in seen:
#                     seen.add(u)
#                     out.append(r)
#             return out

#         main_queries = [
#             f"{topic} overview 2024",
#             f"latest developments {topic}",
#         ]

#         search_results: Dict[str, List[Dict[str, Any]]] = {}

#         all_main = []
#         for q in main_queries:
#             all_main.extend(self.search_web(q, cfg["max_results"]))
#         search_results["main_topic"] = dedupe(all_main)[: cfg["max_results"]]

#         for s in subtopics:
#             qs = [f"{s} {topic}", f"{s} recent developments"]
#             tmp = []
#             for q in qs:
#                 tmp.extend(self.search_web(q, 3))
#             search_results[s] = dedupe(tmp)[:3]

#         if cfg["fetch"]:
#             for cat, items in search_results.items():
#                 for r in items:
#                     content = self.fetch_page_content(r.get("url", ""))
#                     r["full_content"] = content if content else r.get("snippet", "")

#         return search_results


# ==============================
#        WEB / SCRAPER
# ==============================
import random
from urllib.parse import quote_plus

# ==============================
#        WEB / SCRAPER
# ==============================
import random
from urllib.parse import quote_plus

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
ARXIV_API = "http://export.arxiv.org/api/query"

class InternetResearch:
    def __init__(self):
        self.session = requests.Session()
        self.user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
            "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
        ]
        self._rotate_ua()

    def _rotate_ua(self):
        self.session.headers.update({"User-Agent": random.choice(self.user_agents)})

    # ---------- Primary: DDG JSON with backoff ----------
    def _ddg_json(self, query: str, max_results: int) -> List[Dict[str, str]]:
        results: List[Dict[str, str]] = []
        base_delay = 2.0
        for attempt in range(4):  # 2s,4s,8s,12s + jitter
            try:
                self._rotate_ua()
                with DDGS() as ddgs:
                    rows = list(ddgs.text(
                        query,
                        max_results=max_results,
                        region="wt-wt",
                        safesearch="moderate",
                        timelimit=None,
                    ))
                for r in rows:
                    url = r.get("href") or r.get("link") or ""
                    if not url:
                        continue
                    results.append({
                        "title": r.get("title", ""),
                        "url": url,
                        "snippet": r.get("body", ""),
                    })
                if results:
                    return results
            except Exception as e:
                print(f"[ddg_json] attempt {attempt+1}/4 error: {e}")
            delay = base_delay * (2 ** attempt) + random.uniform(0.0, 1.25)
            time.sleep(delay)
        return results  # possibly empty

    # ---------- Fallback 1: DDG HTML ----------
    def _ddg_html(self, query: str, max_results: int) -> List[Dict[str, str]]:
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        try:
            self._rotate_ua()
            r = self.session.get(url, timeout=20)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            out: List[Dict[str, str]] = []
            for res in soup.select(".result__body"):
                a = res.select_one("a.result__a")
                if not a or not a.get("href"):
                    continue
                title = a.get_text(" ", strip=True)
                link = a["href"]
                snippet_el = res.select_one(".result__snippet")
                snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
                out.append({"title": title, "url": link, "snippet": snippet})
                if len(out) >= max_results:
                    break
            return out
        except Exception as e:
            print(f"[ddg_html] error: {e}")
            return []

    # ---------- Fallback 2: Wikipedia API ----------
    def _wikipedia(self, query: str, max_results: int) -> List[Dict[str, str]]:
        try:
            params = {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": max_results,
            }
            self._rotate_ua()
            r = self.session.get(WIKIPEDIA_API, params=params, timeout=15)
            r.raise_for_status()
            data = r.json()
            out: List[Dict[str, str]] = []
            for item in data.get("query", {}).get("search", []):
                title = item.get("title", "")
                url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                snippet = BeautifulSoup(item.get("snippet", ""), "html.parser").get_text(" ", strip=True)
                out.append({"title": f"Wikipedia: {title}", "url": url, "snippet": snippet})
            return out
        except Exception as e:
            print(f"[wikipedia] error: {e}")
            return []

    # ---------- Fallback 3: arXiv (scholarly) ----------
    def _arxiv(self, query: str, max_results: int) -> List[Dict[str, str]]:
        try:
            params = {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
            }
            self._rotate_ua()
            r = self.session.get(ARXIV_API, params=params, timeout=20)
            r.raise_for_status()
            # ultra-simple parse (avoid xml libs): get <entry><title> and <id>
            text = r.text
            out: List[Dict[str, str]] = []
            entries = text.split("<entry>")
            for e in entries[1:]:
                # title
                t1 = e.find("<title>")
                t2 = e.find("</title>")
                title = e[t1+7:t2].strip() if t1 != -1 and t2 != -1 else "arXiv paper"
                # id (link)
                i1 = e.find("<id>")
                i2 = e.find("</id>")
                link = e[i1+4:i2].strip() if i1 != -1 and i2 != -1 else ""
                # summary (optional)
                s1 = e.find("<summary>")
                s2 = e.find("</summary>")
                snippet = e[s1+9:s2].strip() if s1 != -1 and s2 != -1 else ""
                out.append({"title": f"arXiv: {title}", "url": link, "snippet": snippet})
                if len(out) >= max_results:
                    break
            return out
        except Exception as e:
            print(f"[arxiv] error: {e}")
            return []

    # ---------- Public method ----------
    def search_web(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        # 1) DDG JSON
        res = self._ddg_json(query, max_results)
        if res:
            return res

        print("[search_web] JSON empty/throttled, trying DDG HTML…")
        res = self._ddg_html(query, max_results)
        if res:
            return res

        print("[search_web] DDG HTML empty, trying Wikipedia API…")
        res = self._wikipedia(query, max_results)
        if res:
            return res

        print("[search_web] Wikipedia empty, trying arXiv API…")
        return self._arxiv(query, max_results)

    def fetch_page_content(self, url: str, timeout: int = 15) -> Optional[str]:
        try:
            self._rotate_ua()
            r = self.session.get(url, timeout=timeout)
            r.raise_for_status()

            soup = BeautifulSoup(r.content, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()

            main = (
                soup.find("main")
                or soup.find("article")
                or soup.find("div", class_=["content", "main", "post", "entry-content"])
            )
            text = (main or soup).get_text(separator="\n", strip=True)
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            cleaned = " ".join(chunk for chunk in chunks if chunk)
            return cleaned[:7000] if cleaned else None

        except requests.exceptions.RequestException as e:
            print(f"[fetch_page_content] Request error for {url}: {e}")
        except Exception as e:
            print(f"[fetch_page_content] Parse error for {url}: {e}")
        return None

    def intelligent_search(
        self, topic: str, subtopics: List[str], depth: str = "standard"
    ) -> Dict[str, List[Dict[str, Any]]]:
        cfg = {
            "quick": {"max_results": 3, "fetch": False},
            "standard": {"max_results": 5, "fetch": True},
            "deep": {"max_results": 8, "fetch": True},
        }[depth]

        def dedupe(res: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            seen = set()
            out = []
            for r in res:
                u = r.get("url")
                if u and u not in seen:
                    seen.add(u)
                    out.append(r)
            return out

        def pause():
            time.sleep(0.8 + random.uniform(0.0, 0.9))  # light jitter

        # main topic
        main_queries = [
            f"{topic} overview 2024",
            f"latest developments {topic}",
        ]
        search_results: Dict[str, List[Dict[str, Any]]] = {}

        all_main = []
        for q in main_queries:
            all_main.extend(self.search_web(q, cfg["max_results"]))
            pause()
        search_results["main_topic"] = dedupe(all_main)[: cfg["max_results"]]

        # subtopics (cap to 3 to reduce calls under throttling)
        subtopics = subtopics[:3] if len(subtopics) > 3 else subtopics
        for s in subtopics:
            tmp = []
            for q in [f"{s} {topic}", f"{s} recent developments"]:
                tmp.extend(self.search_web(q, 3))
                pause()
            search_results[s] = dedupe(tmp)[:3]

        if cfg["fetch"]:
            for cat, items in search_results.items():
                for r in items:
                    content = self.fetch_page_content(r.get("url", ""))
                    r["full_content"] = content if content else r.get("snippet", "")

        return search_results



# ==============================
#          LLM HELPER
# ==============================

def llm_call(prompt: str, system_prompt: str = "", context: str = "") -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if context:
        messages.append({"role": "system", "content": f"Context:\n{context}"})
    messages.append({"role": "user", "content": prompt})

    model = os.getenv("OLLAMA_MODEL") or "llama3.2"
    try:
        resp = ollama.chat(model=model, messages=messages)
        return resp["message"]["content"]
    except Exception as e:
        print(f"[llm_call] LLM error: {e}")
        return "LLM unavailable. Please check Ollama is running and the model is pulled."


# ==============================
#         GRAPH NODES
# ==============================

memory = ResearchMemory()
net = InternetResearch()

def initialize_research(state: ResearchState) -> ResearchState:
    print("🎯 Initializing research…")
    prefs = memory.get_user_preferences(state.user_id)
    if state.research_depth == "standard":
        state.research_depth = prefs.get("preferred_depth", "standard")

    # keyword-related previous sessions
    prev = memory.get_related_research(state.topic, state.user_id)
    state.memory_context["previous_research"] = prev

    # 🔎 semantic recall: fetch similar content from FAISS
    similar = memory.search_similar(state.topic, top_k=5)
    state.memory_context["semantic_similar"] = similar

    state.current_step = "initialized"
    return state

def analyze_topic_with_memory(state: ResearchState) -> ResearchState:
    print("🔍 Analyzing topic…")

    ctx_lines = []
    prev = state.memory_context.get("previous_research") or []
    if prev:
        ctx_lines.append("Previous related research (keyword):")
        for p in prev:
            ctx_lines.append(f"- {p['topic']}: {p['preview']}")

    sem = state.memory_context.get("semantic_similar") or []
    if sem:
        ctx_lines.append("\nSemantically similar past findings:")
        for hit in sem[:3]:
            ctx_lines.append(
                f"- score={hit['score']:.2f} | topic={hit.get('topic')} "
                f"| subtopic={hit.get('subtopic')} | hash={hit.get('hash')}"
            )

    prev_ctx = "\n".join(ctx_lines)

    prompt = (
        f"Analyze the research topic: {state.topic}\n\n"
        "Break it into 3–5 key subtopics worth researching next.\n\n"
        "Return ONLY a JSON array of strings."
    )

    out = llm_call(prompt, "You are a senior research analyst.", prev_ctx)

    try:
        subs = json.loads(out)
        if not isinstance(subs, list):
            raise ValueError("Not a list")
        subs = [str(s).strip() for s in subs if str(s).strip()]
    except Exception:
        subs = [ln.strip("-• ").strip() for ln in out.splitlines() if ln.strip()]
        if len(subs) > 5:
            subs = subs[:5]

    state.subtopics = subs
    state.current_step = "topic_analyzed"
    return state

def conduct_internet_research(state: ResearchState) -> ResearchState:
    print("🌐 Searching the web…")
    state.search_queries = [state.topic] + state.subtopics
    state.search_results = net.intelligent_search(
        state.topic, state.subtopics, state.research_depth
    )
    state.current_step = "research_completed"
    return state

def analyze_search_results(state: ResearchState) -> ResearchState:
    print("📊 Analyzing results…")
    analyses: Dict[str, str] = {}
    for subtopic, results in state.search_results.items():
        if not results:
            continue
        ctx = f"Search results for {subtopic}:\n\n"
        for i, r in enumerate(results[:3], start=1):
            ctx += (
                f"Result {i}:\n"
                f"Title: {r.get('title','')}\n"
                f"Content: {(r.get('full_content') or r.get('snippet',''))[:1200]}\n\n"
            )
        prompt = (
            f"Analyze the search results for: {subtopic}\n\n"
            "Extract key insights, important facts, and recent developments.\n"
            "Focus on:\n- Main findings\n- Supporting evidence\n- Differing perspectives\n- Notable recent updates\n\n"
            "Write 300–400 words."
        )
        analyses[subtopic] = llm_call(
            prompt,
            "You are an expert research analyst. Synthesize accurately and objectively.",
            ctx,
        )

    state.analyzed_content = analyses
    state.current_step = "analysis_completed"
    return state

def generate_comprehensive_report(state: ResearchState) -> ResearchState:
    print("📝 Generating report…")
    analysis_ctx = "\n\n".join([f"## {k}\n{v}" for k, v in state.analyzed_content.items()])

    sources_ctx = "Sources consulted:\n"
    for cat, items in state.search_results.items():
        if not items:
            continue
        sources_ctx += f"\n{cat}:\n"
        for r in items[:2]:
            sources_ctx += f"- {r.get('title','')}: {r.get('url','')}\n"

    prompt = (
        f"Create a detailed research report on '{state.topic}'.\n\n"
        "Include:\n"
        "1) Executive Summary\n2) Background\n3) Key Findings (by theme)\n"
        "4) Analysis / Discussion\n5) Conclusions\n6) Recommendations / Outlook\n7) Limitations\n\n"
        "Incorporate the analysis content faithfully.\n"
    )

    state.final_report = llm_call(
        prompt,
        "You are a professional research writer. Produce a clear, structured, evidence-based report.",
        analysis_ctx + "\n\n" + sources_ctx,
    )

    # persist to SQLite + FAISS
    memory.save_research_session(state)
    state.current_step = "report_completed"
    return state


# ==============================
#          GRAPH PIPE
# ==============================

graph = StateGraph(ResearchState)
graph.add_node("initialize", initialize_research)
graph.add_node("analyze_topic", analyze_topic_with_memory)
graph.add_node("internet_research", conduct_internet_research)
graph.add_node("analyze_results", analyze_search_results)
graph.add_node("generate_report", generate_comprehensive_report)

graph.set_entry_point("initialize")
graph.add_edge("initialize", "analyze_topic")
graph.add_edge("analyze_topic", "internet_research")
graph.add_edge("internet_research", "analyze_results")
graph.add_edge("analyze_results", "generate_report")
graph.add_edge("generate_report", END)

research_assistant = graph.compile()


# ==============================
#           RUNNER
# ==============================

def run_enhanced_research(topic: str, user_id: str = "default", depth: str = "standard"):
    print(f"🚀 Starting research on: {topic}")
    print(f"👤 User: {user_id} | 🔧 Depth: {depth}")
    print("=" * 70)

    initial_state = ResearchState(topic=topic, user_id=user_id, research_depth=depth)

    # LangGraph often expects/returns dicts; convert both ways.
    try:
        input_payload = initial_state.model_dump()  # Pydantic v2
    except AttributeError:
        input_payload = initial_state.dict()        # Pydantic v1

    result = research_assistant.invoke(input_payload)

    # Defensive rehydration to Pydantic model
    if isinstance(result, ResearchState):
        final_state = result
    elif isinstance(result, dict):
        final_state = ResearchState(**result)
    else:
        try:
            final_state = ResearchState(**dict(result))
        except Exception:
            raise TypeError(f"Unexpected graph return type: {type(result)}")

    print("\n" + "=" * 70)
    print("✅ RESEARCH COMPLETED")
    print("=" * 70)
    print(f"📖 Topic: {final_state.topic}")
    print(f"🔍 Subtopics: {final_state.subtopics}")
    print(f"🌐 Sources fetched: {sum(len(v) for v in final_state.search_results.values())}")
    print(f"💾 Saved to DB: research_memory.db (and FAISS index + meta files)")
    print("\n📊 FINAL REPORT (first 1200 chars):")
    print((final_state.final_report or "")[:1200])

    print("\n🔗 SAMPLE SOURCES:")
    for cat, items in final_state.search_results.items():
        if not items:
            continue
        print(f"\n[{cat}]")
        for r in items[:2]:
            print(f" - {r.get('title','')}\n   {r.get('url','')}")

    print("\n🔁 Semantic recall examples used this run:")
    for hit in (final_state.memory_context.get("semantic_similar") or [])[:3]:
        print(f" - score={hit['score']:.2f} | topic={hit.get('topic')} | subtopic={hit.get('subtopic')}")

    return final_state


if __name__ == "__main__":
    print("🚀 Starting script…")
    topics = [
        "AI in healthcare diagnostics 2024",
        "Sustainable energy storage solutions",
        "Quantum computing practical applications",
    ]
    for topic in topics:
        print(f"▶ Running research on: {topic}")
        _ = run_enhanced_research(topic, user_id="researcher_1", depth="standard")
        print("\n" + "=" * 80 + "\n")
        # time.sleep(10)  # uncomment to ease DDG rate-limits
