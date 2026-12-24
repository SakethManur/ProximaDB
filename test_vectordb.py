"""Unit and HTTP API integration tests for proximaDB (Python)."""

import json
import random
import threading
import unittest
import urllib.error
import urllib.request

from main import (
    DIMS,
    HNSW,
    BruteForce,
    DocumentDB,
    KDTree,
    OllamaClient,
    VectorDB,
    VectorItem,
    chunk_text,
    cosine,
    create_server,
    euclidean,
    load_demo,
    manhattan,
)


class FakeOllamaClient(OllamaClient):
    """Deterministic offline Ollama stub for API integration testing."""

    def __init__(self, available: bool = True) -> None:
        super().__init__()
        self._available = available

    def is_available(self) -> bool:
        return self._available

    def embed(self, text: str) -> list[float]:
        if not self._available:
            return []
        rng = random.Random(text)
        # Keep deterministic positive components per topic keyword
        base = [0.05] * 32
        low = text.lower()
        if "dynamic" in low or "algorithm" in low or "hnsw" in low:
            for i in range(8):
                base[i] = 0.8 + rng.random() * 0.1
        elif "pizza" in low or "sushi" in low:
            for i in range(8, 16):
                base[i] = 0.8 + rng.random() * 0.1
        else:
            for i in range(16, 24):
                base[i] = 0.5 + rng.random() * 0.2
        return base

    def generate(self, prompt: str) -> str:
        if not self._available:
            return "ERROR: Ollama unavailable. Run: ollama serve"
        return "Stubbed LLM response based on retrieved context."


class TestMetricsAndIndexes(unittest.TestCase):
    def test_distance_metrics(self) -> None:
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        self.assertAlmostEqual(euclidean(a, b), 2.0 ** 0.5, places=6)
        self.assertAlmostEqual(manhattan(a, b), 2.0, places=6)
        self.assertAlmostEqual(cosine(a, b), 1.0, places=6)
        self.assertAlmostEqual(cosine(a, a), 0.0, places=6)
        self.assertEqual(cosine([0.0, 0.0], [1.0, 2.0]), 1.0)

    def test_kdtree_matches_bruteforce_euclidean_and_manhattan(self) -> None:
        rng = random.Random(123)
        bf = BruteForce()
        kdt = KDTree(DIMS)
        for i in range(1, 51):
            emb = [rng.random() for _ in range(DIMS)]
            item = VectorItem(id=i, metadata=f"item-{i}", category="cs", emb=emb)
            bf.insert(item)
            kdt.insert(item)

        q = [rng.random() for _ in range(DIMS)]
        for dist_fn in (euclidean, manhattan):
            bf_res = bf.knn(q, 5, dist_fn)
            kd_res = kdt.knn(q, 5, dist_fn)
            self.assertEqual([x[1] for x in bf_res], [x[1] for x in kd_res])

    def test_hnsw_recall_and_removal(self) -> None:
        db = VectorDB(DIMS)
        load_demo(db)
        self.assertEqual(db.size(), 20)

        q = [0.89, 0.84, 0.75, 0.70] + [0.08] * 12
        bf_out = db.search(q, 5, "cosine", "bruteforce")
        hnsw_out = db.search(q, 5, "cosine", "hnsw")
        self.assertEqual(len(hnsw_out.hits), 5)
        self.assertEqual(bf_out.hits[0].id, hnsw_out.hits[0].id)
        self.assertEqual(hnsw_out.hits[0].cat, "cs")

        # Removing the entry point should leave HNSW searchable and valid
        entry_id = db.hnsw.entry_pt
        self.assertTrue(db.remove(entry_id))
        self.assertFalse(db.remove(entry_id))
        info = db.hnsw_info()
        self.assertEqual(info["nodeCount"], 19)
        post_remove = db.search(q, 3, "cosine", "hnsw")
        self.assertEqual(len(post_remove.hits), 3)

    def test_chunk_text(self) -> None:
        self.assertEqual(chunk_text("   "), [])
        short = "one two three"
        self.assertEqual(chunk_text(short, 250, 30), [short])
        words = " ".join(f"w{i}" for i in range(600))
        chunks = chunk_text(words, chunk_words=250, overlap_words=30)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(len(chunks[0].split()), 250)
        # Overlap check: last 30 words of chunk 0 equal first 30 words of chunk 1
        self.assertEqual(chunks[0].split()[-30:], chunks[1].split()[:30])

    def test_document_db_bruteforce_and_hnsw_paths(self) -> None:
        doc_db = DocumentDB()
        for i in range(12):
            emb = [0.9 if i < 6 else 0.1] * 8 + [0.1 if i < 6 else 0.9] * 8
            doc_db.insert(f"Doc {i}", f"Body {i}", emb)
        self.assertEqual(doc_db.size(), 12)
        self.assertEqual(doc_db.get_dims(), 16)
        hits = doc_db.search([0.9] * 8 + [0.1] * 8, k=3)
        self.assertEqual(len(hits), 3)
        self.assertTrue(all(item.title.startswith("Doc ") for _, item in hits))


class TestHTTPServerAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_ollama = FakeOllamaClient(available=True)
        self.server, self.db, self.doc_db, _ = create_server(
            "127.0.0.1", 0, ollama=self.fake_ollama
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _req(self, method: str, path: str, body: dict | None = None):
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, resp.headers, raw

    def test_root_html_and_cors(self) -> None:
        status, headers, body = self._req("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("proximaDB", body)
        self.assertIn("Saketh Manur", body)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")

        status_opt, headers_opt, _ = self._req("OPTIONS", "/search")
        self.assertEqual(status_opt, 204)
        self.assertEqual(headers_opt.get("Access-Control-Allow-Origin"), "*")

    def test_demo_endpoints_crud_search_benchmark(self) -> None:
        _, _, items_raw = self._req("GET", "/items")
        items = json.loads(items_raw)
        self.assertEqual(len(items), 20)

        _, _, stats_raw = self._req("GET", "/stats")
        stats = json.loads(stats_raw)
        self.assertEqual(stats["count"], 20)
        self.assertEqual(stats["dims"], 16)

        q_vec = ",".join(["0.9"] * 4 + ["0.1"] * 12)
        for algo in ("hnsw", "kdtree", "bruteforce"):
            _, _, s_raw = self._req(
                "GET", f"/search?v={q_vec}&k=3&metric=cosine&algo={algo}"
            )
            s_data = json.loads(s_raw)
            self.assertEqual(len(s_data["results"]), 3)
            self.assertEqual(s_data["results"][0]["category"], "cs")

        _, _, bench_raw = self._req(
            "GET", f"/benchmark?v={q_vec}&k=5&metric=euclidean"
        )
        bench = json.loads(bench_raw)
        self.assertEqual(bench["itemCount"], 20)
        self.assertIn("hnswUs", bench)

        _, _, info_raw = self._req("GET", "/hnsw-info")
        info = json.loads(info_raw)
        self.assertEqual(info["nodeCount"], 20)

        # Insert & delete
        _, _, ins_raw = self._req(
            "POST",
            "/insert",
            {
                "metadata": "Trie prefix tree",
                "category": "cs",
                "embedding": [0.85] * 4 + [0.05] * 12,
            },
        )
        new_id = json.loads(ins_raw)["id"]
        self.assertGreater(new_id, 20)

        _, _, del_raw = self._req("DELETE", f"/delete/{new_id}")
        self.assertTrue(json.loads(del_raw)["ok"])

    def test_document_and_rag_endpoints(self) -> None:
        _, _, status_raw = self._req("GET", "/status")
        st = json.loads(status_raw)
        self.assertTrue(st["ollamaAvailable"])
        self.assertEqual(st["demoCount"], 20)

        _, _, ins_raw = self._req(
            "POST",
            "/doc/insert",
            {
                "title": "Algorithms Notes",
                "text": "Dynamic programming solves overlapping subproblems with memoization.",
            },
        )
        ins = json.loads(ins_raw)
        self.assertEqual(ins["chunks"], 1)
        self.assertEqual(ins["dims"], 32)
        doc_id = ins["ids"][0]

        _, _, list_raw = self._req("GET", "/doc/list")
        docs = json.loads(list_raw)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["title"], "Algorithms Notes")

        _, _, search_raw = self._req(
            "POST",
            "/doc/search",
            {"question": "What is dynamic programming?", "k": 3},
        )
        ctx = json.loads(search_raw)["contexts"]
        self.assertEqual(len(ctx), 1)

        _, _, ask_raw = self._req(
            "POST",
            "/doc/ask",
            {"question": "Explain dynamic programming", "k": 3},
        )
        ask = json.loads(ask_raw)
        self.assertIn("Stubbed LLM response", ask["answer"])
        self.assertEqual(ask["docCount"], 1)
        self.assertEqual(len(ask["contexts"]), 1)

        _, _, del_raw = self._req("DELETE", f"/doc/delete/{doc_id}")
        self.assertTrue(json.loads(del_raw)["ok"])

    def test_error_responses_and_offline_ollama(self) -> None:
        # Bad query vector dimension
        _, _, bad_search = self._req("GET", "/search?v=0.1,0.2&k=3")
        self.assertIn("error", json.loads(bad_search))

        _, _, bad_bench = self._req("GET", "/benchmark?v=0.1,0.2")
        self.assertIn("error", json.loads(bad_bench))

        # Invalid insert payload
        _, _, bad_ins = self._req("POST", "/insert", {"metadata": "x", "embedding": [1.0]})
        self.assertIn("error", json.loads(bad_ins))

        # Missing doc fields
        _, _, bad_doc = self._req("POST", "/doc/insert", {"title": "", "text": ""})
        self.assertIn("error", json.loads(bad_doc))

        # Offline Ollama handling
        self.fake_ollama._available = False
        _, _, status_raw = self._req("GET", "/status")
        self.assertFalse(json.loads(status_raw)["ollamaAvailable"])

        _, _, doc_err = self._req(
            "POST", "/doc/insert", {"title": "Note", "text": "Hello world"}
        )
        self.assertIn("Ollama unavailable", json.loads(doc_err)["error"])

        _, _, ask_err = self._req("POST", "/doc/ask", {"question": "Hi?"})
        self.assertIn("Ollama unavailable", json.loads(ask_err)["error"])

        # Unknown route returns 404
        try:
            self._req("GET", "/nonexistent")
            self.fail("Expected HTTP 404")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 404)


if __name__ == "__main__":
    unittest.main()
