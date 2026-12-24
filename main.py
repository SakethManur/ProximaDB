"""
proximaDB — Custom HNSW Vector Database & Local RAG Engine in Python

A fully working Vector Database built from scratch in pure Python with a web UI.
Implements HNSW (Hierarchical Navigable Small World), KD-Tree, and Brute Force
search algorithms side-by-side, plus a RAG pipeline powered by a local LLM via Ollama.

Author: Saketh Manur
Email:  manursaketh@gmail.com
GitHub: https://github.com/SakethManur/ProximaDB
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

DIMS = 16  # demo vectors
# Doc embeddings dimension is determined at runtime from Ollama's model output

DistFn = Callable[[List[float], List[float]], float]


# =====================================================================
#  DATA TYPES
# =====================================================================


@dataclass
class VectorItem:
    id: int
    metadata: str
    category: str
    emb: List[float]


@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: List[float]


@dataclass
class Hit:
    id: int
    meta: str
    cat: str
    emb: List[float]
    dist: float


@dataclass
class SearchOut:
    hits: List[Hit]
    us: int
    algo: str
    metric: str


@dataclass
class BenchOut:
    bf_us: int
    kd_us: int
    hnsw_us: int
    n: int


# =====================================================================
#  DISTANCE METRICS
# =====================================================================


def euclidean(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def cosine(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - dot / (math.sqrt(na) * math.sqrt(nb))


def manhattan(a: List[float], b: List[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b))


def get_dist_fn(metric: str) -> DistFn:
    if metric == "cosine":
        return cosine
    if metric == "manhattan":
        return manhattan
    return euclidean


# =====================================================================
#  BRUTE FORCE
# =====================================================================


class BruteForce:
    def __init__(self) -> None:
        self.items: List[VectorItem] = []

    def insert(self, v: VectorItem) -> None:
        self.items.append(v)

    def knn(self, q: List[float], k: int, dist: DistFn) -> List[Tuple[float, int]]:
        if k <= 0:
            return []
        r = [(dist(q, v.emb), v.id) for v in self.items]
        r.sort()
        return r[:k]

    def remove(self, item_id: int) -> None:
        self.items = [v for v in self.items if v.id != item_id]


# =====================================================================
#  KD-TREE
# =====================================================================


@dataclass
class KDNode:
    item: VectorItem
    left: Optional[KDNode] = None
    right: Optional[KDNode] = None


class KDTree:
    def __init__(self, dims: int) -> None:
        self.root: Optional[KDNode] = None
        self.dims = dims

    def _ins(self, n: Optional[KDNode], v: VectorItem, d: int) -> KDNode:
        if n is None:
            return KDNode(item=v)
        ax = d % self.dims
        if v.emb[ax] < n.item.emb[ax]:
            n.left = self._ins(n.left, v, d + 1)
        else:
            n.right = self._ins(n.right, v, d + 1)
        return n

    def _knn(
        self,
        n: Optional[KDNode],
        q: List[float],
        k: int,
        d: int,
        dist: DistFn,
        heap: List[Tuple[float, int]],
    ) -> None:
        if n is None or k <= 0:
            return
        dn = dist(q, n.item.emb)
        # Max-heap simulated with negated (dist, id)
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, -n.item.id))
            if len(heap) > k:
                heapq.heappop(heap)

        ax = d % self.dims
        diff = q[ax] - n.item.emb[ax]
        closer = n.left if diff < 0 else n.right
        farther = n.right if diff < 0 else n.left

        self._knn(closer, q, k, d + 1, dist, heap)
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, d + 1, dist, heap)

    def insert(self, v: VectorItem) -> None:
        self.root = self._ins(self.root, v, 0)

    def knn(self, q: List[float], k: int, dist: DistFn) -> List[Tuple[float, int]]:
        heap: List[Tuple[float, int]] = []
        self._knn(self.root, q, k, 0, dist, heap)
        r = [(-neg_d, -neg_id) for neg_d, neg_id in heap]
        r.sort()
        return r

    def rebuild(self, items: List[VectorItem]) -> None:
        self.root = None
        for v in items:
            self.insert(v)


# =====================================================================
#  HNSW — Hierarchical Navigable Small World
# =====================================================================


@dataclass
class HNSWNode:
    item: VectorItem
    max_lyr: int
    nbrs: List[List[int]] = field(default_factory=list)


class HNSW:
    def __init__(self, m: int = 16, ef_build: int = 200) -> None:
        self.G: Dict[int, HNSWNode] = {}
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(float(m))
        self.top_layer = -1
        self.entry_pt = -1
        self.rng = random.Random(42)

    def _rand_level(self) -> int:
        u = max(self.rng.random(), 1e-12)
        return int(math.floor(-math.log(u) * self.mL))

    def _search_layer(
        self, q: List[float], ep: int, ef: int, lyr: int, dist: DistFn
    ) -> List[Tuple[float, int]]:
        vis = {ep}
        d0 = dist(q, self.G[ep].item.emb)
        cands: List[Tuple[float, int]] = [(d0, ep)]  # min-heap
        found: List[Tuple[float, int]] = [(-d0, -ep)]  # max-heap

        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            if lyr >= len(self.G[cid].nbrs):
                continue
            for nid in self.G[cid].nbrs[lyr]:
                if nid in vis or nid not in self.G:
                    continue
                vis.add(nid)
                nd = dist(q, self.G[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, -nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        res = [(-neg_d, -neg_id) for neg_d, neg_id in found]
        res.sort()
        return res

    @staticmethod
    def _select_nbrs(cands: List[Tuple[float, int]], max_m: int) -> List[int]:
        return [nid for _, nid in cands[:max_m]]

    def insert(self, item: VectorItem, dist: DistFn) -> None:
        item_id = item.id
        lvl = self._rand_level()
        self.G[item_id] = HNSWNode(
            item=item,
            max_lyr=lvl,
            nbrs=[[] for _ in range(lvl + 1)],
        )

        if self.entry_pt == -1:
            self.entry_pt = item_id
            self.top_layer = lvl
            return

        ep = self.entry_pt
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(self.G[ep].nbrs):
                w = self._search_layer(item.emb, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]

        for lc in range(min(self.top_layer, lvl), -1, -1):
            w = self._search_layer(item.emb, ep, self.ef_build, lc, dist)
            max_m = self.M0 if lc == 0 else self.M
            sel = self._select_nbrs(w, max_m)
            self.G[item_id].nbrs[lc] = sel

            for nid in sel:
                if nid not in self.G:
                    continue
                while len(self.G[nid].nbrs) <= lc:
                    self.G[nid].nbrs.append([])
                conn = self.G[nid].nbrs[lc]
                conn.append(item_id)
                if len(conn) > max_m:
                    ds = [
                        (dist(self.G[nid].item.emb, self.G[c].item.emb), c)
                        for c in conn
                        if c in self.G
                    ]
                    ds.sort()
                    self.G[nid].nbrs[lc] = [c for _, c in ds[:max_m]]

            if w:
                ep = w[0][1]

        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_pt = item_id

    def knn(
        self, q: List[float], k: int, ef: int, dist: DistFn
    ) -> List[Tuple[float, int]]:
        if self.entry_pt == -1 or k <= 0:
            return []
        ep = self.entry_pt
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.G[ep].nbrs):
                w = self._search_layer(q, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]
        w = self._search_layer(q, ep, max(ef, k), 0, dist)
        return w[:k]

    def remove(self, item_id: int) -> None:
        if item_id not in self.G:
            return
        del self.G[item_id]
        for nd in self.G.values():
            nd.nbrs = [[x for x in layer if x != item_id] for layer in nd.nbrs]
        if self.entry_pt == item_id:
            if not self.G:
                self.entry_pt = -1
                self.top_layer = -1
            else:
                # Choose node with highest layer as new entry point
                best_id, best_nd = max(
                    self.G.items(), key=lambda kv: kv[1].max_lyr
                )
                self.entry_pt = best_id
                self.top_layer = best_nd.max_lyr

    def get_info(self) -> dict:
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes = []
        edges = []

        for item_id, nd in self.G.items():
            nodes.append(
                {
                    "id": item_id,
                    "metadata": nd.item.metadata,
                    "category": nd.item.category,
                    "maxLyr": nd.max_lyr,
                }
            )
            for lc in range(min(nd.max_lyr + 1, max_l)):
                nodes_per_layer[lc] += 1
                if lc < len(nd.nbrs):
                    for nid in nd.nbrs[lc]:
                        if item_id < nid:
                            edges_per_layer[lc] += 1
                            edges.append({"src": item_id, "dst": nid, "lyr": lc})

        return {
            "topLayer": self.top_layer,
            "nodeCount": len(self.G),
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes,
            "edges": edges,
        }

    def size(self) -> int:
        return len(self.G)


# =====================================================================
#  VECTOR DATABASE  (demo 16D index)
# =====================================================================


class VectorDB:
    def __init__(self, dims: int) -> None:
        self.store: Dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self.mu = threading.Lock()
        self.next_id = 1
        self.dims = dims

    def insert(
        self, meta: str, cat: str, emb: List[float], dist: DistFn
    ) -> int:
        with self.mu:
            v = VectorItem(id=self.next_id, metadata=meta, category=cat, emb=emb)
            self.next_id += 1
            self.store[v.id] = v
            self.bf.insert(v)
            self.kdt.insert(v)
            self.hnsw.insert(v, dist)
            return v.id

    def remove(self, item_id: int) -> bool:
        with self.mu:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.bf.remove(item_id)
            self.hnsw.remove(item_id)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(
        self, q: List[float], k: int, metric: str, algo: str
    ) -> SearchOut:
        with self.mu:
            dfn = get_dist_fn(metric)
            t0 = time.perf_counter_ns()

            if algo == "bruteforce":
                raw = self.bf.knn(q, k, dfn)
            elif algo == "kdtree":
                raw = self.kdt.knn(q, k, dfn)
            else:
                raw = self.hnsw.knn(q, k, 50, dfn)

            us = (time.perf_counter_ns() - t0) // 1000
            hits = []
            for d, item_id in raw:
                item = self.store.get(item_id)
                if item is not None:
                    hits.append(
                        Hit(
                            id=item_id,
                            meta=item.metadata,
                            cat=item.category,
                            emb=item.emb,
                            dist=d,
                        )
                    )
            return SearchOut(hits=hits, us=us, algo=algo, metric=metric)

    def benchmark(self, q: List[float], k: int, metric: str) -> BenchOut:
        with self.mu:
            dfn = get_dist_fn(metric)

            def measure(fn: Callable[[], object]) -> int:
                t = time.perf_counter_ns()
                fn()
                return (time.perf_counter_ns() - t) // 1000

            return BenchOut(
                bf_us=measure(lambda: self.bf.knn(q, k, dfn)),
                kd_us=measure(lambda: self.kdt.knn(q, k, dfn)),
                hnsw_us=measure(lambda: self.hnsw.knn(q, k, 50, dfn)),
                n=len(self.store),
            )

    def all(self) -> List[VectorItem]:
        with self.mu:
            return list(self.store.values())

    def hnsw_info(self) -> dict:
        with self.mu:
            return self.hnsw.get_info()

    def size(self) -> int:
        with self.mu:
            return len(self.store)


# =====================================================================
#  TEXT CHUNKER
# =====================================================================


def chunk_text(
    text: str, chunk_words: int = 250, overlap_words: int = 30
) -> List[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [text]

    chunks: List[str] = []
    step = max(chunk_words - overlap_words, 1)
    for i in range(0, len(words), step):
        end = min(i + chunk_words, len(words))
        chunks.append(" ".join(words[i:end]))
        if end == len(words):
            break
    return chunks


# =====================================================================
#  OLLAMA CLIENT  — wraps local Ollama REST API
#  Install:  https://ollama.com
#  Models:   ollama pull nomic-embed-text
#            ollama pull llama3.2
# =====================================================================


class OllamaClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 11434) -> None:
        self.base_url = f"http://{host}:{port}"
        self.embed_model = "nomic-embed-text"
        self.gen_model = "llama3.2"

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                return resp.status == 200
        except Exception:
            return False

    def embed(self, text: str) -> List[float]:
        payload = json.dumps(
            {"model": self.embed_model, "prompt": text}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                if resp.status != 200:
                    return []
                data = json.loads(resp.read().decode("utf-8"))
                emb = data.get("embedding", [])
                return [float(x) for x in emb]
        except Exception:
            return []

    def generate(self, prompt: str) -> str:
        payload = json.dumps(
            {"model": self.gen_model, "prompt": prompt, "stream": False}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                if resp.status != 200:
                    return "ERROR: Ollama unavailable. Run: ollama serve"
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("response", ""))
        except Exception:
            return "ERROR: Ollama unavailable. Run: ollama serve"


# =====================================================================
#  DOCUMENT DATABASE  — HNSW over real Ollama embeddings
# =====================================================================


class DocumentDB:
    def __init__(self) -> None:
        self.store: Dict[int, DocItem] = {}
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()
        self.mu = threading.Lock()
        self.next_id = 1
        self.dims = 0

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        with self.mu:
            if self.dims == 0:
                self.dims = len(emb)
            item = DocItem(id=self.next_id, title=title, text=text, emb=emb)
            self.next_id += 1
            self.store[item.id] = item
            vi = VectorItem(id=item.id, metadata=title, category="doc", emb=emb)
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)
            return item.id

    def search(
        self, q: List[float], k: int, max_dist: float = 0.7
    ) -> List[Tuple[float, DocItem]]:
        with self.mu:
            if not self.store:
                return []
            raw = (
                self.bf.knn(q, k, cosine)
                if len(self.store) < 10
                else self.hnsw.knn(q, k, 50, cosine)
            )
            out: List[Tuple[float, DocItem]] = []
            for d, item_id in raw:
                if item_id in self.store and d <= max_dist:
                    out.append((d, self.store[item_id]))
            return out

    def remove(self, item_id: int) -> bool:
        with self.mu:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.hnsw.remove(item_id)
            self.bf.remove(item_id)
            return True

    def all(self) -> List[DocItem]:
        with self.mu:
            return list(self.store.values())

    def size(self) -> int:
        with self.mu:
            return len(self.store)

    def get_dims(self) -> int:
        return self.dims


# =====================================================================
#  DEMO DATA  (16D categorical vectors)
# =====================================================================


def load_demo(db: VectorDB) -> None:
    dist = get_dist_fn("cosine")
    # Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
    samples = [
        ("Linked List: nodes connected by pointers", "cs",
         [0.90, 0.85, 0.72, 0.68, 0.12, 0.08, 0.15, 0.10, 0.05, 0.08, 0.06, 0.09, 0.07, 0.11, 0.08, 0.06]),
        ("Binary Search Tree: O(log n) search and insert", "cs",
         [0.88, 0.82, 0.78, 0.74, 0.15, 0.10, 0.08, 0.12, 0.06, 0.07, 0.08, 0.05, 0.09, 0.06, 0.07, 0.10]),
        ("Dynamic Programming: memoization overlapping subproblems", "cs",
         [0.82, 0.76, 0.88, 0.80, 0.20, 0.18, 0.12, 0.09, 0.07, 0.06, 0.08, 0.07, 0.08, 0.09, 0.06, 0.07]),
        ("Graph BFS and DFS: breadth and depth first traversal", "cs",
         [0.85, 0.80, 0.75, 0.82, 0.18, 0.14, 0.10, 0.08, 0.06, 0.09, 0.07, 0.06, 0.10, 0.08, 0.09, 0.07]),
        ("Hash Table: O(1) lookup with collision chaining", "cs",
         [0.87, 0.78, 0.70, 0.76, 0.13, 0.11, 0.09, 0.14, 0.08, 0.07, 0.06, 0.08, 0.07, 0.10, 0.08, 0.09]),
        ("Calculus: derivatives integrals and limits", "math",
         [0.12, 0.15, 0.18, 0.10, 0.91, 0.86, 0.78, 0.72, 0.08, 0.06, 0.07, 0.09, 0.07, 0.08, 0.06, 0.10]),
        ("Linear Algebra: matrices eigenvalues eigenvectors", "math",
         [0.20, 0.18, 0.15, 0.12, 0.88, 0.90, 0.82, 0.76, 0.09, 0.07, 0.08, 0.06, 0.10, 0.07, 0.08, 0.09]),
        ("Probability: distributions random variables Bayes theorem", "math",
         [0.15, 0.12, 0.20, 0.18, 0.84, 0.80, 0.88, 0.82, 0.07, 0.08, 0.06, 0.10, 0.09, 0.06, 0.09, 0.08]),
        ("Number Theory: primes modular arithmetic RSA cryptography", "math",
         [0.22, 0.16, 0.14, 0.20, 0.80, 0.85, 0.76, 0.90, 0.08, 0.09, 0.07, 0.06, 0.08, 0.10, 0.07, 0.06]),
        ("Combinatorics: permutations combinations generating functions", "math",
         [0.18, 0.20, 0.16, 0.14, 0.86, 0.78, 0.84, 0.80, 0.06, 0.07, 0.09, 0.08, 0.06, 0.09, 0.10, 0.07]),
        ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food",
         [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.90, 0.86, 0.78, 0.72, 0.08, 0.06, 0.09, 0.07]),
        ("Sushi: vinegared rice raw fish and nori rolls", "food",
         [0.06, 0.08, 0.07, 0.09, 0.09, 0.06, 0.08, 0.07, 0.86, 0.90, 0.82, 0.76, 0.07, 0.09, 0.06, 0.08]),
        ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food",
         [0.09, 0.07, 0.06, 0.08, 0.08, 0.09, 0.07, 0.06, 0.82, 0.78, 0.90, 0.84, 0.09, 0.07, 0.08, 0.06]),
        ("Tacos: corn tortillas with carnitas salsa and cilantro", "food",
         [0.07, 0.09, 0.08, 0.06, 0.06, 0.07, 0.09, 0.08, 0.78, 0.82, 0.86, 0.90, 0.06, 0.08, 0.07, 0.09]),
        ("Croissant: laminated pastry with buttery flaky layers", "food",
         [0.06, 0.07, 0.10, 0.09, 0.10, 0.06, 0.07, 0.10, 0.85, 0.80, 0.76, 0.82, 0.09, 0.07, 0.10, 0.06]),
        ("Basketball: fast-paced shooting dribbling slam dunks", "sports",
         [0.09, 0.07, 0.08, 0.10, 0.08, 0.09, 0.07, 0.06, 0.08, 0.07, 0.09, 0.06, 0.91, 0.85, 0.78, 0.72]),
        ("Football: tackles touchdowns field goals and strategy", "sports",
         [0.07, 0.09, 0.06, 0.08, 0.09, 0.07, 0.10, 0.08, 0.07, 0.09, 0.08, 0.07, 0.87, 0.89, 0.82, 0.76]),
        ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports",
         [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.09, 0.06, 0.07, 0.08, 0.83, 0.80, 0.88, 0.82]),
        ("Chess: openings endgames tactics strategic board game", "sports",
         [0.25, 0.20, 0.22, 0.18, 0.22, 0.18, 0.20, 0.15, 0.06, 0.08, 0.07, 0.09, 0.80, 0.84, 0.78, 0.90]),
        ("Swimming: butterfly freestyle backstroke Olympic competition", "sports",
         [0.06, 0.08, 0.07, 0.09, 0.08, 0.06, 0.09, 0.07, 0.10, 0.08, 0.06, 0.07, 0.85, 0.82, 0.86, 0.80]),
    ]
    for meta, cat, emb in samples:
        db.insert(meta, cat, emb, dist)


# =====================================================================
#  HTTP SERVER
# =====================================================================


def parse_vec(s: str) -> List[float]:
    v: List[float] = []
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            v.append(float(token))
        except ValueError:
            pass
    return v


def make_handler(
    db: VectorDB,
    doc_db: DocumentDB,
    ollama: OllamaClient,
    index_path: Path,
):
    class VectorDBHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            # Suppress noisy default HTTP logs; server prints clean startup banner
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header(
                "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"
            )
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, data: object, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b""
            if not raw:
                return {}
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

            def param(name: str, default: str = "") -> str:
                vals = params.get(name)
                return vals[0] if vals and vals[0] != "" else default

            if path == "/":
                if not index_path.is_file():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                html = index_path.read_bytes()
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/search":
                q = parse_vec(param("v"))
                if len(q) != DIMS:
                    self._send_json({"error": f"need {DIMS}D vector"})
                    return
                try:
                    k = int(param("k", "5"))
                except ValueError:
                    k = 5
                metric = param("metric", "cosine")
                algo = param("algo", "hnsw")
                out = db.search(q, k, metric, algo)
                self._send_json(
                    {
                        "results": [
                            {
                                "id": h.id,
                                "metadata": h.meta,
                                "category": h.cat,
                                "distance": round(h.dist, 6),
                                "embedding": [round(x, 4) for x in h.emb],
                            }
                            for h in out.hits
                        ],
                        "latencyUs": out.us,
                        "algo": out.algo,
                        "metric": out.metric,
                    }
                )
                return

            if path == "/items":
                items = db.all()
                self._send_json(
                    [
                        {
                            "id": v.id,
                            "metadata": v.metadata,
                            "category": v.category,
                            "embedding": [round(x, 4) for x in v.emb],
                        }
                        for v in items
                    ]
                )
                return

            if path == "/benchmark":
                q = parse_vec(param("v"))
                if len(q) != DIMS:
                    self._send_json({"error": f"need {DIMS}D vector"})
                    return
                try:
                    k = int(param("k", "5"))
                except ValueError:
                    k = 5
                metric = param("metric", "cosine")
                b = db.benchmark(q, k, metric)
                self._send_json(
                    {
                        "bruteforceUs": b.bf_us,
                        "kdtreeUs": b.kd_us,
                        "hnswUs": b.hnsw_us,
                        "itemCount": b.n,
                    }
                )
                return

            if path == "/hnsw-info":
                self._send_json(db.hnsw_info())
                return

            if path == "/doc/list":
                docs = doc_db.all()
                payload = []
                for d in docs:
                    preview = d.text[:120]
                    if len(d.text) > 120:
                        preview += "…"
                    payload.append(
                        {
                            "id": d.id,
                            "title": d.title,
                            "preview": preview,
                            "words": len(d.text.split()),
                        }
                    )
                self._send_json(payload)
                return

            if path == "/status":
                self._send_json(
                    {
                        "ollamaAvailable": ollama.is_available(),
                        "embedModel": ollama.embed_model,
                        "genModel": ollama.gen_model,
                        "docCount": doc_db.size(),
                        "docDims": doc_db.get_dims(),
                        "demoDims": DIMS,
                        "demoCount": db.size(),
                    }
                )
                return

            if path == "/stats":
                self._send_json(
                    {
                        "count": db.size(),
                        "dims": DIMS,
                        "algorithms": ["bruteforce", "kdtree", "hnsw"],
                        "metrics": ["euclidean", "cosine", "manhattan"],
                    }
                )
                return

            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            body = self._read_json_body()

            if path == "/insert":
                meta = str(body.get("metadata", "")).strip()
                cat = str(body.get("category", "")).strip()
                raw_emb = body.get("embedding", [])
                if not isinstance(raw_emb, list):
                    self._send_json({"error": "invalid body"})
                    return
                try:
                    emb = [float(x) for x in raw_emb]
                except (TypeError, ValueError):
                    emb = []
                if not meta or len(emb) != DIMS:
                    self._send_json({"error": "invalid body"})
                    return
                item_id = db.insert(meta, cat, emb, get_dist_fn("cosine"))
                self._send_json({"id": item_id})
                return

            if path == "/doc/insert":
                title = str(body.get("title", "")).strip()
                text = str(body.get("text", "")).strip()
                if not title or not text:
                    self._send_json({"error": "need title and text"})
                    return

                chunks = chunk_text(text, 250, 30)
                ids: List[int] = []
                for i, chunk in enumerate(chunks):
                    emb = ollama.embed(chunk)
                    if not emb:
                        self._send_json(
                            {
                                "error": (
                                    "Ollama unavailable. "
                                    "Install from https://ollama.com then run: "
                                    "ollama pull nomic-embed-text && ollama pull llama3.2"
                                )
                            }
                        )
                        return
                    chunk_title = (
                        f"{title} [{i + 1}/{len(chunks)}]"
                        if len(chunks) > 1
                        else title
                    )
                    ids.append(doc_db.insert(chunk_title, chunk, emb))

                self._send_json(
                    {
                        "ids": ids,
                        "chunks": len(chunks),
                        "dims": doc_db.get_dims(),
                    }
                )
                return

            if path == "/doc/search":
                question = str(body.get("question", "")).strip()
                try:
                    k = int(body.get("k", 3))
                except (TypeError, ValueError):
                    k = 3
                if not question:
                    self._send_json({"error": "need question"})
                    return

                q_emb = ollama.embed(question)
                if not q_emb:
                    self._send_json({"error": "Ollama unavailable"})
                    return

                hits = doc_db.search(q_emb, k)
                self._send_json(
                    {
                        "contexts": [
                            {
                                "id": item.id,
                                "title": item.title,
                                "distance": round(dist_val, 4),
                            }
                            for dist_val, item in hits
                        ]
                    }
                )
                return

            if path == "/doc/ask":
                question = str(body.get("question", "")).strip()
                try:
                    k = int(body.get("k", 3))
                except (TypeError, ValueError):
                    k = 3
                if not question:
                    self._send_json({"error": "need question"})
                    return

                # Step 1: embed the question
                q_emb = ollama.embed(question)
                if not q_emb:
                    self._send_json({"error": "Ollama unavailable"})
                    return

                # Step 2: retrieve top-k relevant chunks
                hits = doc_db.search(q_emb, k)

                # Step 3: build prompt
                ctx = "".join(
                    f"[{i + 1}] {item.title}:\n{item.text}\n\n"
                    for i, (_, item) in enumerate(hits)
                )
                prompt = (
                    "You are a helpful assistant. Answer the user's question directly. "
                    "Use the provided context if it contains relevant information. "
                    "If it doesn't, just use your own general knowledge. "
                    "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
                    "Just answer the question naturally.\n\n"
                    f"Context:\n{ctx}"
                    f"Question: {question}\n\n"
                    "Answer:"
                )

                # Step 4: generate answer
                answer = ollama.generate(prompt)

                # Step 5: return everything
                self._send_json(
                    {
                        "answer": answer,
                        "model": ollama.gen_model,
                        "contexts": [
                            {
                                "id": item.id,
                                "title": item.title,
                                "text": item.text,
                                "distance": round(dist_val, 4),
                            }
                            for dist_val, item in hits
                        ],
                        "docCount": doc_db.size(),
                    }
                )
                return

            self._send_json({"error": "not found"}, status=404)

        def do_DELETE(self) -> None:
            path = urllib.parse.urlparse(self.path).path

            m_demo = re.fullmatch(r"/delete/(\d+)", path)
            if m_demo:
                ok = db.remove(int(m_demo.group(1)))
                self._send_json({"ok": ok})
                return

            m_doc = re.fullmatch(r"/doc/delete/(\d+)", path)
            if m_doc:
                ok = doc_db.remove(int(m_doc.group(1)))
                self._send_json({"ok": ok})
                return

            self._send_json({"error": "not found"}, status=404)

    return VectorDBHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    ollama: Optional[OllamaClient] = None,
) -> Tuple[ThreadingHTTPServer, VectorDB, DocumentDB, OllamaClient]:
    db = VectorDB(DIMS)
    doc_db = DocumentDB()
    ollama_client = ollama if ollama is not None else OllamaClient()
    load_demo(db)

    index_path = Path(__file__).resolve().parent / "index.html"
    handler = make_handler(db, doc_db, ollama_client, index_path)
    server = ThreadingHTTPServer((host, port), handler)
    return server, db, doc_db, ollama_client


def main() -> None:
    parser = argparse.ArgumentParser(description="proximaDB Engine (Python)")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8080")),
        help="Port to listen on (default: 8080 or PORT env var)",
    )
    args = parser.parse_args()

    server, db, _, ollama = create_server("0.0.0.0", args.port)
    ollama_up = ollama.is_available()

    print("=== proximaDB Engine (Python) ===")
    print(f"http://localhost:{args.port}")
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print(
        f"Ollama: {'ONLINE' if ollama_up else 'OFFLINE (install from ollama.com)'}"
    )
    if ollama_up:
        print(
            f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}"
        )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down proximaDB server...")
        server.server_close()


if __name__ == "__main__":
    main()
