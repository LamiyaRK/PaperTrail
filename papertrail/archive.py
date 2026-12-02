"""Archive format: lossless run-length + canonical Huffman for the text layer, DCT-quantised background, FTS5 search."""
import heapq
import io
import json
import sqlite3
import struct
import threading
from collections import Counter

import cv2
import numpy as np


# ---------- run-length ----------
def rle_encode(binary):
    """Row-wise alternating run lengths, starting with a (possibly zero) background run."""
    runs = []
    for row in binary.astype(np.uint8):
        d = np.flatnonzero(np.diff(row)) + 1
        edges = np.concatenate([[0], d, [len(row)]])
        r = np.diff(edges).tolist()
        if row[0] == 1:
            r = [0] + r
        runs.append(r)
    return runs


def rle_decode(runs, width):
    out = np.zeros((len(runs), width), np.uint8)
    for i, r in enumerate(runs):
        pos, v = 0, 0
        for n in r:
            if v:
                out[i, pos:pos + n] = 1
            pos += n; v ^= 1
    return out


# ---------- canonical Huffman over symbols ----------
def huffman_lengths(freq):
    if len(freq) == 1:
        return {next(iter(freq)): 1}
    heap = [(f, i, (s,)) for i, (s, f) in enumerate(freq.items())]
    heapq.heapify(heap)
    depth = Counter()
    k = len(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap); f2, _, b = heapq.heappop(heap)
        for s in a + b:
            depth[s] += 1
        heapq.heappush(heap, (f1 + f2, k, a + b)); k += 1
    return dict(depth)


def canonical_codes(lengths):
    items = sorted(lengths.items(), key=lambda t: (t[1], t[0]))
    code, prev, out = 0, items[0][1], {}
    for s, l in items:
        code <<= (l - prev); prev = l
        out[s] = (code, l); code += 1
    return out


def _bits_from_runs(runs, codes):
    buf, nbits = bytearray(), 0
    acc = 0
    for r in runs:
        for n in r + [-1]:  # -1 = end-of-row marker
            c, l = codes[n]
            acc = (acc << l) | c; nbits += l
            while nbits >= 8:
                nbits -= 8; buf.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits:
        buf.append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf)


def encode_binary_layer(binary):
    runs = rle_encode(binary)
    freq = Counter(n for r in runs for n in r + [-1])
    lengths = huffman_lengths(freq)
    codes = canonical_codes(lengths)
    payload = _bits_from_runs(runs, codes)
    table = json.dumps({str(k): v for k, v in lengths.items()}).encode()
    head = struct.pack(">IIII", binary.shape[0], binary.shape[1], len(table), len(payload))
    return head + table + payload


def decode_binary_layer(blob):
    h, w, lt, lp = struct.unpack(">IIII", blob[:16])
    lengths = {int(k): v for k, v in json.loads(blob[16:16 + lt]).items()}
    codes = {v: k for k, v in canonical_codes(lengths).items()}
    payload = blob[16 + lt:16 + lt + lp]
    bits = np.unpackbits(np.frombuffer(payload, np.uint8))
    out = np.zeros((h, w), np.uint8)
    row, pos, v, cur, ln = 0, 0, 0, 0, 0
    for b in bits:
        cur = (cur << 1) | int(b); ln += 1
        sym = codes.get((cur, ln))
        if sym is None:
            continue
        cur, ln = 0, 0
        if sym == -1:
            row += 1; pos, v = 0, 0
            if row == h:
                break
        else:
            if v:
                out[row, pos:pos + sym] = 1
            pos += sym; v ^= 1
    return out


# ---------- full archive ----------
def pack_document(binary, color_img, background_scale=0.125, jpeg_q=35):
    """Text layer lossless; paper/ink colours as a tiny low-res JPEG. Returns bytes."""
    text = encode_binary_layer(binary)
    small = cv2.resize(color_img, None, fx=background_scale, fy=background_scale, interpolation=cv2.INTER_AREA)
    ok, jb = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    return struct.pack(">II", len(text), len(jb)) + text + jb.tobytes()


def unpack_document(blob):
    lt, lj = struct.unpack(">II", blob[:8])
    binary = decode_binary_layer(blob[8:8 + lt])
    small = cv2.imdecode(np.frombuffer(blob[8 + lt:8 + lt + lj], np.uint8), cv2.IMREAD_COLOR)
    bg = cv2.resize(small, (binary.shape[1], binary.shape[0]), interpolation=cv2.INTER_CUBIC)
    out = bg.astype(np.float32)
    out[binary > 0] = out[binary > 0] * 0.15  # ink darkens the local paper colour
    return binary, np.clip(out, 0, 255).astype(np.uint8)


# ---------- full-text search ----------
def _nfc(t):
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", t).split())


class SearchIndex:
    """Full-text search that tolerates OCR errors: FTS5 trigram index (substring match), NFC-normalised text,
    and a character-trigram-overlap fallback ranking when an exact substring finds nothing."""

    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)  # Flask serves requests on worker threads
        self._lock = threading.Lock()
        self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(name, text, tokenize='trigram')")
        self._texts = {}

    def add(self, name, text):
        text = _nfc(text)
        with self._lock:
            self.db.execute("INSERT INTO docs(name, text) VALUES (?, ?)", (name, text)); self.db.commit()
            self._texts[name] = text

    @staticmethod
    def _grams(s):
        s = s.lower()
        return {s[i:i + 3] for i in range(max(1, len(s) - 2))}

    def search(self, query, limit=10):
        query = _nfc(query)
        if not query:
            return []
        terms = query.split()
        with self._lock:
            if all(len(t) >= 3 for t in terms):
                q = " ".join('"%s"' % t.replace('"', '""') for t in terms)
                rows = self.db.execute("SELECT name, snippet(docs, 1, '[', ']', '…', 8) FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT ?",
                                       (q, limit)).fetchall()
            else:  # trigram index needs >= 3 characters; short queries use a plain substring scan
                rows = [(n, t[:80]) for n, t in self._texts.items() if query.lower() in t.lower()][:limit]
            if rows:
                return rows
            # fuzzy fallback: rank documents by shared character trigrams with the query (survives 1-2 OCR misreads)
            qg = self._grams(query)
            scored = []
            for n, t in self._texts.items():
                best = 0.0
                for w in t.split():
                    g = self._grams(w)
                    best = max(best, len(qg & g) / max(1, len(qg | g)))
                if best >= 0.5:
                    scored.append((best, n, t))
            scored.sort(reverse=True)
            return [(n, "~ " + t[:80]) for _, n, t in scored[:limit]]
