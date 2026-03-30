import argparse
import json
import math
import os
import re
import statistics
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


STOPWORDS = {
    "a", "an", "and", "or", "the", "of", "for", "with", "to", "in",
    "on", "from", "by", "at", "pack", "bags", "bag", "pcs", "pc"
}

ATTRIBUTE_HINTS = {
    "organic", "free", "range", "cage", "large", "extra", "lean", "vanilla", "plain", "greek",
    "skim", "whole", "lactose", "gluten", "low", "fat", "salted", "unsalted", "brown", "white"
}

SIZE_PAT = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>kg|g|l|ml|oz|lb|count|ct)", re.I)
PRICE_PAT = re.compile(r"(-?\d+(?:\.\d+)?)")
_PCT_PAT = re.compile(r'(\d+(?:\.\d+)?)\s*%')


@dataclass
class Candidate:
    search_term: str
    product_name: str
    brand: str = ""
    size: str = ""
    order_index: int = 999
    preferences: str = ""
    list_items: str = ""
    price: str = ""
    store_name: str = ""
    category: str = ""


class ProductFilter:
    def __init__(self, product_index: Optional[Dict[str, Dict[str, Any]]] = None, query_stats: Optional[Dict[str, Dict[str, Any]]] = None):
        self.product_index = product_index or {}
        self.query_stats = query_stats or {}
        self.index_keys = list(self.product_index.keys())
        self.index_tokens = {k: tokenize(k) for k in self.index_keys}
        self.lookup_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        self.weights = {
            "relevance": 0.40,
            "popularity": 0.14,
            "size": 0.08,
            "format": 0.17,
            "store_order": 0.05,
            "personalization": 0.07,
            "price": 0.09,
        }

    def score(self, row: Dict[str, Any]) -> float:
        return self.evaluate(row)["score"]

    def evaluate(self, row: Dict[str, Any]) -> Dict[str, Any]:
        c = Candidate(**{k: row.get(k, "") for k in Candidate.__dataclass_fields__.keys()})
        entry = self.lookup_index_entry(c.search_term)
        matched_variant = self._best_matching_variant(c, entry) if entry else None

        relevance = self.relevance_score(c)
        format_score_value = self.format_score(c, entry, matched_variant)
        rejected = self.should_reject(c, entry, matched_variant, relevance, format_score_value)
        popularity = self.popularity_score(entry, matched_variant)
        size = self.size_score(c, entry)
        store_order = self.store_order_score(c)
        personalization = self.personalization_score(c)
        price = self.price_score(c)

        score = (
            self.weights["relevance"] * relevance
            + self.weights["popularity"] * popularity
            + self.weights["size"] * size
            + self.weights["format"] * format_score_value
            + self.weights["store_order"] * store_order
            + self.weights["personalization"] * personalization
            + self.weights["price"] * price
        )

        if rejected:
            score *= 0.05
        elif relevance < 0.20:
            score *= 0.25

        confidence = clamp(0.60 * relevance + 0.25 * format_score_value + 0.10 * size + 0.05 * popularity, 0.0, 1.0)
        return {
            "score": round(clamp(score, 0.0, 1.0), 4),
            "confidence": round(confidence, 4),
            "rejected": rejected,
            "signals": {
                "relevance": round(relevance, 4),
                "popularity": round(popularity, 4),
                "size": round(size, 4),
                "format": round(format_score_value, 4),
                "store_order": round(store_order, 4),
                "personalization": round(personalization, 4),
                "price": round(price, 4),
            },
        }

    def relevance_score(self, c: Candidate) -> float:
        q_norm = normalized(c.search_term)
        p_norm = normalized(c.product_name)
        q_tokens = tokenize(c.search_term)
        p_tokens = tokenize(c.product_name)

        if not q_tokens or not p_tokens:
            return 0.0

        overlap = len(q_tokens & p_tokens) / max(1, len(q_tokens))
        phrase = 1.0 if q_norm and q_norm in p_norm else 0.0
        fuzzy = token_substring_bonus(q_tokens, p_norm)
        ngram = char_ngram_jaccard(q_norm, p_norm, n=3)
        mismatch = mismatch_terms_penalty(q_tokens, p_tokens)
        score = 0.38 * overlap + 0.22 * phrase + 0.20 * fuzzy + 0.20 * ngram - 0.80 * mismatch
        return clamp(score, 0.0, 1.0)

    def popularity_score(self, entry: Optional[Dict[str, Any]], matched_variant: Optional[Dict[str, Any]] = None) -> float:
        if not entry:
            return 0.5
        if matched_variant:
            rank = numeric_rank(matched_variant.get("rank", 8.0))
        else:
            rank = numeric_rank(entry.get("rank", 8.0))
        return clamp(1.0 - (rank - 1.0) / 19.0, 0.0, 1.0)

    def size_score(self, c: Candidate, entry: Optional[Dict[str, Any]]) -> float:
        observed = parse_size(c.size)
        candidates: List[Tuple[float, str]] = []

        if entry:
            for raw in entry.get("canonical_sizes", []):
                parsed = parse_size(str(raw))
                if parsed:
                    candidates.append(parsed)

        stat = self.query_stats.get(normalized(c.search_term))
        if stat and stat.get("size_median") is not None and stat.get("size_unit"):
            candidates.append((float(stat["size_median"]), str(stat["size_unit"])))

        if not observed or not candidates:
            return 0.5

        best = 0.15
        for canonical in candidates:
            if canonical[1] != observed[1]:
                best = max(best, 0.35)
                continue
            ratio = observed[0] / max(canonical[0], 0.0001)
            if 0.85 <= ratio <= 1.20:
                best = max(best, 1.0)
            elif 0.65 <= ratio <= 1.50:
                best = max(best, 0.70)
            elif 0.50 <= ratio <= 2.00:
                best = max(best, 0.40)
            else:
                best = max(best, 0.15)
        return best

    def format_score(self, c: Candidate, entry: Optional[Dict[str, Any]], matched_variant: Optional[Dict[str, Any]] = None) -> float:
        p = normalized(c.product_name)
        q = normalized(c.search_term)

        if not entry:
            return infer_format_score_from_query(c.search_term, c.product_name)

        if matched_variant:
            tags = matched_variant.get("tags", [])
            exclusions = matched_variant.get("exclusions", [])
        else:
            tags = entry.get("tags", [])
            exclusions = entry.get("exclusions", [])
        tag_hits = count_keyword_hits(tags, p)
        exclusion_hits = count_keyword_hits(exclusions, p)
        attribute_hits = count_keyword_hits(extract_attribute_terms(c.search_term, c.preferences, c.list_items), p)

        score = 0.55
        if tag_hits:
            score += min(0.35, 0.12 * tag_hits)
        if attribute_hits:
            score += min(0.10, 0.04 * attribute_hits)
        if exclusion_hits:
            score -= min(0.80, 0.35 * exclusion_hits)
        if q and q in p:
            score += 0.05

        return clamp(score, 0.0, 1.0)

    def store_order_score(self, c: Candidate) -> float:
        idx = safe_int(c.order_index, 999)
        return 1.0 / (1.0 + math.log1p(max(0, idx)))

    def personalization_score(self, c: Candidate) -> float:
        pref = normalized(c.preferences)
        list_blob = normalized(c.list_items)
        product = normalized(c.product_name)
        search = normalized(c.search_term)
        brand = normalized(c.brand)

        score = 0.45
        if search and search in pref:
            score += 0.18
        if search and search in list_blob:
            score += 0.12
        if brand and brand in pref:
            score += 0.10

        for keyword in ATTRIBUTE_HINTS:
            if keyword in pref and keyword in product:
                score += 0.08

        overlap = len(tokenize(c.product_name) & tokenize(c.preferences))
        score += min(0.10, 0.03 * overlap)
        return clamp(score, 0.0, 1.0)

    def price_score(self, c: Candidate) -> float:
        stat = self.query_stats.get(normalized(c.search_term))
        value = parse_price(c.price)
        if value is None or not stat:
            return 0.5

        median_price = stat.get("price_median")
        if median_price is None or float(median_price) <= 0:
            return 0.5

        median = float(median_price)
        signed_delta = (value - median) / max(0.01, median)
        if signed_delta <= 0:
            return 1.0
        if signed_delta <= 0.10:
            return 0.90
        if signed_delta <= 0.25:
            return 0.70
        if signed_delta <= 0.50:
            return 0.45
        return 0.25

    def should_reject(self, c: Candidate, entry: Optional[Dict[str, Any]], matched_variant: Optional[Dict[str, Any]], relevance: float, format_score_value: float) -> bool:
        q_tokens = tokenize(c.search_term)
        p_tokens = tokenize(c.product_name)
        p_norm = normalized(c.product_name)

        if not q_tokens or not p_tokens:
            return True

        overlap = len(q_tokens & p_tokens) / max(1, len(q_tokens))
        fuzzy = token_substring_bonus(q_tokens, p_norm)
        mismatch = mismatch_terms_penalty(q_tokens, p_tokens)

        exclusion_hits = 0
        tag_hits = 0
        if matched_variant:
            exclusion_hits = count_keyword_hits(matched_variant.get("exclusions", []), p_norm)
            tag_hits = count_keyword_hits(matched_variant.get("tags", []), p_norm)
        elif entry:
            exclusion_hits = count_keyword_hits(entry.get("exclusions", []), p_norm)
            tag_hits = count_keyword_hits(entry.get("tags", []), p_norm)

        if exclusion_hits > 0 and tag_hits == 0 and overlap < 0.60:
            return True
        if mismatch >= 0.45 and overlap < 0.50:
            return True
        if relevance < 0.12 and fuzzy < 0.35:
            return True
        if format_score_value <= 0.05 and overlap < 0.50:
            return True
        return False

    def _best_matching_variant(self, c: Candidate, entry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not entry:
            return None
        variants = entry.get("variants")
        if not variants:
            return None

        p_raw = c.product_name or ""
        p_norm = normalized(p_raw)
        p_pcts = set(_PCT_PAT.findall(p_raw))

        best = None
        best_score = -1e9

        for v in variants:
            score = 0.0
            v_text = v.get("variant_raw", v.get("variant", ""))
            v_pcts = set(_PCT_PAT.findall(v_text))

            if p_pcts and v_pcts:
                best_closeness = 0.0
                for pp in p_pcts:
                    for vp in v_pcts:
                        try:
                            pf, vf = float(pp), float(vp)
                            ratio = min(pf, vf) / max(pf, vf, 0.001)
                            best_closeness = max(best_closeness, ratio)
                        except Exception:
                            pass
                if best_closeness >= 0.95:
                    score += 5.0
                elif best_closeness >= 0.70:
                    score += 2.0
                elif best_closeness >= 0.40:
                    score += 0.5

            v_tokens = tokenize(v_text)
            for t in v_tokens:
                if len(t) > 1 and t in p_norm:
                    score += 1.5

            for exc in v.get("exclusions", []):
                if len(exc) > 1 and exc in p_norm:
                    score -= 3.0

            rank = numeric_rank(v.get("rank", 8))
            score -= rank * 0.001

            if score > best_score:
                best_score = score
                best = v

        return best

    def lookup_index_entry(self, search_term: str) -> Optional[Dict[str, Any]]:
        if not self.product_index:
            return None

        key = normalized(search_term)
        if key in self.lookup_cache:
            return self.lookup_cache[key]

        if key in self.product_index:
            self.lookup_cache[key] = self.product_index[key]
            return self.lookup_cache[key]

        singular = key[:-1] if key.endswith("s") else key
        plural = f"{key}s" if not key.endswith("s") else key
        if singular in self.product_index:
            self.lookup_cache[key] = self.product_index[singular]
            return self.lookup_cache[key]
        if plural in self.product_index:
            self.lookup_cache[key] = self.product_index[plural]
            return self.lookup_cache[key]

        q_tokens = tokenize(key)
        best_key = ""
        best_score = 0.0
        for k in self.index_keys:
            score = jaccard(q_tokens, self.index_tokens[k])
            if score > best_score:
                best_score = score
                best_key = k

        if best_key and best_score >= 0.34:
            self.lookup_cache[key] = self.product_index[best_key]
        else:
            self.lookup_cache[key] = None
        return self.lookup_cache[key]


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%]+", " ", (text or "").lower())).strip()


def tokenize(text: str) -> Set[str]:
    return {t for t in normalized(text).split() if t and t not in STOPWORDS}


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def token_substring_bonus(q_tokens: Set[str], product_norm: str) -> float:
    if not q_tokens:
        return 0.0
    hits = sum(1 for t in q_tokens if t in product_norm)
    return hits / len(q_tokens)


def mismatch_terms_penalty(q_tokens: Set[str], p_tokens: Set[str]) -> float:
    antagonists = {
        "egg": {"noodles", "rolls", "ramen", "waffles"},
        "eggs": {"noodles", "rolls", "ramen", "waffles"},
        "chicken": {"ramen", "broth", "stock", "flavouring"},
        "milk": {"shake", "chocolate"},
        "cheese": {"crackers", "snacks"},
        "yogurt": {"drinks", "beverage"},
    }
    penalty = 0.0
    for q in q_tokens:
        if q in antagonists and p_tokens & antagonists[q]:
            penalty += 0.45
    return min(0.65, penalty)


def parse_size(text: str) -> Optional[Tuple[float, str]]:
    m = SIZE_PAT.search(text or "")
    if not m:
        return None

    value = float(m.group("value"))
    unit = m.group("unit").lower()
    if unit == "kg":
        return value * 1000.0, "g"
    if unit == "l":
        return value * 1000.0, "ml"
    if unit == "lb":
        return value * 453.592, "g"
    if unit == "oz":
        return value * 28.3495, "g"
    return value, unit


def parse_price(text: str) -> Optional[float]:
    if not text:
        return None
    m = PRICE_PAT.search(str(text).replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    a = a.replace(" ", "")
    b = b.replace(" ", "")
    if not a or not b:
        return 0.0
    a_ngrams = to_ngrams(a, n)
    b_ngrams = to_ngrams(b, n)
    return jaccard(a_ngrams, b_ngrams)


def to_ngrams(text: str, n: int) -> Set[str]:
    if not text:
        return set()
    if len(text) < n:
        return {text}
    return {text[i:i + n] for i in range(0, len(text) - n + 1)}


def infer_format_score_from_query(search_term: str, product_name: str) -> float:
    q = normalized(search_term)
    p = normalized(product_name)

    if "egg" in q:
        if any(x in p for x in ["noodles", "rolls", "ramen"]):
            return 0.20
        if any(x in p for x in ["cage", "free", "organic", "large"]):
            return 0.90

    if "cheese" in q:
        if any(x in p for x in ["block", "brick", "bar"]):
            return 1.0
        if any(x in p for x in ["shredded", "slices", "string"]):
            return 0.55

    if "yogurt" in q:
        if any(x in p for x in ["greek", "vanilla", "plain", "2%", "0%", "3%"]):
            return 0.9
        if any(x in p for x in ["drink", "beverage"]):
            return 0.35

    return 0.7


def to_term_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items: List[str] = []
        for v in value:
            items.extend(to_term_list(v))
        return items
    if isinstance(value, tuple) or isinstance(value, set):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text:
        return []
    return [t.strip() for t in re.split(r"[,;|\n]+", text) if t.strip()]


def uniq_terms(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for raw in values:
        n = normalized(raw)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def numeric_rank(value: Any) -> float:
    try:
        rank = float(value)
    except Exception:
        rank = 8.0
    return clamp(rank, 1.0, 100.0)


def normalize_index_entry(raw: Dict[str, Any]) -> Dict[str, Any]:
    tags = uniq_terms(to_term_list(raw.get("acceptable_variants") or raw.get("tags") or raw.get("Tags")))
    exclusions = uniq_terms(to_term_list(raw.get("exclusions") or raw.get("Exclusions")))
    canonical_sizes = [str(x) for x in to_term_list(raw.get("canonical_sizes") or raw.get("canonical_size") or raw.get("size") or raw.get("Size"))]
    category = normalized(str(raw.get("category") or raw.get("Category") or ""))
    rank = numeric_rank(raw.get("popularity_rank") or raw.get("rank") or raw.get("Rank") or 8)
    return {
        "rank": rank,
        "canonical_sizes": canonical_sizes,
        "tags": tags,
        "exclusions": exclusions,
        "category": category,
    }


def merge_index_entries(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    rank = min(numeric_rank(a.get("rank", 8)), numeric_rank(b.get("rank", 8)))
    canonical_sizes = list(dict.fromkeys([*a.get("canonical_sizes", []), *b.get("canonical_sizes", [])]))
    tags = uniq_terms([*a.get("tags", []), *b.get("tags", [])])
    exclusions = uniq_terms([*a.get("exclusions", []), *b.get("exclusions", [])])
    category = a.get("category") or b.get("category") or ""
    return {
        "rank": rank,
        "canonical_sizes": canonical_sizes,
        "tags": tags,
        "exclusions": exclusions,
        "category": category,
    }


def clone_index_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "rank": entry.get("rank", 8.0),
        "canonical_sizes": list(entry.get("canonical_sizes", [])),
        "tags": list(entry.get("tags", [])),
        "exclusions": list(entry.get("exclusions", [])),
        "category": entry.get("category", ""),
    }


def detect_index_key(row: Dict[str, Any]) -> str:
    keys = [
        "search_term", "group", "group_name", "canonical_name", "product", "query", "item",
        "name", "Group", "Group_Name", "Canonical_Name", "Category",
    ]
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def read_xlsx_as_dicts(path: str) -> List[Dict[str, str]]:
    """Read an xlsx file into a list of row dicts using only the standard library."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    col_re = re.compile(r"([A-Z]+)")

    with zipfile.ZipFile(path) as zf:
        # Load shared strings
        strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_tree = ET.parse(zf.open("xl/sharedStrings.xml"))
            for si in ss_tree.findall(".//s:si", ns):
                parts = [t.text or "" for t in si.findall(".//s:t", ns)]
                strings.append("".join(parts))

        # Read rows from sheet1
        sheet = ET.parse(zf.open("xl/worksheets/sheet1.xml"))
        xml_rows = sheet.findall(".//s:sheetData/s:row", ns)

    if not xml_rows:
        return []

    def cell_value(cell: ET.Element) -> str:
        t = cell.get("t", "")
        v_el = cell.find("s:v", ns)
        val = v_el.text if v_el is not None else ""
        if t == "s" and val:
            idx = int(val)
            return strings[idx] if idx < len(strings) else ""
        return val or ""

    def col_index(ref: str) -> int:
        m = col_re.match(ref)
        if not m:
            return 0
        letters = m.group(1)
        idx = 0
        for ch in letters:
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        return idx - 1

    # First row is the header
    headers: List[str] = []
    for c in xml_rows[0].findall("s:c", ns):
        ci = col_index(c.get("r", "A1"))
        while len(headers) <= ci:
            headers.append("")
        headers[ci] = cell_value(c).strip()

    rows: List[Dict[str, str]] = []
    for xml_row in xml_rows[1:]:
        row_dict: Dict[str, str] = {}
        for c in xml_row.findall("s:c", ns):
            ci = col_index(c.get("r", "A1"))
            if ci < len(headers) and headers[ci]:
                row_dict[headers[ci]] = cell_value(c).strip()
        if row_dict:
            rows.append(row_dict)
    return rows


def load_product_index_xlsx(path: str) -> Dict[str, Dict[str, Any]]:
    """Build a product index from an xlsx file."""
    rows = read_xlsx_as_dicts(path)
    index: Dict[str, Dict[str, Any]] = {}

    for row in rows:
        product = (row.get("Product") or "").strip()
        if not product:
            continue

        # Build canonical size from Size_Amount + Size_Unit
        amount = (row.get("Size_Amount") or "").strip()
        unit = (row.get("Size_Unit") or "").strip()
        size_str = f"{amount} {unit}" if amount and unit else ""

        # Combine Tags with Variant so variant terms boost matching
        tags_raw = (row.get("Tags") or "")
        variant = (row.get("Variant") or "")
        combined_tags = ", ".join(t for t in [tags_raw, variant] if t.strip())

        entry_raw: Dict[str, Any] = {
            "rank": row.get("Rank", ""),
            "tags": combined_tags,
            "exclusions": row.get("Exclusions", ""),
            "category": row.get("Category", ""),
            "canonical_sizes": [size_str] if size_str else [],
        }

        entry = normalize_index_entry(entry_raw)

        variant_info = {
            "variant": normalized(variant),
            "variant_raw": variant,
            "rank": entry["rank"],
            "tags": list(entry["tags"]),
            "exclusions": list(entry["exclusions"]),
            "canonical_sizes": list(entry["canonical_sizes"]),
        }

        nk = normalized(product)
        if not nk:
            continue
        if nk in index:
            index[nk] = merge_index_entries(index[nk], entry)
            index[nk].setdefault("variants", []).append(variant_info)
        else:
            index[nk] = entry
            index[nk]["variants"] = [variant_info]

    return index


def load_product_index(product_index_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not product_index_path:
        return {}

    _, ext = os.path.splitext(product_index_path)
    if ext.lower() == ".xlsx":
        return load_product_index_xlsx(product_index_path)

    with open(product_index_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    index: Dict[str, Dict[str, Any]] = {}

    if isinstance(data, dict):
        for key, value in data.items():
            if not isinstance(value, dict):
                continue
            nk = normalized(str(key))
            if not nk:
                continue
            entry = normalize_index_entry(value)
            if nk in index:
                index[nk] = merge_index_entries(index[nk], entry)
            else:
                index[nk] = entry
        return index

    if isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue

            entry = normalize_index_entry(row)
            targets: List[str] = []
            key = detect_index_key(row)
            if key:
                targets.append(key)

            aliases = to_term_list(row.get("aliases") or row.get("alias") or row.get("synonyms") or row.get("Synonyms"))
            targets.extend(aliases)

            for target in targets:
                nk = normalized(target)
                if not nk:
                    continue
                if nk in index:
                    index[nk] = merge_index_entries(index[nk], entry)
                else:
                    index[nk] = clone_index_entry(entry)
        return index

    raise ValueError("Product index JSON must be an object or a list of row objects.")


def extract_attribute_terms(search_term: str, preferences: str, list_items: str) -> List[str]:
    merged = normalized(f"{search_term} {preferences} {list_items}")
    found: Set[str] = set()
    for token in tokenize(merged):
        if token in ATTRIBUTE_HINTS or re.fullmatch(r"\d+%", token):
            found.add(token)
    return sorted(found)


def count_keyword_hits(keywords: Iterable[str], text_norm: str) -> int:
    hits = 0
    for keyword in keywords:
        k = normalized(str(keyword))
        if k and k in text_norm:
            hits += 1
    return hits


def build_query_stats(rows: Iterable[Dict[str, Any]], max_samples_per_query: int = 500) -> Dict[str, Dict[str, Any]]:
    price_samples: Dict[str, List[float]] = defaultdict(list)
    size_samples: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    counts: Dict[str, int] = defaultdict(int)

    for row in rows:
        if not isinstance(row, dict):
            continue

        query = normalized(str(row.get("search_term", "")))
        if not query:
            continue

        counts[query] += 1

        if len(price_samples[query]) < max_samples_per_query:
            price = parse_price(str(row.get("price", "")))
            if price is not None:
                price_samples[query].append(price)

        parsed_size = parse_size(str(row.get("size", "")))
        if parsed_size:
            unit = parsed_size[1]
            if len(size_samples[query][unit]) < max_samples_per_query:
                size_samples[query][unit].append(parsed_size[0])

    stats: Dict[str, Dict[str, Any]] = {}
    for query in counts.keys():
        entry: Dict[str, Any] = {
            "count": counts[query],
            "price_median": None,
            "size_median": None,
            "size_unit": None,
        }

        prices = price_samples.get(query, [])
        if prices:
            entry["price_median"] = statistics.median(prices)

        units = size_samples.get(query, {})
        if units:
            best_unit, values = max(units.items(), key=lambda kv: len(kv[1]))
            if values:
                entry["size_unit"] = best_unit
                entry["size_median"] = statistics.median(values)

        stats[query] = entry

    return stats


def group_sorted_results(rows: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[normalized(str(row.get("search_term", "")))].append(row)
    for query in grouped.keys():
        grouped[query].sort(key=lambda x: x.get("score", 0.0), reverse=True)
    return grouped


def apply_llm_gate(grouped: Dict[str, List[Dict[str, Any]]], llm_topk: int, score_threshold: float, margin_threshold: float) -> int:
    llm_count = 0
    for rows in grouped.values():
        if not rows:
            continue
        top_score = float(rows[0].get("score", 0.0))
        second_score = float(rows[1].get("score", 0.0)) if len(rows) > 1 else 0.0
        margin = top_score - second_score
        top_confidence = float(rows[0].get("confidence", 0.0))
        confident = top_score >= score_threshold and margin >= margin_threshold and top_confidence >= 0.78 and not bool(rows[0].get("rejected", False))
        budget = 0 if confident else min(llm_topk, len(rows))

        for i, row in enumerate(rows):
            send = i < budget
            row["send_to_llm"] = send
            if send:
                llm_count += 1
    return llm_count


def run_json_file(
    input_path: str,
    query: str = "",
    limit: int = 20,
    product_index_path: Optional[str] = None,
    keep_per_query: int = 20,
    llm_topk: int = 5,
    score_threshold: float = 0.82,
    margin_threshold: float = 0.08,
    output_json: str = "",
) -> None:
    with open(input_path, "r", encoding="utf-8-sig") as f:
        rows = json.load(f)

    if not isinstance(rows, list):
        raise ValueError("Input JSON must be an array of objects.")

    query_norm = normalized(query)
    filtered_rows: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if query_norm and normalized(str(row.get("search_term", ""))) != query_norm:
            continue
        filtered_rows.append(row)

    product_index = load_product_index(product_index_path)
    query_stats = build_query_stats(filtered_rows)
    filt = ProductFilter(product_index=product_index, query_stats=query_stats)

    evaluated: List[Dict[str, Any]] = []
    rejected_count = 0
    for row in filtered_rows:
        result = filt.evaluate(row)
        out = dict(row)
        out["score"] = result["score"]
        out["confidence"] = result["confidence"]
        out["rejected"] = result["rejected"]
        out["signals"] = result["signals"]
        out["send_to_llm"] = False
        if out["rejected"]:
            rejected_count += 1
        evaluated.append(out)

    grouped_full = group_sorted_results(evaluated)

    pre_ranked: List[Dict[str, Any]] = []
    for rows_for_query in grouped_full.values():
        pre_ranked.extend(rows_for_query[:keep_per_query])

    grouped_preranked = group_sorted_results(pre_ranked)
    llm_count = apply_llm_gate(grouped_preranked, llm_topk=llm_topk, score_threshold=score_threshold, margin_threshold=margin_threshold)

    final_rows: List[Dict[str, Any]] = []
    for rows_for_query in grouped_preranked.values():
        final_rows.extend(rows_for_query)
    final_rows.sort(key=lambda x: x.get("score", 0.0), reverse=True)

    print(f"Loaded rows: {len(rows)}")
    if query:
        print(f"Filtered by search_term: {query}")
    print(f"Matched rows: {len(filtered_rows)}")
    print(f"Rejected rows: {rejected_count}")
    print(f"Kept after pre-rank cap: {len(final_rows)}")
    print(f"Candidates flagged for LLM: {llm_count}")
    print(f"Top {min(limit, len(final_rows))} results by score:\n")

    for i, row in enumerate(final_rows[:limit], 1):
        signals = row.get("signals", {})
        llm_flag = "Y" if row.get("send_to_llm", False) else "N"
        reject_flag = "Y" if row.get("rejected", False) else "N"
        print(
            f"{i:>3}. {row.get('score', 0.0):.4f} | conf={row.get('confidence', 0.0):.4f} | "
            f"llm={llm_flag} | rej={reject_flag} | rel={signals.get('relevance', 0.0):.3f} | "
            f"fmt={signals.get('format', 0.0):.3f} | {row.get('search_term', '')} | "
            f"{row.get('product_name', '')} | {row.get('store_name', '')} | {row.get('price', '')}"
        )

    if output_json:
        payload = {
            "summary": {
                "loaded_rows": len(rows),
                "matched_rows": len(filtered_rows),
                "rejected_rows": rejected_count,
                "kept_rows": len(final_rows),
                "llm_candidates": llm_count,
                "query": query,
            },
            "results": final_rows,
        }
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nSaved results: {output_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score and pre-filter grocery product rows from a JSON file.")
    parser.add_argument("input_json", help="Path to a JSON file containing an array of product row objects.")
    parser.add_argument("--query", default="", help="Optional exact search_term filter.")
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of rows to print.")
    parser.add_argument("--product-index", default="", help="Optional path to product index JSON or XLSX.")
    parser.add_argument("--keep-per-query", type=int, default=20, help="Maximum candidates kept per query before LLM gating.")
    parser.add_argument("--llm-topk", type=int, default=5, help="Maximum candidates sent to LLM for uncertain queries.")
    parser.add_argument("--score-threshold", type=float, default=0.82, help="High-confidence top score threshold.")
    parser.add_argument("--margin-threshold", type=float, default=0.08, help="High-confidence margin threshold between rank 1 and 2.")
    parser.add_argument("--output-json", default="", help="Optional path to save scored results as JSON.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.limit < 1:
        raise ValueError("--limit must be >= 1")
    if args.keep_per_query < 1:
        raise ValueError("--keep-per-query must be >= 1")
    if args.llm_topk < 0:
        raise ValueError("--llm-topk must be >= 0")
    if not 0.0 <= args.score_threshold <= 1.0:
        raise ValueError("--score-threshold must be in [0, 1]")
    if not 0.0 <= args.margin_threshold <= 1.0:
        raise ValueError("--margin-threshold must be in [0, 1]")

    run_json_file(
        input_path=args.input_json,
        query=args.query,
        limit=args.limit,
        product_index_path=args.product_index or None,
        keep_per_query=args.keep_per_query,
        llm_topk=args.llm_topk,
        score_threshold=args.score_threshold,
        margin_threshold=args.margin_threshold,
        output_json=args.output_json,
    )