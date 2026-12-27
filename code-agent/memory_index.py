"""
memory_index.py - 持久化增量向量索引与混合检索引擎（Hybrid Retrieval）

核心职责（对齐 docs/Update_MEmory.md）：
1. 派生索引维护：以 Markdown 记忆文件为唯一事实源，用 SHA-256 指纹做增量 Embedding 同步与原子落盘；
2. 索引失效校验：检测 version / provider / model / dimension 变化或文件损坏时自动重建，禁止跨模型混算；
3. 混合检索打分：L2 归一化余弦相似度（Exact Search）+ 轻量词法匹配融合，配合阈值门禁过滤无关记忆；
4. 优雅降级与可观测：Embedding 或索引同步失败时自动回退关键词检索，输出不含正文/向量/密钥的检索指标。
5. 查询先确定向量维度，兼容同名模型的输出维度变化；索引/查询只归一化一次，扫描使用点积。
"""

import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# 索引结构版本号：当 Embedding 文本拼装格式或 JSON 结构变更时递增，自动触发旧索引重建
INDEX_VERSION = 1
EMBED_BATCH_SIZE = 32

# 清洗历史消息中注入的 <recalled_memory>...</recalled_memory> 标签块，彻底阻断回声污染
_RECALLED_BLOCK_RE = re.compile(
    r"<recalled_memory>.*?</recalled_memory>\s*(?:User request:\s*)?",
    re.DOTALL,
)

# 过滤常见高噪音停用词，防止单个无意义虚词抬高关键词得分
_STOP_WORDS = {
    "the", "and", "for", "with", "this", "that", "from", "have", "will",
    "are", "was", "were", "not", "but", "can", "you", "your", "our",
    "use", "using", "into", "about", "please", "help", "code", "file",
    "帮我", "请问", "这个", "那个", "一个", "一下", "可以", "怎么", "什么", "需要",
}


def strip_recalled_memory(text: str) -> str:
    """剥离历史消息中已注入的 recalled_memory 标签块，还原纯净用户提问。"""
    # 例: "<recalled_memory>...</recalled_memory>\n\nUser request:\n晚上好" -> "晚上好"
    return _RECALLED_BLOCK_RE.sub("", text).strip()


def build_embedding_text(record: dict) -> str:
    """按确定性格式拼接单条记忆的完整检索文本（name / type / description / body）。"""
    # 例: {"name": "py-style", "type": "user", "description": "...", "body": "..."} -> 固定四段文本
    name = " ".join(str(record.get("name", "")).split())
    mem_type = " ".join(str(record.get("type", "")).split())
    desc = " ".join(str(record.get("description", "")).split())
    body = str(record.get("body", "")).strip()
    return f"name: {name}\ntype: {mem_type}\ndescription: {desc}\nbody:\n{body}"


def compute_content_hash(text: str) -> str:
    """计算文本的 SHA-256 十六进制指纹，用于增量检测记忆文件是否发生变化。"""
    # 例: compute_content_hash("hello") -> "2cf24dba5fb0a30e..." (64位十六进制串)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(vec: List[float]) -> Optional[List[float]]:
    """校验数值向量并单位化；非法类型、零向量、非有限值均返回 None。"""
    if not isinstance(vec, (list, tuple)) or not vec:
        return None

    clean: List[float] = []
    for value in vec:
        # JSON 中的 null、字符串、布尔值及嵌套对象都不是合法数值分量。
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            component = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(component):
            return None
        clean.append(component)

    # 先缩放再计算范数，避免超大 / 超小分量平方溢出或下溢。
    scale = max(abs(value) for value in clean)
    if scale == 0.0:
        return None
    scaled = [value / scale for value in clean]
    norm = math.sqrt(sum(value * value for value in scaled))
    if norm <= 0.0 or not math.isfinite(norm):
        return None
    return [value / norm for value in scaled]


def _normalized_dot(vec_a: List[float], vec_b: List[float]) -> float:
    """仅供已通过校验、L2 归一化的向量调用，避免逐条扫描时重复归一化。"""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(0.0, min(1.0, dot))


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """公共接口：支持原始向量，返回截断余弦相似度 max(0, cos(a, b))。"""
    norm_a = l2_normalize(vec_a)
    norm_b = l2_normalize(vec_b)
    if norm_a is None or norm_b is None:
        raise ValueError("Cannot compute cosine similarity for invalid or zero vector")
    return _normalized_dot(norm_a, norm_b)


def tokenize_keywords(text: str) -> Set[str]:
    """提取查询文本中的去重英文标识符与中文词元（去除停用词）。"""
    # 例: "用 python 写二分查找 STYLE_OK" -> {"python", "style_ok", "写二分查找", "二分", "分查", "查找", ...}
    lowered = text.lower()
    tokens: Set[str] = set()

    # 1. 英文/数字/下划线标识符（>=2 字符，兼顾 go / py / err_503 / style_ok）
    for word in re.findall(r"[a-z0-9_]{2,}", lowered):
        if word not in _STOP_WORDS:
            tokens.add(word)

    # 2. 中文连续片段（>=2 字符）：短片段直接收录，长片段额外切 2-gram 提升中文召回率
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", lowered):
        if chunk not in _STOP_WORDS:
            tokens.add(chunk)
        if len(chunk) >= 3:
            for idx in range(len(chunk) - 1):
                bg = chunk[idx:idx + 2]
                if bg not in _STOP_WORDS:
                    tokens.add(bg)
    return tokens


def keyword_score(query_words: Set[str], record: dict) -> float:
    """计算轻量词法匹配分数 S_kw = min(1, matched / max(1, min(|query_words|, 3)))。"""
    # 例: query_words={"python", "二分查找"} 命中 1 个词 -> min(1.0, 1 / 2) = 0.5
    if not query_words:
        return 0.0
    haystack = (
        f"{record.get('name', '')} {record.get('description', '')} {record.get('body', '')}"
    ).lower()
    matched = 0
    for word in query_words:
        if word in haystack:
            matched += 1
    denom = max(1, min(len(query_words), 3))
    return min(1.0, matched / denom)


class MemoryVectorIndex:
    """管理 .embeddings.json 持久化向量索引，执行增量同步、混合打分与关键词降级。"""

    def __init__(self, memory_dir: Path):
        self.memory_dir = memory_dir.resolve()
        self.index_path = self.memory_dir / ".embeddings.json"

    def _load_valid_index(self, provider: str, model: str) -> Tuple[Optional[int], Dict[str, dict]]:
        """加载并严格校验磁盘向量索引；不兼容或损坏时返回 (None, {}) 触发重建。"""
        # 例: 磁盘 model 为旧模型名或 JSON 损坏 -> 返回 (None, {})，绝不混用旧向量
        if not self.index_path.exists():
            return None, {}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return None, {}

        if not isinstance(data, dict):
            return None, {}
        # 五项失效条件检查：版本、Provider、模型名、维度、records 字典类型
        if (
            data.get("version") != INDEX_VERSION
            or data.get("provider") != provider
            or data.get("model") != model
        ):
            return None, {}

        dim = data.get("dimension")
        raw_records = data.get("records")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or not isinstance(raw_records, dict):
            return None, {}

        # 逐条校验缓存向量维度与数值合法性，防止半损坏条目进入检索
        valid_records: Dict[str, dict] = {}
        for fname, entry in raw_records.items():
            if not isinstance(entry, dict):
                return None, {}
            rec_hash = entry.get("hash")
            vec = entry.get("vector")
            if (
                not isinstance(rec_hash, str)
                or not rec_hash
                or not isinstance(vec, list)
                or len(vec) != dim
            ):
                return None, {}
            norm_vec = l2_normalize(vec)
            if norm_vec is None:
                return None, {}
            valid_records[fname] = {"hash": rec_hash, "vector": norm_vec}

        return dim, valid_records

    def _save_index_atomic(
        self, provider: str, model: str, dimension: int, records: Dict[str, dict]
    ) -> None:
        """验证候选索引后，在同目录临时文件内完整写入，再原子替换旧文件。"""
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(f"Invalid vector dimension: {dimension}")
        for fname, entry in records.items():
            vector = entry["vector"]
            if len(vector) != dimension:
                raise ValueError(f"Dimension mismatch before save on {fname}")
            if not isinstance(entry["hash"], str) or not entry["hash"]:
                raise ValueError(f"Invalid content hash before save on {fname}")
            if (
                any(isinstance(x, bool) or not isinstance(x, (int, float))
                    or not math.isfinite(x) for x in vector)
                or not any(x != 0 for x in vector)
            ):
                raise ValueError(f"Invalid vector before save on {fname}")

        payload = {
            "version": INDEX_VERSION,
            "provider": provider,
            "model": model,
            "dimension": dimension,
            "records": records,
        }
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[Path] = None
        try:
            # 独立临时文件，避免固定 .tmp 文件名互相覆盖。
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.memory_dir,
                prefix=".embeddings-", suffix=".tmp", delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                json.dump(payload, tmp, ensure_ascii=False, allow_nan=False)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.index_path)
        finally:
            # 替换成功时临时文件已不存在；失败时尽量清理，保留旧索引。
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def sync(
        self,
        records: List[dict],
        embed_fn: Callable[[List[str]], List[List[float]]],
        provider: str,
        model: str,
        *,
        expected_dimension: Optional[int] = None,
    ) -> Tuple[Optional[int], Dict[str, List[float]], int, int, int]:
        """将磁盘 Markdown 记忆增量同步到向量索引，返回 (dim, 向量映射, 缓存命中数, 新生成数, 耗时ms)。"""
        # 例: 100 条记忆里改了 2 条 -> 98 条命中缓存不调 API，仅对 2 条批量调 embed_fn 并原子落盘
        # 若当前磁盘没有任何记忆文件：如果旧索引里有残留条目，则清理索引文件
        if not records:
            if self.index_path.exists():
                try:
                    self.index_path.unlink()
                except OSError:
                    pass
            return None, {}, 0, 0, 0

        cached_dim, cached_records = self._load_valid_index(provider, model)
        # Query 的新向量维度是本次检索的维度约束。
        # 同一 provider/model 即使名称不变，输出维度改变也必须重建索引。
        if expected_dimension is not None:
            if expected_dimension <= 0:
                raise ValueError("Expected embedding dimension must be positive")
            if cached_dim != expected_dimension:
                cached_dim, cached_records = expected_dimension, {}

        next_records: Dict[str, dict] = {}
        pending: List[Tuple[str, str, str]] = []  # (filename, sha256_hash, embed_text)
        cache_hits = 0

        for rec in records:
            fname = rec["filename"]
            text = build_embedding_text(rec)
            digest = compute_content_hash(text)
            old_entry = cached_records.get(fname)
            # 指纹一致直接复用旧向量，绝不重复调 Embedding API
            if old_entry is not None and old_entry["hash"] == digest:
                next_records[fname] = old_entry
                cache_hits += 1
            else:
                pending.append((fname, digest, text))

        embed_ms = 0
        generated = 0
        dimension = cached_dim

        # 仅对新增和修改过的记忆按批次调用 Embedding API
        if pending:
            t0 = time.monotonic()
            for start in range(0, len(pending), EMBED_BATCH_SIZE):
                batch = pending[start:start + EMBED_BATCH_SIZE]
                batch_texts = [item[2] for item in batch]
                raw_vectors = embed_fn(batch_texts)
                if len(raw_vectors) != len(batch):
                    raise ValueError(
                        f"Batch embedding count mismatch: expected {len(batch)}, got {len(raw_vectors)}"
                    )
                for (fname, digest, _), raw_vec in zip(batch, raw_vectors):
                    norm_vec = l2_normalize(raw_vec)
                    if norm_vec is None:
                        raise ValueError(f"Invalid vector returned for memory '{fname}'")
                    if dimension is None:
                        dimension = len(norm_vec)
                    elif len(norm_vec) != dimension:
                        raise ValueError(
                            f"Vector dimension mismatch for '{fname}': {len(norm_vec)} != {dimension}"
                        )
                    next_records[fname] = {"hash": digest, "vector": norm_vec}
                    generated += 1
            embed_ms = int((time.monotonic() - t0) * 1000)

        # 发生新增、修改、删除或首次建索引时，校验通过后原子写盘
        deleted_any = set(cached_records.keys()) != set(next_records.keys())
        if generated > 0 or deleted_any or not self.index_path.exists():
            assert dimension is not None
            self._save_index_atomic(provider, model, dimension, next_records)

        vector_map = {fname: entry["vector"] for fname, entry in next_records.items()}
        return dimension, vector_map, cache_hits, generated, embed_ms

    def search_hybrid(
        self,
        query: str,
        records: List[dict],
        embed_fn: Callable[[List[str]], List[List[float]]],
        provider: str,
        model: str,
        *,
        vector_weight: float = 0.75,
        min_score: float = 0.45,
        top_k: int = 5,
        min_kw_score: float = 0.30,
    ) -> Tuple[List[dict], dict]:
        """执行混合检索；Embeddings / 索引失败时在同一入口自动降级。

        调用方原有接口不变。可通过 stats["retrieval_mode"] 判断是否降级。
        Provider 的请求超时和重试预算仍需由 embed_fn / SDK 本身保障。
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        for name, value in (
            ("vector_weight", vector_weight),
            ("min_score", min_score),
            ("min_kw_score", min_kw_score),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

        started = time.monotonic()
        try:
            return self._search_hybrid(
                query, records, embed_fn, provider, model,
                vector_weight=vector_weight, min_score=min_score, top_k=top_k,
            )
        except Exception as error:
            # 不把异常正文写入日志：第三方异常可能包含 URL、请求正文或敏感信息。
            # 保留已耗费的时间，避免错误地把降级耗时报告为仅本地检索耗时。
            failed_attempt_ms = int((time.monotonic() - started) * 1000)
            selected, stats = self.search_keyword_fallback(
                query, records, top_k=top_k, min_kw_score=min_kw_score,
            )
            stats["fallback_reason"] = type(error).__name__
            stats["hybrid_attempt_latency_ms"] = failed_attempt_ms
            stats["retrieval_latency_ms"] = int((time.monotonic() - started) * 1000)
            return selected, stats

    def _search_hybrid(
        self,
        query: str,
        records: List[dict],
        embed_fn: Callable[[List[str]], List[List[float]]],
        provider: str,
        model: str,
        *,
        vector_weight: float,
        min_score: float,
        top_k: int,
    ) -> Tuple[List[dict], dict]:
        """混合检索的内部执行路径，异常交由公共入口处理。"""
        t_total = time.monotonic()
        clean_query = strip_recalled_memory(query)
        if not records:
            # 空记忆库也要同步删除残留的派生索引，不发出任何 API 请求。
            self.sync([], embed_fn, provider, model)
        if not records or not clean_query or top_k == 0:
            return [], {
                "retrieval_mode": "hybrid",
                "memory_count": len(records),
                "index_cache_hits": 0,
                "embeddings_generated": 0,
                "embedding_latency_ms": 0,
                "search_latency_ms": 0,
                "retrieval_latency_ms": 0,
                "recalled_count": 0,
                "matches": [],
            }

        # 1. 先计算当前 Query，取得实际向量维度；索引必须与当前维度一致。
        t_q = time.monotonic()
        query_vecs = embed_fn([clean_query])
        query_embed_ms = int((time.monotonic() - t_q) * 1000)
        if len(query_vecs) != 1:
            raise ValueError(f"Expected 1 query vector, got {len(query_vecs)}")
        query_vec = l2_normalize(query_vecs[0])
        if query_vec is None:
            raise ValueError("Query embedding returned zero or non-finite vector")
        # 2. 根据当前 Query 的实际维度同步索引；维度变化时全量重建。
        dim, vector_map, cache_hits, generated, sync_embed_ms = self.sync(
            records, embed_fn, provider, model,
            expected_dimension=len(query_vec),
        )
        if dim != len(query_vec):
            raise ValueError("Query and memory vector dimensions differ")

        # 3. 内存 Exact Search：逐条计算语义分 + 词法分 -> 混合融合 -> 阈值过滤 -> 排序截断
        t_search = time.monotonic()
        query_words = tokenize_keywords(clean_query)
        alpha = max(0.0, min(1.0, float(vector_weight)))
        candidates: List[dict] = []

        for rec in records:
            fname = rec["filename"]
            mem_vec = vector_map.get(fname)
            if mem_vec is None:
                continue
            # Query 与缓存 / 新生成的记忆向量已经归一化。
            vec_s = _normalized_dot(query_vec, mem_vec)
            kw_s = keyword_score(query_words, rec)
            hybrid_s = alpha * vec_s + (1.0 - alpha) * kw_s
            if hybrid_s >= min_score:
                candidates.append({
                    "filename": fname,
                    "vec_score": vec_s,
                    "kw_score": kw_s,
                    "hybrid_score": hybrid_s,
                })

        # 按融合分降序排列，同分按文件名稳定排序
        candidates.sort(key=lambda item: (-item["hybrid_score"], item["filename"]))
        selected = candidates[:top_k]
        # 阈值及排序使用原始分数，只对上报的指标做四舍五入。
        for item in selected:
            for key in ("vec_score", "kw_score", "hybrid_score"):
                item[key] = round(item[key], 4)
        search_ms = int((time.monotonic() - t_search) * 1000)
        total_ms = int((time.monotonic() - t_total) * 1000)

        stats = {
            "retrieval_mode": "hybrid",
            "memory_count": len(records),
            "index_cache_hits": cache_hits,
            "embeddings_generated": generated,
            "embedding_latency_ms": sync_embed_ms + query_embed_ms,
            "search_latency_ms": search_ms,
            "retrieval_latency_ms": total_ms,
            "recalled_count": len(selected),
            "matches": selected,
        }
        return selected, stats

    def search_keyword_fallback(
        self,
        query: str,
        records: List[dict],
        *,
        top_k: int = 5,
        min_kw_score: float = 0.30,
    ) -> Tuple[List[dict], dict]:
        """当 Embedding 不可用时的关键词降级检索（同样带相关性门槛，不强制返回无关记忆）。"""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        if not math.isfinite(min_kw_score) or not 0.0 <= min_kw_score <= 1.0:
            raise ValueError("min_kw_score must be in [0, 1]")
        t0 = time.monotonic()
        clean_query = strip_recalled_memory(query)
        query_words = tokenize_keywords(clean_query)
        candidates: List[dict] = []

        if query_words:
            for rec in records:
                kw_s = keyword_score(query_words, rec)
                if kw_s >= min_kw_score:
                    candidates.append({
                        "filename": rec["filename"],
                        "vec_score": 0.0,
                        "kw_score": kw_s,
                        "hybrid_score": kw_s,
                    })

        candidates.sort(key=lambda item: (-item["hybrid_score"], item["filename"]))
        selected = candidates[:top_k]
        for item in selected:
            for key in ("vec_score", "kw_score", "hybrid_score"):
                item[key] = round(item[key], 4)
        search_ms = int((time.monotonic() - t0) * 1000)

        stats = {
            "retrieval_mode": "keyword_fallback",
            "memory_count": len(records),
            "index_cache_hits": 0,
            "embeddings_generated": 0,
            "embedding_latency_ms": 0,
            "search_latency_ms": search_ms,
            "retrieval_latency_ms": search_ms,
            "recalled_count": len(selected),
            "matches": selected,
        }
        return selected, stats
