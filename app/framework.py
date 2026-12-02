import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from app.llm_client import call_chat_completion, compute_cost_usd
from app.metrics import estimate_tokens, normalize_text
from app.pruning import extract_entities, prune_context, split_sentences

_FILLER_STOPWORDS = {
    "a", "an", "the", "very", "really", "basically", "actually", "just",
    "simply", "literally", "quite", "rather", "somewhat", "generally",
    "typically", "usually", "essentially", "furthermore", "moreover",
    "additionally", "however", "therefore",
}
_PROTECTED_WORDS = {"not", "no", "never", "without", "except", "only", "nor", "neither"}


@dataclass
class FrameworkOptions:
    """Runtime toggles for the plug-and-play optimization pipeline."""

    enabled: bool = False
    enable_cache: bool = True
    enable_pruning: bool = True
    enable_token_compression: bool = True
    enable_routing: bool = True
    enable_history_compression: bool = True
    enable_symbolic_offload: bool = True
    enable_template_cache: bool = True
    concise_output: bool = False
    keep_ratio: float = 0.5


@dataclass
class CacheEntry:
    question: str
    context_hash: str
    entities: set[str]
    tokens: set[str]
    answer: str
    model_name: str


class SemanticCacheStore:
    """In-memory semantic cache fallback with context-hash and entity-match guards."""

    def __init__(self, similarity_threshold: float = 0.72) -> None:
        self.similarity_threshold = similarity_threshold
        self._entries: list[CacheEntry] = []

    def clear(self) -> None:
        self._entries.clear()

    def size(self) -> int:
        return len(self._entries)

    @staticmethod
    def _token_set(text: str) -> set[str]:
        return set(normalize_text(text).split())

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def get(self, question: str, context_hash: str) -> tuple[CacheEntry, float] | None:
        q_tokens = self._token_set(question)
        q_entities = extract_entities(question)
        best_entry: CacheEntry | None = None
        best_score = 0.0

        for entry in self._entries:
            if entry.context_hash != context_hash or entry.entities != q_entities:
                continue
            score = self._jaccard(q_tokens, entry.tokens)
            if score >= self.similarity_threshold and score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None:
            return best_entry, round(best_score, 4)
        return None

    def get_partial(
        self, question: str, context_hash: str, min_similarity: float = 0.40
    ) -> tuple[CacheEntry, float] | None:
        q_tokens = self._token_set(question)
        best_entry: CacheEntry | None = None
        best_score = 0.0
        for entry in self._entries:
            if entry.context_hash != context_hash:
                continue
            score = self._jaccard(q_tokens, entry.tokens)
            if score >= min_similarity and score > best_score:
                best_score = score
                best_entry = entry
        if best_entry is not None:
            return best_entry, round(best_score, 4)
        return None

    def put(self, question: str, context_hash: str, answer: str, model_name: str) -> None:
        self._entries.append(
            CacheEntry(
                question=question,
                context_hash=context_hash,
                entities=extract_entities(question),
                tokens=self._token_set(question),
                answer=answer,
                model_name=model_name,
            )
        )


class ParameterizedTemplateCache:
    """Caches question templates with entity slots ({E0}, {E1}) to avoid full misses on entity swaps."""

    def __init__(self) -> None:
        self._templates: dict[tuple[str, str], tuple[str, str]] = {}

    def clear(self) -> None:
        self._templates.clear()

    @staticmethod
    def templatize(question: str) -> tuple[str, list[str]]:
        ents = extract_entities(question)
        if not ents:
            return "", []
        words = question.split()
        out_tokens: list[str] = []
        extracted: list[str] = []
        in_ent_span = False
        for w in words:
            clean = w.strip("?.,!\"'():;")
            if clean in ents:
                extracted.append(clean)
                if not in_ent_span:
                    out_tokens.append("{ENT}")
                    in_ent_span = True
            else:
                in_ent_span = False
                out_tokens.append(w)
        tmpl = normalize_text(" ".join(out_tokens).replace("{ENT}", " ent_slot "))
        return tmpl, extracted

    def put(self, question: str, context_hash: str, answer: str) -> None:
        tmpl, _ = self.templatize(question)
        if tmpl:
            self._templates[(tmpl, context_hash)] = (question, answer)

    def match(self, question: str, context_hash: str) -> tuple[str, str, list[str]] | None:
        tmpl, ents = self.templatize(question)
        hit = self._templates.get((tmpl, context_hash))
        if hit and ents:
            return hit[0], hit[1], ents
        return None


def clean_text_noise(text: str) -> str:
    """Normalize redundant whitespace and blank lines before sending to LLM."""
    if not text:
        return ""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def token_level_compress(text: str) -> tuple[str, dict[str, int]]:
    """Drop low-information filler words inside sentences while protecting entities, numbers, and negations."""
    if not text.strip():
        return text, {"raw_words": 0, "kept_words": 0}

    words = text.split()
    kept: list[str] = []
    for i, w in enumerate(words):
        clean = w.strip(".,!?;:\"'()[]{}").lower()
        is_entity_or_num = w[:1].isupper() or any(ch.isdigit() for ch in w)
        is_protected = clean in _PROTECTED_WORDS or i == 0
        if not is_entity_or_num and not is_protected and clean in _FILLER_STOPWORDS:
            continue
        kept.append(w)

    return " ".join(kept), {"raw_words": len(words), "kept_words": len(kept)}


def build_memory_state(
    question: str,
    history: list[dict[str, str]] | None,
    keep_recent: int = 2,
) -> tuple[str, list[dict[str, str]], dict[str, int]]:
    """Convert O(N^2) older chat turns into a constant-size O(1) structured memory state."""
    if not history:
        return "", [], {"history_turns_raw": 0, "history_turns_kept": 0}
    if len(history) <= keep_recent:
        return "", history, {"history_turns_raw": len(history), "history_turns_kept": len(history)}

    older = history[:-keep_recent]
    recent = history[-keep_recent:]
    q_tokens = set(normalize_text(question).split())

    fact_snippets: list[str] = []
    entities_seen: set[str] = set()
    for msg in older:
        content = msg.get("content", "").strip()
        entities_seen |= extract_entities(content)
        m_tokens = set(normalize_text(content).split())
        if len(q_tokens & m_tokens) >= 2:
            snippet = content.splitlines()[0][:120]
            fact_snippets.append(f"{msg['role']}: {snippet}")

    state_parts: list[str] = []
    if entities_seen:
        state_parts.append("Key entities: " + ", ".join(sorted(entities_seen)[:12]))
    if fact_snippets:
        state_parts.append("Relevant prior facts:\n" + "\n".join(fact_snippets[-3:]))

    memory_block = "\n".join(state_parts)
    return memory_block, recent, {
        "history_turns_raw": len(history),
        "history_turns_kept": len(recent),
        "memory_state_tokens": estimate_tokens(memory_block),
    }


def _parse_structured_rows(context: str) -> tuple[list[dict[str, Any]], str] | None:
    stripped = context.strip()
    if not stripped:
        return None

    # Try JSON array or object with list field
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list) and len(parsed) >= 3 and isinstance(parsed[0], dict):
                return parsed, "json"
            if isinstance(parsed, dict):
                for val in parsed.values():
                    if isinstance(val, list) and len(val) >= 3 and isinstance(val[0], dict):
                        return val, "json"
        except Exception:
            pass

    # Try CSV (>= 4 lines with commas)
    lines = [ln for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 4 and "," in lines[0]:
        try:
            reader = csv.DictReader(io.StringIO("\n".join(lines)))
            rows = [dict(r) for r in reader if r]
            if len(rows) >= 3 and len(rows[0]) >= 2:
                return rows, "csv"
        except Exception:
            pass

    return None


def try_symbolic_offload(question: str, context: str) -> dict[str, Any] | None:
    """Solve structured JSON/CSV aggregations locally (0 tokens) or compress to schema-only."""
    parsed = _parse_structured_rows(context)
    if not parsed:
        return None

    rows, fmt = parsed
    columns = list(rows[0].keys())
    q_lower = question.lower()

    # Optional categorical row filter if question mentions a specific cell value
    filtered_rows = rows
    matched_filters: list[str] = []
    for col in columns:
        vals = {str(r.get(col, "")).strip() for r in rows if r.get(col) is not None}
        for val in vals:
            if len(val) >= 3 and not val.replace(".", "", 1).isdigit():
                if re.search(rf"\b{re.escape(val.lower())}\b", q_lower):
                    filtered_rows = [r for r in filtered_rows if str(r.get(col, "")).strip().lower() == val.lower()]
                    matched_filters.append(f"{col}={val}")
                    break

    if not filtered_rows:
        filtered_rows = rows

    # Identify numeric columns mentioned in question
    target_col = None
    for col in columns:
        if col.lower().replace("_", " ") in q_lower or col.lower() in q_lower:
            target_col = col
            break

    if re.search(r"\b(how many|count|number of)\b", q_lower):
        return {
            "solved": True,
            "answer": str(len(filtered_rows)),
            "method": f"local_{fmt}_count",
            "filters": matched_filters,
        }

    if target_col:
        nums: list[float] = []
        for r in filtered_rows:
            try:
                nums.append(float(str(r[target_col]).replace(",", "").replace("$", "")))
            except Exception:
                pass
        if nums:
            if any(k in q_lower for k in ("total", "sum")):
                val = sum(nums)
                ans = str(int(val)) if val.is_integer() else f"{val:.2f}"
                return {"solved": True, "answer": ans, "method": f"local_{fmt}_sum({target_col})", "filters": matched_filters}
            if any(k in q_lower for k in ("average", "mean", "avg")):
                return {"solved": True, "answer": f"{sum(nums)/len(nums):.2f}", "method": f"local_{fmt}_avg({target_col})", "filters": matched_filters}
            if any(k in q_lower for k in ("max", "highest", "largest", "most")):
                val = max(nums)
                ans = str(int(val)) if val.is_integer() else f"{val:.2f}"
                return {"solved": True, "answer": ans, "method": f"local_{fmt}_max({target_col})", "filters": matched_filters}
            if any(k in q_lower for k in ("min", "lowest", "smallest", "least")):
                val = min(nums)
                ans = str(int(val)) if val.is_integer() else f"{val:.2f}"
                return {"solved": True, "answer": ans, "method": f"local_{fmt}_min({target_col})", "filters": matched_filters}

    # Fallback: schema-only compression (send schema + 2 sample rows instead of full dataset)
    schema_summary = json.dumps(
        {"format": fmt, "row_count": len(rows), "columns": columns, "sample_rows": rows[:2]},
        indent=1,
    )
    return {"solved": False, "schema_context": schema_summary, "method": f"schema_only_{fmt}"}


def default_prune_context(question: str, context: str, keep_ratio: float = 0.5) -> tuple[str, dict[str, Any]]:
    """Lexical 2-hop sentence pruner fallback."""
    return prune_context(question, context, keep_ratio=keep_ratio, hops=2, use_embeddings=False)


def default_route_model(
    question: str,
    context: str,
    selected_model: dict[str, Any],
    cheap_model: dict[str, Any] | None,
) -> tuple[dict[str, Any], str, str]:
    """Heuristic complexity router (plug-in slot for learned policy)."""
    if not cheap_model or cheap_model["id"] == selected_model["id"]:
        return selected_model, "selected", "No separate cheap model configured"

    q_lower = question.lower()
    word_count = len(question.split())
    multi_hop_markers = (" and ", " both ", " compare ", " difference ", " why ", " how ")
    is_complex = word_count > 22 or any(m in q_lower for m in multi_hop_markers) or len(context) > 4500

    if is_complex:
        return selected_model, "strong", "Complex/multi-hop query routed to primary model"
    return cheap_model, "cheap", "Concise query routed to fast/cheap model"


@dataclass
class OptimizationPipeline:
    """Plug-and-play LLM optimization middleware with exponential token-saving layers."""

    cache: Any = field(default_factory=lambda: _init_default_cache())
    template_cache: ParameterizedTemplateCache = field(default_factory=ParameterizedTemplateCache)
    pruner_fn: Callable[[str, str, float], tuple[str, dict[str, Any]]] = prune_context
    router_fn: Callable[..., tuple[dict[str, Any], str, str]] = default_route_model
    policy: Any = field(default_factory=lambda: _init_default_policy())
    local_gatekeeper_fn: Callable[[str, str], tuple[str, float] | None] | None = None

    def register_pruner(self, fn: Callable[[str, str, float], tuple[str, dict[str, Any]]]) -> None:
        self.pruner_fn = fn

    def register_router(self, fn: Callable[..., tuple[dict[str, Any], str, str]]) -> None:
        self.router_fn = fn

    def register_local_gatekeeper(self, fn: Callable[[str, str], tuple[str, float] | None]) -> None:
        """Plug in a local SLM (e.g., Qwen2.5-0.5B / Ollama) returning (answer, confidence) or None."""
        self.local_gatekeeper_fn = fn

    @staticmethod
    def _build_messages(
        question: str,
        context: str,
        history: list[dict[str, str]] | None = None,
        concise_qa: bool = False,
        system_prompt: str = "",
        concise_output: bool = False,
        memory_state: str = "",
    ) -> list[dict[str, str]]:
        """Prefix-cache aligned prompt builder: static instructions & context first, dynamic query last."""
        messages: list[dict[str, str]] = []
        sys_parts: list[str] = []
        if system_prompt.strip():
            sys_parts.append(system_prompt.strip())
        elif concise_qa:
            sys_parts.append("Answer the question using the provided context. Be accurate and concise.")
        if concise_output and not concise_qa:
            sys_parts.append("Be direct and concise. Skip filler and preamble.")

        if sys_parts:
            messages.append({"role": "system", "content": " ".join(sys_parts)})

        # Static context placed early for provider KV-prefix caching
        if context.strip():
            messages.append({"role": "system", "content": f"Reference Context:\n{context}"})

        if memory_state.strip():
            messages.append({"role": "system", "content": f"Conversation Memory:\n{memory_state}"})

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": question})
        return messages

    def execute(
        self,
        question: str,
        context: str,
        selected_model: dict[str, Any],
        options: FrameworkOptions,
        cheap_model: dict[str, Any] | None = None,
        history: list[dict[str, str]] | None = None,
        concise_qa: bool = False,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Run a query either in Baseline mode (options.enabled=False) or Framework mode."""
        raw_messages = self._build_messages(
            question, context, history=history, concise_qa=concise_qa, system_prompt=system_prompt
        )
        raw_prompt_tokens = sum(estimate_tokens(m["content"]) for m in raw_messages)

        if not options.enabled:
            res = call_chat_completion(
                model_cfg=selected_model,
                messages=raw_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return {
                **res,
                "framework_enabled": False,
                "raw_prompt_tokens": res["prompt_tokens"],
                "tokens_saved": 0,
                "cost_saved_usd": 0.0,
                "cache_hit": False,
                "route_choice": "baseline",
                "pruned_ratio": 1.0,
                "strategy": "baseline",
                "trace": {
                    "mode": "baseline",
                    "cache_hit": False,
                    "route_choice": selected_model["name"],
                    "pruned_ratio": 1.0,
                },
            }

        ctx_hash = hashlib.md5(context.strip().encode("utf-8")).hexdigest()
        trace: dict[str, Any] = {"mode": "framework", "prefix_aligned": True}

        # 1. Full Semantic Cache (0 tokens)
        if options.enable_cache:
            hit = self.cache.get(question, ctx_hash)
            if hit is not None:
                entry, sim_score = hit
                est_comp = estimate_tokens(entry.answer)
                est_baseline_cost = compute_cost_usd(
                    raw_prompt_tokens,
                    est_comp,
                    selected_model.get("input_price_per_1m", 0.0),
                    selected_model.get("output_price_per_1m", 0.0),
                )
                trace.update(
                    {
                        "cache_hit": True,
                        "cache_similarity": sim_score,
                        "route_choice": "cache",
                        "pruned_ratio": 0.0,
                    }
                )
                return {
                    "answer": entry.answer,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "raw_prompt_tokens": raw_prompt_tokens,
                    "tokens_saved": raw_prompt_tokens,
                    "cost_usd": 0.0,
                    "cost_saved_usd": est_baseline_cost,
                    "latency_ms": 1.2,
                    "tokens_per_sec": 0.0,
                    "model_id": "semantic-cache",
                    "model_name": f"Cache ({entry.model_name})",
                    "framework_enabled": True,
                    "cache_hit": True,
                    "route_choice": "cache",
                    "pruned_ratio": 0.0,
                    "strategy": "cache_hit",
                    "trace": trace,
                }
        trace["cache_hit"] = False

        # 2. Symbolic / Programmatic Offload on Structured CSV/JSON (0 cloud tokens when solved locally)
        cleaned_context = clean_text_noise(context) if context.strip() else ""
        if options.enable_symbolic_offload and cleaned_context:
            offload = try_symbolic_offload(question, context)
            if offload and offload.get("solved"):
                ans = offload["answer"]
                est_baseline_cost = compute_cost_usd(
                    raw_prompt_tokens,
                    estimate_tokens(ans),
                    selected_model.get("input_price_per_1m", 0.0),
                    selected_model.get("output_price_per_1m", 0.0),
                )
                trace.update({"symbolic_offload": offload["method"], "filters": offload.get("filters", [])})
                return {
                    "answer": ans,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "raw_prompt_tokens": raw_prompt_tokens,
                    "tokens_saved": raw_prompt_tokens,
                    "cost_usd": 0.0,
                    "cost_saved_usd": est_baseline_cost,
                    "latency_ms": 0.8,
                    "tokens_per_sec": 0.0,
                    "model_id": "local-symbolic",
                    "model_name": f"Symbolic ({offload['method']})",
                    "framework_enabled": True,
                    "cache_hit": False,
                    "route_choice": "symbolic",
                    "pruned_ratio": 0.0,
                    "strategy": "symbolic_offload",
                    "trace": trace,
                }
            if offload and not offload.get("solved") and offload.get("schema_context"):
                cleaned_context = offload["schema_context"]
                trace["schema_only_offload"] = offload["method"]

        # 3. Local SLM Gatekeeper Hook (0 cloud tokens if local model is confident)
        if self.local_gatekeeper_fn is not None:
            gk = self.local_gatekeeper_fn(question, cleaned_context)
            if gk is not None:
                local_ans, conf = gk
                if conf >= 0.85:
                    trace.update({"local_gatekeeper": True, "confidence": conf})
                    return {
                        "answer": local_ans,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "raw_prompt_tokens": raw_prompt_tokens,
                        "tokens_saved": raw_prompt_tokens,
                        "cost_usd": 0.0,
                        "cost_saved_usd": 0.0,
                        "latency_ms": 15.0,
                        "tokens_per_sec": 0.0,
                        "model_id": "local-slm",
                        "model_name": "Local Gatekeeper",
                        "framework_enabled": True,
                        "cache_hit": False,
                        "route_choice": "local_slm",
                        "pruned_ratio": 0.0,
                        "strategy": "local_gatekeeper",
                        "trace": trace,
                    }

        # 4. Learned Policy or Heuristic Router
        chosen_model = selected_model
        route_choice = "selected"
        route_reason = "Routing disabled"
        effective_keep_ratio = options.keep_ratio

        if (
            self.policy is not None
            and getattr(self.policy, "is_trained", False)
            and options.enable_routing
            and options.enable_pruning
            and cheap_model is not None
        ):
            cfg, p_succ = self.policy.choose_config(question, context)
            model_tier, ratio_str = cfg.split("_")
            effective_keep_ratio = float(ratio_str)
            chosen_model = cheap_model if model_tier == "cheap" else selected_model
            route_choice = model_tier
            route_reason = f"Learned policy selected {cfg} (P={p_succ})"
            trace["policy_mode"] = "learned_policy"
        elif options.enable_routing:
            chosen_model, route_choice, route_reason = self.router_fn(
                question, context, selected_model, cheap_model
            )
            trace["policy_mode"] = "heuristic_router"

        trace["route_choice"] = f"{route_choice} ({chosen_model['name']})"
        trace["route_reason"] = route_reason

        # 5. O(1) Structured Memory State for Long History
        memory_state = ""
        opt_history = history or []
        if options.enable_history_compression and opt_history:
            memory_state, opt_history, hist_info = build_memory_state(question, opt_history)
            trace.update(hist_info)

        # 6. Template / Partial-Cache Delta Reuse or 2-Hop Sentence Pruning + Token Compression
        partial_used = False
        pruned_context = cleaned_context
        prune_info: dict[str, Any] = {"raw_sentences": 0, "kept_sentences": 0, "pruned_ratio": 1.0}

        tmpl_hit = (
            self.template_cache.match(question, ctx_hash)
            if options.enable_template_cache
            else None
        )
        partial = (
            self.cache.get_partial(question, ctx_hash)
            if (options.enable_cache and hasattr(self.cache, "get_partial"))
            else None
        )

        if partial is not None or tmpl_hit is not None:
            anchor_q = partial[0].question if partial else tmpl_hit[0]  # type: ignore[index]
            anchor_a = partial[0].answer[:350] if partial else tmpl_hit[1][:350]  # type: ignore[index]
            delta_parts = [f"Prior related Q: {anchor_q}\nPrior A: {anchor_a}"]
            if cleaned_context:
                focused, p_info = self.pruner_fn(question, cleaned_context, 0.25)
                delta_parts.append(f"Relevant details:\n{focused}")
                prune_info = p_info
            delta_ctx = "\n\n".join(delta_parts)
            delta_msgs = self._build_messages(
                f"Update or adapt the prior answer for this request: {question}",
                delta_ctx,
                history=[],
                concise_qa=concise_qa,
                system_prompt=system_prompt,
                concise_output=options.concise_output,
            )
            if sum(estimate_tokens(m["content"]) for m in delta_msgs) < raw_prompt_tokens * 0.85:
                partial_used = True
                opt_messages = delta_msgs
                trace["partial_cache_hit"] = True
                trace["template_matched"] = tmpl_hit is not None
                trace["delta_anchor_question"] = anchor_q

        if not partial_used:
            trace["partial_cache_hit"] = False
            if (
                options.enable_pruning
                and cleaned_context
                and effective_keep_ratio < 0.99
                and not trace.get("schema_only_offload")
            ):
                pruned_context, prune_info = self.pruner_fn(
                    question, cleaned_context, effective_keep_ratio
                )
            if options.enable_token_compression and pruned_context and not trace.get("schema_only_offload"):
                pruned_context, tok_info = token_level_compress(pruned_context)
                trace["token_compression"] = tok_info

            opt_messages = self._build_messages(
                question,
                pruned_context,
                history=opt_history,
                concise_qa=concise_qa,
                system_prompt=system_prompt,
                concise_output=options.concise_output,
                memory_state=memory_state,
            )

        trace.update(prune_info)
        res = call_chat_completion(
            model_cfg=chosen_model,
            messages=opt_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        est_raw_tokens = max(res["prompt_tokens"], raw_prompt_tokens)
        tokens_saved = max(0, est_raw_tokens - res["prompt_tokens"])
        baseline_equiv_cost = compute_cost_usd(
            est_raw_tokens,
            res["completion_tokens"],
            selected_model.get("input_price_per_1m", 0.0),
            selected_model.get("output_price_per_1m", 0.0),
        )
        cost_saved = max(0.0, round(baseline_equiv_cost - res["cost_usd"], 8))

        if options.enable_cache:
            self.cache.put(question, ctx_hash, res["answer"], chosen_model["name"])
        if options.enable_template_cache:
            self.template_cache.put(question, ctx_hash, res["answer"])

        strategy_parts = [route_choice]
        if partial_used:
            strategy_parts.append("delta_cache")
        elif trace.get("schema_only_offload"):
            strategy_parts.append("schema_only")
        elif prune_info["pruned_ratio"] < 0.99:
            strategy_parts.append(f"prune_{int(prune_info['pruned_ratio'] * 100)}%")
        if options.enable_token_compression and not partial_used:
            strategy_parts.append("tok_comp")
        if options.concise_output:
            strategy_parts.append("concise")
        strategy = " + ".join(strategy_parts)

        return {
            **res,
            "framework_enabled": True,
            "raw_prompt_tokens": est_raw_tokens,
            "tokens_saved": tokens_saved,
            "cost_saved_usd": cost_saved,
            "cache_hit": False,
            "route_choice": route_choice,
            "pruned_ratio": prune_info["pruned_ratio"],
            "strategy": strategy,
            "trace": trace,
        }


def _init_default_cache() -> Any:
    try:
        from app.cache import FAISSSemanticCache

        return FAISSSemanticCache(threshold=0.90)
    except Exception:
        return SemanticCacheStore()


def _init_default_policy() -> Any:
    try:
        from app.policy import LearnedPolicy

        return LearnedPolicy()
    except Exception:
        return None


pipeline = OptimizationPipeline()
