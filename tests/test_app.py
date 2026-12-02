from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.cache import FAISSSemanticCache
from app.db import Database
from app.framework import (
    FrameworkOptions,
    OptimizationPipeline,
    ParameterizedTemplateCache,
    SemanticCacheStore,
    build_memory_state,
    default_prune_context,
    token_level_compress,
    try_symbolic_offload,
)
from app.main import app
from app.pruning import prune_context


@pytest.fixture()
def client(tmp_path: Path):
    test_db = Database(tmp_path / "test_optimizer.db")
    with patch("app.main.db", test_db):
        yield TestClient(app)


def test_pruning_keeps_relevant_facts_and_reduces_size():
    context = (
        "Alpha Corp was founded in 1999 in Austin. "
        "The weather in Austin is warm in July. "
        "Beta Inc acquired Alpha Corp in 2021 for 400 million dollars. "
        "Many employees enjoy coffee in the morning. "
        "Beta Inc has its headquarters in Seattle, Washington. "
        "The office building has twelve floors and a rooftop garden."
    )
    question = "Where is the headquarters of the company that acquired Alpha Corp?"
    pruned, info = default_prune_context(question, context, keep_ratio=0.5)
    assert len(pruned) < len(context)
    assert info["kept_sentences"] < info["raw_sentences"]
    assert "Seattle" in pruned


def test_semantic_cache_hits_paraphrase_and_blocks_entity_mismatch():
    cache = SemanticCacheStore(similarity_threshold=0.5)
    ctx_hash = "abc123"
    cache.put("What is Falcon 9 payload to Low Earth Orbit?", ctx_hash, "22,800 kg", "TestModel")

    # Paraphrase with same entities should hit
    hit = cache.get("Falcon 9 payload to Low Earth Orbit?", ctx_hash)
    assert hit is not None
    assert hit[0].answer == "22,800 kg"

    # Changed entity/number should miss
    miss_entity = cache.get("What is Falcon 9 payload to Geostationary Orbit?", ctx_hash)
    assert miss_entity is None

    # Different context hash should miss
    miss_ctx = cache.get("What is Falcon 9 payload to Low Earth Orbit?", "other_hash")
    assert miss_ctx is None


def test_v2_pruning_and_faiss_cache_with_entity_guard():
    context = (
        "Alpha Corp was founded in 1999 in Austin. "
        "The weather in Austin is warm in July. "
        "Beta Inc acquired Alpha Corp in 2021 for 400 million dollars. "
        "Many employees enjoy coffee in the morning. "
        "Beta Inc has its headquarters in Seattle, Washington. "
        "The office building has twelve floors and a rooftop garden."
    )
    pruned, info = prune_context(
        "Where is the headquarters of the company that acquired Alpha Corp?",
        context,
        keep_ratio=0.5,
        use_embeddings=False,
    )
    assert info["kept_sentences"] < info["raw_sentences"]
    assert "Seattle" in pruned

    class FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            vecs = []
            for t in texts:
                v = np.zeros(384, dtype="float32")
                v[0] = 1.0 if "Falcon" in t else 0.0
                v[1] = 0.2
                v /= np.linalg.norm(v)
                vecs.append(v)
            return np.array(vecs, dtype="float32")

    with patch("app.cache.get_embedder", return_value=FakeEmbedder()):
        cache = FAISSSemanticCache(threshold=0.90)
        cache.put("What is Falcon 9 payload to Low Earth Orbit?", "h1", "22,800 kg", "Groq")
        hit = cache.get("Falcon 9 payload to Low Earth Orbit?", "h1")
        assert hit is not None
        assert hit[0].answer == "22,800 kg"

        # Changed entity must miss despite identical vector
        assert cache.get("What is Falcon 9 payload to Geostationary Orbit?", "h1") is None
        # Different context hash must miss
        assert cache.get("Falcon 9 payload to Low Earth Orbit?", "h2") is None


def test_settings_track_cost_defaults_false_and_toggles(client: TestClient):
    s0 = client.get("/api/settings").json()
    assert s0["track_cost"] is False

    s1 = client.put("/api/settings", json={"track_cost": True}).json()
    assert s1["track_cost"] is True
    assert client.get("/api/settings").json()["track_cost"] is True


def test_models_crud_and_secret_masking(client: TestClient):
    resp = client.post(
        "/api/models",
        json={
            "name": "Groq Primary",
            "provider": "Groq",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key": "gsk_super_secret_key_12345",
            "model_id": "llama-3.3-70b-versatile",
            "input_price_per_1m": 0.59,
            "output_price_per_1m": 0.79,
            "role": "general",
        },
    )
    assert resp.status_code == 200
    created = resp.json()
    assert created["is_default"] is True
    assert "api_key" not in created
    assert created["api_key_masked"].startswith("gsk_")
    assert created["api_key_masked"].endswith("2345")

    # Update without overwriting API key
    upd = client.put(f"/api/models/{created['id']}", json={"name": "Groq 70B Updated"})
    assert upd.status_code == 200
    assert upd.json()["name"] == "Groq 70B Updated"

    # Delete
    d = client.delete(f"/api/models/{created['id']}")
    assert d.status_code == 200
    assert client.get("/api/models").json() == []


def test_chat_baseline_vs_framework_and_comparison_suite(client: TestClient):
    m_res = client.post(
        "/api/models",
        json={
            "name": "Primary Model",
            "provider": "Groq",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key": "gsk_test_1234567890",
            "model_id": "llama-3.3-70b-versatile",
            "input_price_per_1m": 1.0,
            "output_price_per_1m": 2.0,
            "role": "general",
        },
    )
    model_id = m_res.json()["id"]

    def fake_llm(model_cfg, messages, temperature=0.2, max_tokens=512, timeout=45.0):
        prompt_text = " ".join(m["content"] for m in messages)
        p_tok = max(10, len(prompt_text) // 4)
        return {
            "answer": "Redmond, Washington",
            "prompt_tokens": p_tok,
            "completion_tokens": 5,
            "total_tokens": p_tok + 5,
            "cost_usd": round((p_tok * 1.0 + 5 * 2.0) / 1_000_000, 8),
            "latency_ms": 120.0,
            "tokens_per_sec": 41.6,
            "model_id": model_cfg["model_id"],
            "model_name": model_cfg["name"],
        }

    with patch("app.framework.call_chat_completion", side_effect=fake_llm):
        # 1. Baseline chat
        r1 = client.post(
            "/api/chat",
            json={
                "model_id": model_id,
                "message": "Where is Microsoft HQ?",
                "context": "A " * 200 + "Microsoft HQ is in Redmond, Washington.",
                "framework_enabled": False,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["assistant_message"]["framework_enabled"] is False
        assert d1["assistant_message"]["tokens_saved"] == 0

        # 2. Framework ON chat (same question & context -> second call hits cache!)
        r2 = client.post(
            "/api/chat",
            json={
                "conversation_id": d1["conversation_id"],
                "model_id": model_id,
                "message": "Where is Microsoft HQ?",
                "context": "Sentence one. Sentence two. Sentence three. Microsoft HQ is in Redmond, Washington.",
                "framework_enabled": True,
                "keep_ratio": 0.5,
            },
        )
        assert r2.status_code == 200
        assert r2.json()["assistant_message"]["framework_enabled"] is True

        r3 = client.post(
            "/api/chat",
            json={
                "conversation_id": d1["conversation_id"],
                "model_id": model_id,
                "message": "Where is Microsoft HQ?",
                "context": "Sentence one. Sentence two. Sentence three. Microsoft HQ is in Redmond, Washington.",
                "framework_enabled": True,
            },
        )
        assert r3.status_code == 200
        assert r3.json()["assistant_message"]["cache_hit"] is True
        assert r3.json()["assistant_message"]["total_tokens"] == 0

        # 3. Automated Comparison Run
        run_resp = client.post(
            "/api/tests/run",
            json={
                "run_name": "Unit Test Run",
                "model_id": model_id,
                "custom_cases": [
                    {
                        "case_id": "c1",
                        "category": "QA",
                        "question": "Where is Microsoft HQ?",
                        "context": "Filler sentence one. Filler sentence two. Filler sentence three. Microsoft HQ is in Redmond, Washington.",
                        "expected_answer": "Redmond, Washington",
                    }
                ],
            },
        )
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        assert run_data["status"] == "completed"
        assert len(run_data["results"]) == 1
        assert run_data["results"][0]["base_f1"] == 1.0
        assert run_data["results"][0]["fw_f1"] == 1.0


def test_partial_cache_delta_reuse_and_history_compression():
    # O(1) structured memory state keeps recent turns and distills older ones
    history = [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "Explain Python decorators briefly."},
        {"role": "assistant", "content": "Decorators wrap functions."},
        {"role": "user", "content": "Thanks!"},
        {"role": "assistant", "content": "You're welcome!"},
    ]
    mem_block, recent, info = build_memory_state("Show me a Python decorator example", history, keep_recent=2)
    assert info["history_turns_kept"] == 2
    assert len(recent) == 2
    assert "Python" in mem_block

    # Partial cache delta reuse on slightly twisted query
    pipe = OptimizationPipeline(
        cache=SemanticCacheStore(similarity_threshold=0.85),
        pruner_fn=default_prune_context,
    )
    long_ctx = (
        "Falcon 9 is a reusable rocket built by SpaceX. " * 15
        + "Falcon 9 carries 22,800 kg to Low Earth Orbit and 8,300 kg to Geostationary Transfer Orbit."
    )
    model_cfg = {
        "id": 1,
        "name": "TestModel",
        "model_id": "test",
        "base_url": "http://localhost",
        "api_key": "k",
        "input_price_per_1m": 0.0,
        "output_price_per_1m": 0.0,
    }

    def fake_llm(model_cfg, messages, temperature=0.2, max_tokens=512, timeout=45.0):
        txt = " ".join(m["content"] for m in messages)
        p_tok = max(10, len(txt) // 4)
        return {
            "answer": "22,800 kg to LEO",
            "prompt_tokens": p_tok,
            "completion_tokens": 6,
            "total_tokens": p_tok + 6,
            "cost_usd": 0.0,
            "latency_ms": 50.0,
            "tokens_per_sec": 120.0,
            "model_id": "test",
            "model_name": "TestModel",
        }

    with patch("app.framework.call_chat_completion", side_effect=fake_llm):
        opts = FrameworkOptions(enabled=True, enable_cache=True, enable_pruning=True)
        r1 = pipe.execute("What is Falcon 9 payload to Low Earth Orbit?", long_ctx, model_cfg, opts)
        assert r1["cache_hit"] is False

        r2 = pipe.execute(
            "What is Falcon 9 payload to Geostationary Transfer Orbit?", long_ctx, model_cfg, opts
        )
        assert r2["cache_hit"] is False
        assert r2["trace"].get("partial_cache_hit") is True
        assert "delta_cache" in r2["strategy"]
        assert r2["tokens_saved"] > 0


def test_exponential_methods_symbolic_token_comp_template_and_gatekeeper(client: TestClient):
    # 1. CSV & JSON symbolic offload (0 cloud tokens)
    csv_ctx = "id,region,revenue\n1,West,1200\n2,East,800\n3,West,1800\n4,North,500"
    res_csv = try_symbolic_offload("What is the total revenue for West?", csv_ctx)
    assert res_csv is not None and res_csv["solved"] is True and res_csv["answer"] == "3000"

    json_ctx = '[{"host":"s1","status":"active"},{"host":"s2","status":"offline"},{"host":"s3","status":"active"}]'
    res_json = try_symbolic_offload("How many active hosts?", json_ctx)
    assert res_json is not None and res_json["solved"] is True and res_json["answer"] == "2"

    # 2. Token-level compression drops filler while keeping entities, numbers, and negations
    compressed, tinfo = token_level_compress(
        "The PostgreSQL server basically listens on port 5432 and does not allow unauthenticated access."
    )
    assert tinfo["kept_words"] < tinfo["raw_words"]
    assert "PostgreSQL" in compressed and "5432" in compressed and "not" in compressed

    # 3. Parameterized template cache
    tcache = ParameterizedTemplateCache()
    tcache.put("What is Falcon 9 payload to Low Earth Orbit?", "ctx1", "22,800 kg")
    m = tcache.match("What is Starship payload to Geostationary Transfer Orbit?", "ctx1")
    assert m is not None

    # 4. Local SLM gatekeeper hook (0 cloud tokens when confident)
    pipe = OptimizationPipeline(cache=SemanticCacheStore(), pruner_fn=default_prune_context)
    pipe.register_local_gatekeeper(lambda q, ctx: ("42", 0.95))
    model_cfg = {
        "id": 1, "name": "Cloud", "model_id": "m", "base_url": "http://x", "api_key": "k",
        "input_price_per_1m": 0.0, "output_price_per_1m": 0.0,
    }
    gk_res = pipe.execute("What is 6 * 7?", "", model_cfg, FrameworkOptions(enabled=True))
    assert gk_res["strategy"] == "local_gatekeeper"
    assert gk_res["total_tokens"] == 0

    # 5. Expanded 12-case benchmark suite endpoint
    cases = client.get("/api/tests/cases").json()
    assert len(cases) == 12
