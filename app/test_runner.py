from typing import Any

from app.db import Database
from app.framework import FrameworkOptions, OptimizationPipeline
from app.metrics import token_f1

DEFAULT_BENCHMARK_CASES: list[dict[str, str]] = [
    {
        "case_id": "multihop_1",
        "category": "Multi-Hop QA",
        "question": "Which city is the headquarters of the company that acquired GitHub in 2018?",
        "context": (
            "GitHub is a developer platform that allows developers to create, store, and manage their code. "
            "It was originally founded in 2008 by Tom Preston-Werner, Chris Wanstrath, PJ Hyett, and Scott Chacon. "
            "The platform became famous for hosting open-source software projects using Git version control. "
            "In June 2018, Microsoft announced an agreement to acquire GitHub for 7.5 billion dollars in stock. "
            "Many developers initially debated the acquisition on forums and social media. "
            "Microsoft is an American multinational technology corporation that develops software and cloud services. "
            "Microsoft's global corporate headquarters is located in Redmond, Washington. "
            "GitHub continues to operate independently as a subsidiary with its own developer community."
        ),
        "expected_answer": "Redmond, Washington",
    },
    {
        "case_id": "verbose_rag_1",
        "category": "Verbose Context",
        "question": "What is the maximum payload capacity of the Falcon 9 rocket to Low Earth Orbit?",
        "context": (
            "SpaceX was founded in 2002 with the goal of reducing space transportation costs. "
            "The company operates launch sites in Florida and California, including Cape Canaveral. "
            "Falcon 9 is a reusable, two-stage rocket designed and manufactured by SpaceX for the reliable transport of people and payloads into Earth orbit. "
            "The first stage is powered by nine Merlin engines burning rocket-grade kerosene and liquid oxygen. "
            "After stage separation, the first stage can autonomously land back on a drone ship or landing pad. "
            "This reusability significantly lowers the cost of access to space compared to expendable launch vehicles. "
            "Falcon 9 can lift a maximum payload of 22,800 kilograms to Low Earth Orbit when expended. "
            "For Geostationary Transfer Orbit, the maximum payload capacity is 8,300 kilograms. "
            "The rocket has completed hundreds of missions carrying Starlink satellites and Crew Dragon capsules."
        ),
        "expected_answer": "22,800 kilograms",
    },
    {
        "case_id": "repeat_cache_1",
        "category": "Cache Paraphrase",
        "question": "What is the Falcon 9 rocket's max payload to Low Earth Orbit?",
        "context": (
            "SpaceX was founded in 2002 with the goal of reducing space transportation costs. "
            "The company operates launch sites in Florida and California, including Cape Canaveral. "
            "Falcon 9 is a reusable, two-stage rocket designed and manufactured by SpaceX for the reliable transport of people and payloads into Earth orbit. "
            "The first stage is powered by nine Merlin engines burning rocket-grade kerosene and liquid oxygen. "
            "After stage separation, the first stage can autonomously land back on a drone ship or landing pad. "
            "This reusability significantly lowers the cost of access to space compared to expendable launch vehicles. "
            "Falcon 9 can lift a maximum payload of 22,800 kilograms to Low Earth Orbit when expended. "
            "For Geostationary Transfer Orbit, the maximum payload capacity is 8,300 kilograms. "
            "The rocket has completed hundreds of missions carrying Starlink satellites and Crew Dragon capsules."
        ),
        "expected_answer": "22,800 kilograms",
    },
    {
        "case_id": "hard_neg_1",
        "category": "Entity Guard (No False Hit)",
        "question": "What is the Falcon 9 rocket's max payload to Geostationary Transfer Orbit?",
        "context": (
            "SpaceX was founded in 2002 with the goal of reducing space transportation costs. "
            "The company operates launch sites in Florida and California, including Cape Canaveral. "
            "Falcon 9 is a reusable, two-stage rocket designed and manufactured by SpaceX for the reliable transport of people and payloads into Earth orbit. "
            "The first stage is powered by nine Merlin engines burning rocket-grade kerosene and liquid oxygen. "
            "After stage separation, the first stage can autonomously land back on a drone ship or landing pad. "
            "This reusability significantly lowers the cost of access to space compared to expendable launch vehicles. "
            "Falcon 9 can lift a maximum payload of 22,800 kilograms to Low Earth Orbit when expended. "
            "For Geostationary Transfer Orbit, the maximum payload capacity is 8,300 kilograms. "
            "The rocket has completed hundreds of missions carrying Starlink satellites and Crew Dragon capsules."
        ),
        "expected_answer": "8,300 kilograms",
    },
    {
        "case_id": "concise_1",
        "category": "Direct Factual",
        "question": "Who wrote the novel 1984?",
        "context": "",
        "expected_answer": "George Orwell",
    },
    {
        "case_id": "numeric_1",
        "category": "Numeric Extraction",
        "question": "In what year was the HTTP/2 protocol officially published as RFC 7540?",
        "context": (
            "The Hypertext Transfer Protocol has evolved significantly since the early days of the World Wide Web. "
            "HTTP/1.0 was documented in 1996, followed quickly by HTTP/1.1 in 1997 to address connection reuse. "
            "Google later developed an experimental protocol called SPDY to reduce web page load latency. "
            "Drawing heavily from SPDY, the IETF HTTPbis working group standardized HTTP/2. "
            "HTTP/2 introduces binary framing, header compression via HPACK, and multiplexed streams over a single TCP connection. "
            "It was officially published as RFC 7540 in May 2015. "
            "Later, HTTP/3 moved the transport layer from TCP to QUIC over UDP."
        ),
        "expected_answer": "2015",
    },
    {
        "case_id": "csv_offload_1",
        "category": "CSV Symbolic Offload",
        "question": "What is the total revenue for the West region?",
        "context": (
            "order_id,region,product,revenue\n"
            "101,West,Widget,1200\n"
            "102,East,Gadget,850\n"
            "103,West,Gadget,1800\n"
            "104,North,Widget,950\n"
            "105,West,Service,500\n"
            "106,South,Widget,1100\n"
            "107,East,Service,700\n"
            "108,South,Gadget,1300"
        ),
        "expected_answer": "3500",
    },
    {
        "case_id": "json_offload_1",
        "category": "JSON Symbolic Offload",
        "question": "How many active servers are in the cluster?",
        "context": (
            '[{"host": "srv-1", "status": "active", "cpu": 42}, '
            '{"host": "srv-2", "status": "maintenance", "cpu": 0}, '
            '{"host": "srv-3", "status": "active", "cpu": 68}, '
            '{"host": "srv-4", "status": "active", "cpu": 51}, '
            '{"host": "srv-5", "status": "offline", "cpu": 0}]'
        ),
        "expected_answer": "3",
    },
    {
        "case_id": "token_comp_1",
        "category": "Dense Token Compression",
        "question": "What is the default port used by PostgreSQL?",
        "context": (
            "PostgreSQL is actually a very powerful open-source relational database system that is basically used "
            "around the world for mission-critical applications. Typically, administrators configure firewall rules "
            "and connection pools before deploying it to production clusters. By default, the PostgreSQL server "
            "simply listens on TCP port 5432 for incoming client connections. Furthermore, developers generally use "
            "TLS encryption to secure database traffic across untrusted networks."
        ),
        "expected_answer": "5432",
    },
    {
        "case_id": "twisted_1",
        "category": "Twisted Follow-Up (Delta)",
        "question": "Which city is the headquarters of the company that acquired LinkedIn in 2016?",
        "context": (
            "GitHub is a developer platform founded in 2008. In June 2018, Microsoft announced an agreement to acquire GitHub. "
            "In 2016, Microsoft also acquired LinkedIn for 26.2 billion dollars. "
            "Microsoft's global corporate headquarters is located in Redmond, Washington."
        ),
        "expected_answer": "Redmond, Washington",
    },
    {
        "case_id": "reasoning_1",
        "category": "Complex Comparison",
        "question": "Compare the launch payload difference between Falcon 9 Low Earth Orbit and Geostationary Transfer Orbit.",
        "context": (
            "SpaceX was founded in 2002 to reduce space transportation costs. "
            "Falcon 9 can lift 22,800 kilograms to Low Earth Orbit when expended. "
            "For Geostationary Transfer Orbit, the maximum payload capacity is 8,300 kilograms. "
            "The difference in payload capacity is 14,500 kilograms."
        ),
        "expected_answer": "14,500 kilograms",
    },
    {
        "case_id": "code_qa_1",
        "category": "Technical Docs QA",
        "question": "Which HTTP status code does FastAPI return by default for a validation error?",
        "context": (
            "FastAPI is a modern web framework for building APIs with Python type hints. "
            "It uses Starlette for the web parts and Pydantic for the data validation parts. "
            "Automatic interactive documentation is generated at /docs using Swagger UI. "
            "When request data fails Pydantic validation, FastAPI automatically returns an HTTP 422 Unprocessable Entity response. "
            "Developers can also register custom exception handlers to override the default JSON format."
        ),
        "expected_answer": "422",
    },
]


def run_comparison_suite(
    db: Database,
    pipeline: OptimizationPipeline,
    primary_model: dict[str, Any],
    cheap_model: dict[str, Any] | None,
    options: FrameworkOptions,
    cases: list[dict[str, str]] | None = None,
    run_name: str = "Automated Comparison",
) -> dict[str, Any]:
    """Run every test case in Baseline (OFF) and Framework (ON) modes and persist results."""
    test_cases = cases or DEFAULT_BENCHMARK_CASES
    # Reset caches before a benchmark run so results are reproducible
    pipeline.cache.clear()
    if hasattr(pipeline, "template_cache"):
        pipeline.template_cache.clear()

    run_id = db.create_test_run(
        name=run_name,
        model_id=primary_model["id"],
        model_name=primary_model["name"],
        cheap_model_name=cheap_model["name"] if cheap_model else "",
        total_cases=len(test_cases),
    )

    try:
        for case in test_cases:
            base_res = pipeline.execute(
                question=case["question"],
                context=case.get("context", ""),
                selected_model=primary_model,
                options=FrameworkOptions(enabled=False),
                concise_qa=True,
                temperature=0.0,
                max_tokens=128,
            )
            fw_res = pipeline.execute(
                question=case["question"],
                context=case.get("context", ""),
                selected_model=primary_model,
                options=FrameworkOptions(
                    enabled=True,
                    enable_cache=options.enable_cache,
                    enable_pruning=options.enable_pruning,
                    enable_routing=options.enable_routing,
                    keep_ratio=options.keep_ratio,
                ),
                cheap_model=cheap_model,
                concise_qa=True,
                temperature=0.0,
                max_tokens=128,
            )

            expected = case["expected_answer"]
            base_f1 = token_f1(base_res["answer"], expected)
            fw_f1 = token_f1(fw_res["answer"], expected)

            tokens_saved = max(0, base_res["total_tokens"] - fw_res["total_tokens"])
            cost_saved = max(0.0, round(base_res["cost_usd"] - fw_res["cost_usd"], 8))

            db.add_test_result(
                run_id,
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "question": case["question"],
                    "context_text": case.get("context", ""),
                    "expected_answer": expected,
                    "base_answer": base_res["answer"],
                    "base_prompt_tokens": base_res["prompt_tokens"],
                    "base_completion_tokens": base_res["completion_tokens"],
                    "base_total_tokens": base_res["total_tokens"],
                    "base_cost_usd": base_res["cost_usd"],
                    "base_latency_ms": base_res["latency_ms"],
                    "base_f1": base_f1,
                    "fw_answer": fw_res["answer"],
                    "fw_prompt_tokens": fw_res["prompt_tokens"],
                    "fw_completion_tokens": fw_res["completion_tokens"],
                    "fw_total_tokens": fw_res["total_tokens"],
                    "fw_cost_usd": fw_res["cost_usd"],
                    "fw_latency_ms": fw_res["latency_ms"],
                    "fw_f1": fw_f1,
                    "fw_strategy": fw_res["strategy"],
                    "tokens_saved": tokens_saved,
                    "cost_saved_usd": cost_saved,
                },
            )
        db.complete_test_run(run_id, "completed")
    except Exception:
        db.complete_test_run(run_id, "failed")
        raise

    return db.get_test_run_detail(run_id)  # type: ignore[return-value]
