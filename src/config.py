"""Model configuration for LLM-as-semantic-search evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    openrouter_id: str
    input_cost_per_million: float
    output_cost_per_million: float
    context_window: int
    supports_structured_output: bool
    structured_output_notes: str
    category: str  # closed_frontier | closed_small | open_frontier | open_small


MODELS: dict[str, ModelConfig] = {
    # --- Closed-source frontier ---
    "claude-sonnet": ModelConfig(
        name="Claude Sonnet 4.6",
        openrouter_id="anthropic/claude-sonnet-4.6",
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
        context_window=1_000_000,
        supports_structured_output=True,
        structured_output_notes="Partial (prefill trick)",
        category="closed_frontier",
    ),
    "gpt-5.4": ModelConfig(
        name="GPT-5.4",
        openrouter_id="openai/gpt-5.4",
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
        context_window=1_000_000,
        supports_structured_output=True,
        structured_output_notes="json_schema with strict mode",
        category="closed_frontier",
    ),
    "gemini-pro": ModelConfig(
        name="Gemini 3.1 Pro",
        openrouter_id="google/gemini-3.1-pro-preview",
        input_cost_per_million=2.00,
        output_cost_per_million=8.00,
        context_window=1_000_000,
        supports_structured_output=True,
        structured_output_notes="response_mime_type",
        category="closed_frontier",
    ),
    # --- Closed-source small ---
    "gpt-5.4-nano": ModelConfig(
        name="GPT-5.4 Nano",
        openrouter_id="openai/gpt-5.4-nano",
        input_cost_per_million=0.20,
        output_cost_per_million=0.80,
        context_window=400_000,
        supports_structured_output=True,
        structured_output_notes="json_schema with strict mode",
        category="closed_small",
    ),
    "gemini-flash-lite": ModelConfig(
        name="Gemini 3.1 Flash Lite",
        openrouter_id="google/gemini-3.1-flash-lite-preview",
        input_cost_per_million=0.25,
        output_cost_per_million=1.00,
        context_window=1_000_000,
        supports_structured_output=True,
        structured_output_notes="response_mime_type",
        category="closed_small",
    ),
    # --- Open-source frontier ---
    "mimo-v2": ModelConfig(
        name="MiMo-V2-Pro",
        openrouter_id="xiaomi/mimo-v2-pro",
        input_cost_per_million=1.00,
        output_cost_per_million=4.00,
        context_window=1_000_000,
        supports_structured_output=False,
        structured_output_notes="TBD - test during eval",
        category="open_frontier",
    ),
    "deepseek-v3.2": ModelConfig(
        name="DeepSeek V3.2",
        openrouter_id="deepseek/deepseek-v3.2",
        input_cost_per_million=0.26,
        output_cost_per_million=1.10,
        context_window=164_000,
        supports_structured_output=False,
        structured_output_notes="TBD - test during eval",
        category="open_frontier",
    ),
    "qwen-plus": ModelConfig(
        name="Qwen3.6 Plus",
        openrouter_id="qwen/qwen3.6-plus",
        input_cost_per_million=0.325,
        output_cost_per_million=1.30,
        context_window=1_000_000,
        supports_structured_output=False,
        structured_output_notes="TBD - test during eval",
        category="open_frontier",
    ),
    # --- Open-source small ---
    "nemotron-3": ModelConfig(
        name="Nemotron 3 Super",
        openrouter_id="nvidia/nemotron-3-super-120b-a12b:free",
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
        context_window=1_000_000,
        supports_structured_output=False,
        structured_output_notes="TBD - test during eval",
        category="open_small",
    ),
    "qwen-flash": ModelConfig(
        name="Qwen3.5-Flash",
        openrouter_id="qwen/qwen3.5-flash",
        input_cost_per_million=0.065,
        output_cost_per_million=0.26,
        context_window=1_000_000,
        supports_structured_output=False,
        structured_output_notes="TBD - test during eval",
        category="open_small",
    ),
}


STRUCTURED_OUTPUT_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "search_results",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {"type": "integer"},
                }
            },
            "required": ["results"],
            "additionalProperties": False,
        },
    },
}


def get_models_by_category(category: str) -> list[ModelConfig]:
    return [m for m in MODELS.values() if m.category == category]
