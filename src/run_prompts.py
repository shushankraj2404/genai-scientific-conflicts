import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from groq import Groq

ConflictCategory = Literal[
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]

class DirectConflictOutput(BaseModel):
    conflicting_claim: str = Field(description="The main claim on which the two papers disagree.")
    conflict_type: ConflictCategory = Field(description="One of the six predefined conflict categories.")
    explanation: str = Field(description="Two to four sentences explaining the scientific disagreement.")

class StructuredCoTOutput(BaseModel):
    paper_a_claim_and_method: str = Field(description="Core claim, method, and evaluation setup of Paper A.")
    paper_b_claim_and_method: str = Field(description="Core claim, method, and evaluation setup of Paper B.")
    root_cause_comparison: str = Field(description="Step-by-step comparison of why Paper A and Paper B reach different conclusions.")
    conflicting_claim: str = Field(description="The main claim on which the two papers disagree.")
    conflict_type: ConflictCategory = Field(description="One of the six predefined conflict categories.")
    explanation: str = Field(description="Two to four sentences explaining the scientific disagreement.")

SYSTEM_DEFINITIONS = """You are a scientific literature analyst detecting conflicts between two research papers.
Classify the disagreement into exactly one of these six categories:
- contradictory_results: The studies report opposing findings for the same question.
- methodological_disagreement: Differences in methods, data, metrics, or experimental setups lead to different conclusions.
- replication_failure: A later study cannot reproduce a result reported by an earlier study on the same task/benchmark.
- definition_scope_mismatch: The apparent conflict comes from different definitions, populations, task types, or conditions.
- effect_size_disagreement: Both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: A claim from an earlier paper is challenged by more recent evidence.

You MUST respond ONLY with a valid JSON object matching the requested schema.
"""

def run_experiment():
    client = Groq()
    inputs_path = Path("data/inputs/pairs_abstracts.json")
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    pairs = json.loads(inputs_path.read_text(encoding="utf-8-sig"))

    for pair in pairs:
        pair_id = pair["pair_id"]
        user_content = (
            f"Paper A Title: {pair['paper_a_title']}\n"
            f"Paper A Text:\n{pair['paper_a_text']}\n\n"
            f"Paper B Title: {pair['paper_b_title']}\n"
            f"Paper B Text:\n{pair['paper_b_text']}"
        )

        # Strategy 1: Zero-Shot Direct
        prompt_s1 = (
            "Identify the scientific conflict between Paper A and Paper B based on the text provided. "
            "Return JSON with exactly these keys: 'conflicting_claim', 'conflict_type', and 'explanation' (2-4 sentences).\n\n"
            + user_content
        )
        resp_s1 = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": SYSTEM_DEFINITIONS},
                {"role": "user", "content": prompt_s1},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        parsed_s1 = DirectConflictOutput.model_validate_json(resp_s1.choices[0].message.content)
        out_s1 = outputs_dir / f"{pair_id}_strategy1_zeroshot.json"
        out_s1.write_text(parsed_s1.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved {out_s1}")

        # Strategy 2: Structured Evidence Comparison (CoT)
        prompt_s2 = (
            "Analyze the scientific disagreement between Paper A and Paper B step by step:\n"
            "1. Summarize Paper A's core claim, methodology, and evaluation setup.\n"
            "2. Summarize Paper B's core claim, methodology, and evaluation setup.\n"
            "3. Compare them to determine whether the disagreement stems from failed replication, "
            "different evaluation metrics/methods, different task scopes, or direct contradiction.\n"
            "4. Return JSON with exactly these keys: 'paper_a_claim_and_method', 'paper_b_claim_and_method', "
            "'root_cause_comparison', 'conflicting_claim', 'conflict_type', and 'explanation' (2-4 sentences).\n\n"
            + user_content
        )
        resp_s2 = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": SYSTEM_DEFINITIONS},
                {"role": "user", "content": prompt_s2},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        parsed_s2 = StructuredCoTOutput.model_validate_json(resp_s2.choices[0].message.content)
        out_s2 = outputs_dir / f"{pair_id}_strategy2_structured_cot.json"
        out_s2.write_text(parsed_s2.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved {out_s2}")

if __name__ == "__main__":
    run_experiment()
