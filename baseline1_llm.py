import csv
import json
import os
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types


# Baseline run configuration
PED_ID = "ped_006"  # e.g. ped_001, ped_002, ped_003
LEVEL = "low"  # low | medium | high
MODEL_NAME = "gemini-3-flash-preview"

DATA_DIR = Path("data")


class Baseline1LLMResolver:
    """Baseline 1 target-object resolver using direct Gemini calls (no ADK)."""

    def __init__(self, ped_data: dict[str, Any], model_name: str):
        self.episode_id = ped_data.get("episode_id", "")
        self.objects = [self._strip_uncertainties(obj) for obj in ped_data.get("objects", [])]
        self.model_name = model_name
        self.client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

        all_types = self.get_all_types()
        self.system_prompt = (
            "You are a target-object resolver for robot queries. "
            "Your task is to identify target object IDs mentioned or implied by a query.\n"
            "Return ONLY valid JSON arrays, without markdown or explanation.\n"
            "If target is unique, return one ID. If ambiguous, return multiple IDs. "
            "If no match, return [].\n"
            f"Available object types in this PED: {all_types}"
        )

    @staticmethod
    def _strip_uncertainties(obj: dict[str, Any]) -> dict[str, Any]:
        attributes = []
        for attr in obj.get("attributes", []):
            attributes.append(
                {
                    "name": str(attr.get("name", "")).lower(),
                    "value": str(attr.get("value", "")).lower(),
                }
            )

        return {
            "id": obj.get("id", ""),
            "type": str(obj.get("type", "")).lower(),
            "attributes": attributes,
        }

    def get_all_types(self) -> list[str]:
        """Returns all unique object types from PED."""
        return sorted({obj["type"] for obj in self.objects})

    def get_objects_by_type(self, object_type: str) -> list[dict[str, Any]]:
        """Returns all objects of a given type, with full attributes."""
        object_type = object_type.lower().strip()
        return [obj for obj in self.objects if obj["type"] == object_type]

    def resolve_query(self, query: str) -> dict[str, Any]:
        """
        Returns decision dict:
        - strategy: ACT | ASK | ABORT
        - object_ids: list[str]
        - raw_response: str
        """
        selected_types, raw_types_response = self._select_relevant_types(query)

        candidate_objects: list[dict[str, Any]] = []
        for object_type in selected_types:
            candidate_objects.extend(self.get_objects_by_type(object_type))

        if not candidate_objects:
            raw_response = raw_types_response
            object_ids = []
        else:
            raw_response = self._select_target_ids(query, candidate_objects)
            object_ids = self._parse_object_ids(raw_response)

            candidate_ids = {obj["id"] for obj in candidate_objects}
            object_ids = [obj_id for obj_id in object_ids if obj_id in candidate_ids]

        if len(object_ids) == 0:
            strategy = "ABORT"
        elif len(object_ids) == 1:
            strategy = "ACT"
        else:
            strategy = "ASK"

        return {
            "strategy": strategy,
            "object_ids": object_ids,
            "raw_response": (
                f"types_response={raw_types_response}\n"
                f"target_response={raw_response}"
            ),
        }

    def _generate_text(self, user_prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=self.system_prompt,
            ),
        )

        if hasattr(response, "text") and response.text:
            return response.text.strip()

        texts: list[str] = []
        for candidate in getattr(response, "candidates", []) or []:
            content = getattr(candidate, "content", None)
            if not content:
                continue
            for part in getattr(content, "parts", []) or []:
                text = getattr(part, "text", None)
                if text:
                    texts.append(text)
        return "\n".join(texts).strip()

    def _select_relevant_types(self, query: str) -> tuple[list[str], str]:
        prompt = (
            "Step 1: choose relevant object types for this query.\n"
            "Return ONLY JSON array of type names from available types.\n"
            "If no type is relevant, return [].\n\n"
            f"Query: {query}"
        )
        raw = self._generate_text(prompt)
        parsed = self._parse_str_list(raw)
        available = set(self.get_all_types())
        selected = [t for t in parsed if t in available]
        return selected, raw

    def _select_target_ids(self, query: str, candidate_objects: list[dict[str, Any]]) -> str:
        prompt = (
            "Step 2: from candidate objects, choose target object IDs for the query.\n"
            "Use attributes and meaning of query.\n"
            "Return ONLY JSON array of object IDs.\n"
            "Return one ID if unique target, multiple IDs if ambiguous, [] if no match.\n\n"
            f"Query: {query}\n"
            f"Candidate objects JSON: {json.dumps(candidate_objects, ensure_ascii=True)}"
        )
        return self._generate_text(prompt)

    @staticmethod
    def _parse_str_list(response: str) -> list[str]:
        response = response.strip()
        candidates = [response]
        if "[" in response and "]" in response:
            start = response.find("[")
            end = response.rfind("]") + 1
            candidates.append(response[start:end])

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue

            if isinstance(parsed, list):
                cleaned: list[str] = []
                seen = set()
                for item in parsed:
                    if isinstance(item, str):
                        value = item.strip().lower()
                        if value and value not in seen:
                            seen.add(value)
                            cleaned.append(value)
                return cleaned

        return []

    @staticmethod
    def _parse_object_ids(response: str) -> list[str]:
        return Baseline1LLMResolver._parse_str_list(response)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def process_queries(
    ped_path: Path,
    queries_path: Path,
    output_path: Path,
    model_name: str,
) -> None:
    ped_data = load_json(ped_path)
    resolver = Baseline1LLMResolver(ped_data=ped_data, model_name=model_name)

    rows_out = []

    with queries_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            query_id = row.get("query_id", "")
            episode_id = row.get("episode_id", "")
            query = row.get("query", "")
            query_type = row.get("query_type", "")
            gt_strategy = row.get("ground_truth_strategy", "")
            gt_target_object = row.get("target_object", "")

            if not query.strip():
                continue

            print("-" * 50)
            print(f"Processing query {i}: {query}")
            result = resolver.resolve_query(query)
            print(f"Predicted strategy: {result['strategy']}, object_ids: {result['object_ids']}")
            print(f"Ground truth strategy: {gt_strategy}, target_object: {gt_target_object}")
            object_ids = result["object_ids"]

            rows_out.append(
                {
                    "query_id": query_id,
                    "episode_id": episode_id,
                    "query": query,
                    "query_type": query_type,
                    "ground_truth_strategy": gt_strategy,
                    "ground_truth_target_object": gt_target_object,
                    "predicted_strategy": result["strategy"],
                    "predicted_object_ids": "|".join(object_ids),
                    "predicted_target_object": object_ids[0] if len(object_ids) == 1 else "",
                    "raw_agent_response": result["raw_response"],
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "query_id",
            "episode_id",
            "query",
            "query_type",
            "ground_truth_strategy",
            "ground_truth_target_object",
            "predicted_strategy",
            "predicted_object_ids",
            "predicted_target_object",
            "raw_agent_response",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Saved baseline-1 results to: {output_path}")
    print(f"Processed {len(rows_out)} queries from: {queries_path}")


def build_paths(ped_id: str, level: str) -> tuple[Path, Path, Path]:
    ped_path = DATA_DIR / ped_id / f"ped_{level}.json"
    queries_path = DATA_DIR / ped_id / f"queries_{level}.csv"
    output_path = DATA_DIR / ped_id / f"queries_{level}_baseline1_llm_results.csv"
    return ped_path, queries_path, output_path


def main() -> None:
    ped_path, queries_path, output_path = build_paths(PED_ID, LEVEL)

    if not ped_path.exists():
        raise FileNotFoundError(f"PED file not found: {ped_path}")
    if not queries_path.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_path}")

    process_queries(
        ped_path=ped_path,
        queries_path=queries_path,
        output_path=output_path,
        model_name=MODEL_NAME,
    )


if __name__ == "__main__":
    main()
