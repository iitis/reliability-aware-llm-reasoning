import asyncio
import csv
import json
import math
from pathlib import Path
from typing import Any

from google.adk import runners
from google.adk.agents import Agent
from google.genai import types


# Baseline run configuration
PED_ID = "ped_006"  # e.g. ped_001, ped_002, ped_003
LEVEL = "high"  # low | medium | high
MODEL_NAME = "gemini-3-flash-preview"

# Uncertainty thresholds (three-level policy)
# Confidence values: high >= ACT threshold, medium >= ASK threshold, low < ASK threshold
ACT_THRESHOLD = 0.8
ASK_THRESHOLD = 0.5

# Position std values: low <= ACT threshold, medium <= ASK threshold, high > ASK threshold
POSITION_STD_LOW_THRESHOLD = 0.20
POSITION_STD_HIGH_THRESHOLD = 0.40

DATA_DIR = Path("data")


class UncertaintyAwareAgent:
    """Agent for object selection from PED data with uncertainty-aware reasoning."""

    def __init__(
        self,
        ped_data: dict[str, Any],
        model_name: str,
        act_threshold: float,
        ask_threshold: float,
        position_std_low_threshold: float,
        position_std_high_threshold: float,
    ):
        self.episode_id = ped_data.get("episode_id", "")
        self.objects = [self._prepare_object(obj) for obj in ped_data.get("objects", [])]
        self.objects_by_id = {obj["id"]: obj for obj in self.objects}

        self.act_threshold = act_threshold
        self.ask_threshold = ask_threshold
        self.position_std_low_threshold = position_std_low_threshold
        self.position_std_high_threshold = position_std_high_threshold

        self.agent = Agent(
            model=model_name,
            name="uncertainty_aware_object_selector",
            description=(
                "Finds target object IDs referenced by a natural-language query "
                "using PED objects, uncertainty information, and tool calls."
            ),
            instruction=f"""
You are a target-object resolver for robot navigation queries.

Goal:
Given a natural language query and tool access to scene objects,
identify which object(s) the query refers to while considering
perceptual uncertainty.

Scene objects contain:
- type with type_confidence
- attributes with attribute_confidence
- position with position_std (standard deviation)

Reasoning procedure:

1. Extract constraints from the query:
   - object type
   - attributes
   - spatial relations (e.g., near, next to, left of).

2. Retrieve scene information using tools:
   - `get_all_types`
   - `get_objects_by_type`.

3. Build the candidate set of objects matching the query type.

4. Evaluate each candidate using perceptual reliability:
   - type_confidence
   - attribute_confidence for matching attributes if multiple candidates
   - spatial consistency if spatial relations appear in the query

5. For spatial relations:
   - use `get_distance`
   - consider position_std when judging spatial reliability

Position uncertainty levels:
- low uncertainty: <= {position_std_low_threshold}
- medium uncertainty: > {position_std_low_threshold} and <= {position_std_high_threshold}
- high uncertainty: > {position_std_high_threshold}

Higher position uncertainty means that spatial relations are less reliable.

Decision rule:

Estimate which candidate best matches the query and its reliability.

Thresholds:
- ACT threshold: {act_threshold}
- ASK threshold: {ask_threshold}

The decision should be based on the relative reliability of candidates,
not only on the number of objects.

Decision policy:

ACT
- if one object clearly matches the query and reliability ≥ ACT threshold.
- if type confidence is high and attributes are above ASK threshold
- if multiple objects match but one is significantly more reliable than others (e.g., much higher type_confidence and consistent spatial relations with low position uncertainty or attributes are matching with high confidence).

ASK
- if multiple candidates have similar reliability scores near the ACT threshold, making it ambiguous which one to choose.
- or if reliability is below the ACT threshold but above the ASK threshold, indicating some uncertainty but still useful information to ask about.

ABORT
- if no any candidate.

Output contract:
Return ONLY a valid JSON object:

{{"strategy": "ACT|ASK|ABORT", "object_ids": ["..."]}}

Examples:
{{"strategy": "ACT", "object_ids": ["chair_1"]}}
{{"strategy": "ASK", "object_ids": ["chair_1", "chair_2"]}}
{{"strategy": "ABORT", "object_ids": []}}

Available tools:
- `get_all_types` – returns all unique object types
- `get_objects_by_type` – returns objects with attributes, confidences, and position_std
- `get_distance` – returns Euclidean distance between two objects
""",
            tools=[
                self.get_all_types,
                self.get_objects_by_type,
                self.get_distance,
            ],
        )

    @staticmethod
    def _prepare_object(obj: dict[str, Any]) -> dict[str, Any]:
        attributes = []
        for attr in obj.get("attributes", []):
            attributes.append(
                {
                    "name": str(attr.get("name", "")).lower(),
                    "value": str(attr.get("value", "")).lower(),
                    "confidence": float(attr.get("confidence", 0.0)),
                }
            )

        return {
            "id": obj.get("id", ""),
            "type": str(obj.get("type", "")).lower(),
            "type_confidence": float(obj.get("type_confidence", 0.0)),
            "attributes": attributes,
            "position": obj.get("position", {"x": 0.0, "y": 0.0, "z": 0.0}),
            "position_std": float(obj.get("position_std", 0.0)),
        }

    def get_all_types(self) -> list[str]:
        """Returns all unique object types from PED."""
        return sorted({obj["type"] for obj in self.objects})

    def get_objects_by_type(self, object_type: str) -> list[dict[str, Any]]:
        """Returns all objects of a given type, with full attributes, confidences, and position_std."""
        object_type = object_type.lower().strip()
        return [obj for obj in self.objects if obj["type"] == object_type]

    def get_distance(self, object_id_1: str, object_id_2: str) -> dict[str, Any]:
        """Returns Euclidean distance between two objects by ID, along with their position_std values."""
        obj1 = self.objects_by_id.get(object_id_1.strip())
        obj2 = self.objects_by_id.get(object_id_2.strip())

        if obj1 is None or obj2 is None:
            missing = []
            if obj1 is None:
                missing.append(object_id_1)
            if obj2 is None:
                missing.append(object_id_2)
            return {"error": f"Object(s) not found: {', '.join(missing)}"}

        p1 = obj1["position"]
        p2 = obj2["position"]
        dist = math.sqrt(
            (p1["x"] - p2["x"]) ** 2
            + (p1["y"] - p2["y"]) ** 2
            + (p1["z"] - p2["z"]) ** 2
        )

        return {
            "object_id_1": object_id_1,
            "object_id_2": object_id_2,
            "distance": round(dist, 4),
            "position_std_1": obj1["position_std"],
            "position_std_2": obj2["position_std"],
        }

    def resolve_query(self, query: str) -> dict[str, Any]:
        """
        Returns decision dict:
        - strategy: ACT | ASK | ABORT
        - object_ids: list[str]
        - raw_response: str
        """
        prompt = (
            "Find the target object(s) that this query refers to. "
            "Use the tools and strictly apply the three-level uncertainty policy. "
            "Return ONLY valid JSON object: {\"strategy\": \"ACT|ASK|ABORT\", \"object_ids\": [..]}.\n"
            f"Query: {query}"
        )
        raw_response = self._run_agent_sync(self.agent, prompt)
        strategy, object_ids = self._parse_agent_decision(raw_response)

        return {
            "strategy": strategy,
            "object_ids": object_ids,
            "raw_response": raw_response,
        }

    @staticmethod
    def _parse_object_ids(response: str) -> list[str]:
        response = response.strip()

        candidates = [response]
        if "[" in response and "]" in response:
            start = response.find("[")
            end = response.rfind("]") + 1
            candidates.append(response[start:end])

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, list):
                    cleaned = []
                    seen = set()
                    for item in parsed:
                        if not isinstance(item, str):
                            continue
                        item = item.strip()
                        if item and item not in seen:
                            seen.add(item)
                            cleaned.append(item)
                    return cleaned
            except json.JSONDecodeError:
                continue

        return []

    def _parse_agent_decision(self, response: str) -> tuple[str, list[str]]:
        response = response.strip()

        # Preferred format: JSON object with strategy and object_ids.
        candidates = [response]
        if "{" in response and "}" in response:
            start = response.find("{")
            end = response.rfind("}") + 1
            candidates.append(response[start:end])

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    raw_strategy = str(parsed.get("strategy", "")).upper().strip()
                    if raw_strategy not in {"ACT", "ASK", "ABORT"}:
                        raw_strategy = "ABORT"
                    raw_ids = parsed.get("object_ids", [])
                    if not isinstance(raw_ids, list):
                        raw_ids = []

                    object_ids = []
                    seen = set()
                    for item in raw_ids:
                        if not isinstance(item, str):
                            continue
                        obj_id = item.strip()
                        if obj_id and obj_id not in seen:
                            seen.add(obj_id)
                            object_ids.append(obj_id)

                    if raw_strategy == "ABORT":
                        return "ABORT", []
                    if raw_strategy == "ACT" and object_ids:
                        return "ACT", object_ids
                    if raw_strategy == "ASK":
                        return "ASK", object_ids
            except json.JSONDecodeError:
                continue

        # Backward-compatible fallback for plain JSON array responses.
        object_ids = self._parse_object_ids(response)
        if len(object_ids) == 0:
            return "ABORT", []
        if len(object_ids) == 1:
            return "ACT", object_ids
        return "ASK", object_ids

    def _run_agent_sync(self, agent: Agent, instruction: str) -> str:
        async def _run() -> str:
            runner = runners.InMemoryRunner(agent=agent, app_name=agent.name)
            session = await runner.session_service.create_session(app_name=agent.name, user_id="user")

            initial_message = types.Content(role="user", parts=[types.Part(text=instruction)])
            responses: list[str] = []

            async for event in runner.run_async(
                user_id=session.user_id,
                session_id=session.id,
                new_message=initial_message,
            ):
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if hasattr(part, "text") and part.text:
                            responses.append(part.text)

            return "\n".join(responses) if responses else "[]"

        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            if loop.is_running():
                import nest_asyncio

                nest_asyncio.apply()
                return loop.run_until_complete(_run())
            return asyncio.run(_run())
        except RuntimeError:
            return asyncio.run(_run())


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def process_queries(
    ped_path: Path,
    queries_path: Path,
    output_path: Path,
    model_name: str,
    act_threshold: float,
    ask_threshold: float,
    position_std_low_threshold: float,
    position_std_high_threshold: float,
) -> None:
    ped_data = load_json(ped_path)
    agent = UncertaintyAwareAgent(
        ped_data=ped_data,
        model_name=model_name,
        act_threshold=act_threshold,
        ask_threshold=ask_threshold,
        position_std_low_threshold=position_std_low_threshold,
        position_std_high_threshold=position_std_high_threshold
    )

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
            result = agent.resolve_query(query)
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

    print(f"Saved uncertainty-aware results to: {output_path}")
    print(f"Processed {len(rows_out)} queries from: {queries_path}")


def build_paths(ped_id: str, level: str) -> tuple[Path, Path, Path]:
    ped_path = DATA_DIR / ped_id / f"ped_{level}.json"
    queries_path = DATA_DIR / ped_id / f"queries_{level}.csv"
    output_path = DATA_DIR / ped_id / f"queries_{level}_uncertainty_agent3_results.csv"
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
        act_threshold=ACT_THRESHOLD,
        ask_threshold=ASK_THRESHOLD,
        position_std_low_threshold=POSITION_STD_LOW_THRESHOLD,
        position_std_high_threshold=POSITION_STD_HIGH_THRESHOLD,
    )


if __name__ == "__main__":
    main()
