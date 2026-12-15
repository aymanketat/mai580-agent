"""Stage 16: freeze the Stage 15 agent's prompts, tool descriptions and settings (run once, before the config refactor).

    python scripts/freeze_stage15.py

Writes tests/fixtures/stage15_config_snapshot.json. tests/test_stage16.py then proves that the config-driven code with
config/v001.json produces exactly these bytes, so moving the editable values into a file changed nothing.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENAI_API_KEY", "sk-offline-tests-no-real-key")
os.environ["REFLECTION"] = "0"

from langchain_core.messages import AIMessage, HumanMessage                  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool       # noqa: E402

from app import guards, nodes, rag, state                                      # noqa: E402
from app.tools import TOOLS                                                    # noqa: E402


class Recorder:
    def __init__(self):
        self.seen = None

    def invoke(self, messages, config=None):
        self.seen = messages
        return AIMessage("ok")


rec = Recorder()
nodes.model = rec                                                               # the answer node reads the module global
nodes.answer_general({"messages": [HumanMessage("hi")]})
snapshot = {
    "agent_prompt": nodes.AGENT_PROMPT.content,
    "grounded_rules": nodes.GROUNDED_RULES,
    "answer_general_system": rec.seen[0].content,
    "intent_guide": nodes.INTENT_GUIDE,
    "complexity_guide": nodes.COMPLEXITY_GUIDE,
    "tool_descriptions": {t.name: t.description for t in TOOLS},
    "tool_schemas": {t.name: convert_to_openai_tool(t) for t in TOOLS},
    "top_k": rag.TOP_K, "chunk_size": rag.DEFAULT_CHUNK_SIZE, "overlap": rag.DEFAULT_OVERLAP,
    "max_retries": state.MAX_RETRIES, "recursion_limit": state.RECURSION_LIMIT,
    "prompt_registry": list(guards.prompt_registry()),
}
out = ROOT / "tests" / "fixtures" / "stage15_config_snapshot.json"
out.write_text(json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {out} ({len(snapshot['prompt_registry'])} registry prompts, {len(TOOLS)} tools)")
