from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class ResearchState(TypedDict):
    prompt: str
    notes: list[str]


class EditingState(TypedDict):
    draft: str
    edited_draft: str


class BlogState(TypedDict, total=False):
    prompt: str
    research_notes: list[str]
    outline: list[str]
    draft: str
    edited_draft: str
    final_article: str
    stage: str
    awaiting_approval: bool
    approved: bool
    approval_feedback: str
    agent_thought: str
    article_path: str


def _collect_research_notes(state: ResearchState) -> ResearchState:
    prompt = state["prompt"]
    notes = [
        f"Define the core context of '{prompt}'.",
        f"Gather recent facts and trends related to '{prompt}'.",
    ]
    return {"prompt": prompt, "notes": notes}


def _refine_research_notes(state: ResearchState) -> ResearchState:
    notes = list(state["notes"])
    notes.append("Cross-check notes for factual consistency and remove duplicates.")
    return {"prompt": state["prompt"], "notes": notes}


def _editor_review(state: EditingState) -> EditingState:
    revised = state["draft"].strip()
    if not revised.endswith("\n"):
        revised += "\n"
    revised += "\nEdited for clarity, flow, and consistency."
    return {"draft": state["draft"], "edited_draft": revised}


def _editor_finalize(state: EditingState) -> EditingState:
    finalized = state["edited_draft"].replace("  ", " ")
    return {"draft": state["draft"], "edited_draft": finalized}


def _build_research_subgraph():
    graph = StateGraph(ResearchState)
    graph.add_node("researcher_collect", _collect_research_notes)
    graph.add_node("researcher_refine", _refine_research_notes)
    graph.add_edge(START, "researcher_collect")
    graph.add_edge("researcher_collect", "researcher_refine")
    graph.add_edge("researcher_refine", END)
    return graph.compile()


def _build_editing_subgraph():
    graph = StateGraph(EditingState)
    graph.add_node("editor_review", _editor_review)
    graph.add_node("editor_finalize", _editor_finalize)
    graph.add_edge(START, "editor_review")
    graph.add_edge("editor_review", "editor_finalize")
    graph.add_edge("editor_finalize", END)
    return graph.compile()


RESEARCH_SUBGRAPH = _build_research_subgraph()
EDITING_SUBGRAPH = _build_editing_subgraph()


def _entry_router(state: BlogState) -> dict[str, Any]:
    return {"agent_thought": "Routing workflow based on current stage."}


def _route_from_entry(state: BlogState) -> Literal[
    "research", "outline", "approval", "writer", "editing", "publish", "__end__"
]:
    if state.get("stage") == "complete":
        return "__end__"
    if state.get("awaiting_approval"):
        return "writer" if state.get("approved") else "__end__"
    stage = state.get("stage")
    if stage == "researched":
        return "outline"
    if stage == "outlined":
        return "approval"
    if stage == "drafted":
        return "editing"
    if stage == "edited":
        return "publish"
    return "research"


def _run_research(state: BlogState) -> BlogState:
    result = RESEARCH_SUBGRAPH.invoke({"prompt": state["prompt"], "notes": []})
    return {
        "research_notes": result["notes"],
        "stage": "researched",
        "agent_thought": "Research agents collected and refined factual notes.",
    }


def _build_outline(state: BlogState) -> BlogState:
    prompt = state["prompt"]
    outline = [
        f"Introduction to {prompt}",
        f"Current landscape of {prompt}",
        f"Challenges and opportunities in {prompt}",
        f"Future outlook for {prompt}",
    ]
    return {
        "outline": outline,
        "stage": "outlined",
        "agent_thought": "Writer prepared a structured outline for approval.",
    }


def _outline_approval_gate(state: BlogState) -> BlogState:
    approved = bool(state.get("approved", False))
    if approved:
        return {
            "awaiting_approval": False,
            "stage": "approved",
            "agent_thought": "Outline approved by human reviewer.",
        }
    return {
        "awaiting_approval": True,
        "stage": "awaiting_outline_approval",
        "agent_thought": "Paused for human approval on outline.",
    }


def _route_after_approval(state: BlogState) -> Literal["writer", "__end__"]:
    return "__end__" if state.get("awaiting_approval") else "writer"


def _write_draft(state: BlogState) -> BlogState:
    sections = "\n".join(f"## {item}\n{item} details." for item in state["outline"])
    draft = f"# {state['prompt']}\n\n{sections}\n"
    feedback = state.get("approval_feedback")
    if feedback:
        draft += f"\nReviewer feedback addressed: {feedback}\n"
    return {
        "draft": draft,
        "stage": "drafted",
        "agent_thought": "Writer generated the first full draft.",
    }


def _run_editing(state: BlogState) -> BlogState:
    edited = EDITING_SUBGRAPH.invoke({"draft": state["draft"], "edited_draft": ""})
    return {
        "edited_draft": edited["edited_draft"],
        "stage": "edited",
        "agent_thought": "Editor subgraph refined structure and readability.",
    }


def _publish(state: BlogState) -> BlogState:
    return {
        "final_article": state["edited_draft"],
        "stage": "complete",
        "agent_thought": "Article finalized and ready for publication.",
    }


def _build_blog_graph():
    graph = StateGraph(BlogState)
    graph.add_node("entry_router", _entry_router)
    graph.add_node("research", _run_research)
    graph.add_node("outline", _build_outline)
    graph.add_node("approval", _outline_approval_gate)
    graph.add_node("writer", _write_draft)
    graph.add_node("editing", _run_editing)
    graph.add_node("publish", _publish)

    graph.add_edge(START, "entry_router")
    graph.add_conditional_edges(
        "entry_router",
        _route_from_entry,
        {
            "research": "research",
            "outline": "outline",
            "approval": "approval",
            "writer": "writer",
            "editing": "editing",
            "publish": "publish",
            "__end__": END,
        },
    )
    graph.add_edge("research", "outline")
    graph.add_edge("outline", "approval")
    graph.add_conditional_edges(
        "approval",
        _route_after_approval,
        {"writer": "writer", "__end__": END},
    )
    graph.add_edge("writer", "editing")
    graph.add_edge("editing", "publish")
    graph.add_edge("publish", END)
    return graph.compile()


BLOG_GRAPH = _build_blog_graph()


def _slugify_prompt(prompt: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", prompt.strip().lower()).strip("-")
    return slug or "blog-article"


def _write_markdown_file(
    final_article: str, prompt: str, output_dir: str = "output"
) -> str:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    base_name = _slugify_prompt(prompt)
    file_path = target_dir / f"{base_name}.md"
    suffix = 1
    while file_path.exists():
        file_path = target_dir / f"{base_name}-{suffix}.md"
        suffix += 1

    file_path.write_text(final_article, encoding="utf-8")
    return str(file_path)


def run_blog_generation(
    prompt: str, output_dir: str = "output", write_markdown: bool = True
) -> BlogState:
    state = BLOG_GRAPH.invoke({"prompt": prompt})
    if write_markdown and state.get("final_article"):
        state["article_path"] = _write_markdown_file(
            state["final_article"], prompt, output_dir
        )
    return state


def resume_blog_generation(
    paused_state: BlogState,
    approved: bool,
    feedback: str = "",
    output_dir: str = "output",
    write_markdown: bool = True,
) -> BlogState:
    resume_input: BlogState = {
        **paused_state,
        "approved": approved,
        "approval_feedback": feedback,
        "awaiting_approval": False if approved else paused_state.get("awaiting_approval", False),
    }
    state = BLOG_GRAPH.invoke(resume_input)
    if write_markdown and state.get("final_article"):
        state["article_path"] = _write_markdown_file(
            state["final_article"], state.get("prompt", "blog-article"), output_dir
        )
    return state


def stream_blog_generation(prompt: str):
    for update in BLOG_GRAPH.stream({"prompt": prompt}, stream_mode="updates"):
        node_name = next(iter(update))
        payload = update[node_name]
        event = {"type": "state_transition", "node": node_name, "payload": payload}
        yield event
        if "agent_thought" in payload:
            yield {
                "type": "agent_thought",
                "node": node_name,
                "text": payload["agent_thought"],
            }
        if "draft" in payload:
            yield {"type": "draft_text", "node": node_name, "text": payload["draft"]}
        if "final_article" in payload:
            yield {
                "type": "final_article",
                "node": node_name,
                "text": payload["final_article"],
            }
