from langgraph_multi_agent_blog_writer import (
    resume_blog_generation,
    run_blog_generation,
    stream_blog_generation,
)


def test_initial_run_pauses_for_outline_approval():
    state = run_blog_generation("AI in healthcare")

    assert state["stage"] == "awaiting_outline_approval"
    assert state["awaiting_approval"] is True
    assert len(state["outline"]) >= 3
    assert "final_article" not in state


def test_resume_after_approval_completes_article():
    paused_state = run_blog_generation("AI in healthcare")
    final_state = resume_blog_generation(paused_state, approved=True, feedback="Proceed")

    assert final_state["stage"] == "complete"
    assert final_state["awaiting_approval"] is False
    assert "Edited for clarity" in final_state["final_article"]


def test_stream_emits_state_and_thought_events():
    events = list(stream_blog_generation("AI in education"))

    event_types = {event["type"] for event in events}
    nodes = {event["node"] for event in events if "node" in event}

    assert "state_transition" in event_types
    assert "agent_thought" in event_types
    assert "research" in nodes
    assert "approval" in nodes
