# langgraph-multi-agent-blog-writer
A real-time, multi-agent blog generation platform powered by LangGraph, leveraging hierarchical subgraphs to orchestrate specialized AI agents. The system coordinates autonomous agents—such as Researchers, Writers, and Editors—to collaborate dynamically, transforming a simple prompt into a fully factual, well-structured article in real-time.

## Features implemented

- Hierarchical subgraphs for specialized **Research** and **Editing** phases.
- Real-time streaming of graph node updates and generated text events.
- Human-in-the-loop pause at outline approval with explicit resume support.

## Quickstart

```bash
python -m pip install -e .[dev]
pytest -q
```

## Usage

```python
from langgraph_multi_agent_blog_writer import (
    run_blog_generation,
    resume_blog_generation,
    stream_blog_generation,
)

# First run pauses at outline approval.
state = run_blog_generation("Future of renewable energy")
assert state["awaiting_approval"] is True

# Human approves outline and resumes (writes markdown to output/).
final_state = resume_blog_generation(state, approved=True, feedback="Looks good")
print(final_state["final_article"])
print(final_state["article_path"])

# Real-time stream of transitions and text events.
for event in stream_blog_generation("AI in education"):
    print(event)
```
