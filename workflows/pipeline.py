"""
pipeline.py — LangGraph StateGraph pipeline.

Graph structure:
  pm → architect → developer → [eval_developer] → qa → [eval_qa] ──(approved)──▶ documenter → END
                                                                    └─(rejected)──▶ debugger → [eval_debugger] → documenter → END

Routing is driven by the `next_agent` field each node writes into AgentState,
so the LLM itself controls the conditional edges at runtime.
Eval nodes are passive passthroughs — they record results into state["eval_results"]
and feed failures back into agent prompts without blocking the pipeline.
"""

import sys
import os
import uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "evals"))

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import AgentState
from agents import pm_agent, architect_agent, dev_agent, qa_agent, debugger_agent, doc_agent
from tools.file_writer import write_output_files
import code_evals


# ── Router ────────────────────────────────────────────────────────────────────

def route(state: AgentState) -> str:
    """
    Read next_agent from state and return the name of the next node.
    If next_agent is None or unrecognised, terminate the graph.
    """
    nxt = state.get("next_agent")
    valid = {"architect", "developer", "qa", "debugger", "documenter"}
    if nxt in valid:
        return nxt
    return END


# ── Eval nodes ────────────────────────────────────────────────────────────────

def eval_developer(state: AgentState) -> AgentState:
    print("\n🔍 [Eval] Checking developer output...")
    files = state.get("developer_agent", {}).get("files", {})

    syntax   = code_evals.eval_syntax(files)
    coverage = code_evals.eval_spec_coverage(
        state.get("architect_agent", {}),
        state.get("developer_agent", {}),
    )

    results = {**(state.get("eval_results") or {}), "developer": {"syntax": syntax, "coverage": coverage}}

    print(f"   syntax  : {'pass' if syntax['passed'] else 'FAIL'} — {syntax['failures'] or 'no issues'}")
    print(f"   coverage: {coverage.get('coverage', 'n/a')} — {coverage['failures'] or 'all endpoints present'}")

    return {**state, "eval_results": results}


def eval_qa(state: AgentState) -> AgentState:
    print("\n🔍 [Eval] Running tests against developer code...")
    test_result = code_evals.eval_test_results(state)

    results = {**(state.get("eval_results") or {}), "qa": test_result}

    print(f"   tests: {test_result.get('passed_count', 0)}/{test_result.get('total_count', 0)} passed "
          f"(rate: {test_result.get('pass_rate', 0.0)})")
    if test_result["failures"]:
        for f in test_result["failures"]:
            print(f"     - {f}")

    return {**state, "eval_results": results}


def eval_debugger(state: AgentState) -> AgentState:
    print("\n🔍 [Eval] Re-running tests after debugger...")
    test_result = code_evals.eval_test_results(state)

    prior_rate = (state.get("eval_results") or {}).get("qa", {}).get("pass_rate", 0.0)
    delta = round(test_result.get("pass_rate", 0.0) - prior_rate, 2)

    results = {**(state.get("eval_results") or {}), "debugger": {**test_result, "delta": delta}}

    print(f"   tests: {test_result.get('passed_count', 0)}/{test_result.get('total_count', 0)} passed "
          f"(delta: {'+' if delta >= 0 else ''}{delta})")

    return {**state, "eval_results": results}


# ── Writer (terminal side-effect node) ────────────────────────────────────────

def write_files(state: AgentState) -> AgentState:
    print("\n💾 Writing generated files to output/generated_app/...")
    write_output_files(state)
    return state


# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    g = StateGraph(AgentState)

    # Register agent nodes
    g.add_node("pm",             pm_agent.run)
    g.add_node("architect",      architect_agent.run)
    g.add_node("developer",      dev_agent.run)
    g.add_node("qa",             qa_agent.run)
    g.add_node("debugger",       debugger_agent.run)
    g.add_node("documenter",     doc_agent.run)
    g.add_node("write_files",    write_files)

    # Register eval nodes
    g.add_node("eval_developer", eval_developer)
    g.add_node("eval_qa",        eval_qa)
    g.add_node("eval_debugger",  eval_debugger)

    # Entry point
    g.set_entry_point("pm")

    # Sequential edges — eval nodes sit between agents
    g.add_edge("pm",             "architect")
    g.add_edge("architect",      "developer")
    g.add_edge("developer",      "eval_developer")
    g.add_edge("eval_developer", "qa")
    g.add_edge("qa",             "eval_qa")

    # Conditional edge after eval_qa: debugger OR documenter
    g.add_conditional_edges(
        "eval_qa",
        route,
        {
            "debugger":   "debugger",
            "documenter": "documenter",
            END:          END,
        },
    )

    g.add_edge("debugger",      "eval_debugger")
    g.add_edge("eval_debugger", "documenter")

    g.add_edge("documenter",    "write_files")
    g.add_edge("write_files",   END)

    return g


# ── Public entry point ────────────────────────────────────────────────────────

def run_pipeline(user_request: str) -> AgentState:
    print("=" * 60)
    print("🚀 AI Dev Team Pipeline  ")
    print(f"📌 Task: {user_request}")
    print("=" * 60)

    run_id = str(uuid.uuid4())
    checkpointer = MemorySaver()
    graph = build_graph().compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": run_id}}

    final_state: AgentState = graph.invoke(
        {"user_request": user_request, "run_id": run_id, "eval_results": {}},
        config=config,
    )

    print("\n" + "=" * 60)
    print("🎉 Pipeline finished successfully!")
    print("=" * 60)

    return final_state

