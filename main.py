"""
/*
Essay Evaluation Agent — LangGraph workflow

Flow:
  1. LLM generates an essay topic
  2. User writes an essay (human-in-the-loop pause)
  3. Three LLM evaluators score the essay (25 points each)
  4. Scores and reviews are combined → PASS or FAIL
*/
"""

"""
/*
imports:
- json reads score/review data that comes back from the AI
- os reads secret API keys from the environment
- re finds JSON text inside a longer AI reply
- sys lets us quit if the user does not type an essay
*/
"""
import json
import os
import re
import sys

"""
/*
dotenv loads keys from a .env file so we do not hard-code secrets
langchain messages are what we send to the chat model
ChatOpenAI is the client we use to talk to Groq or OpenAI
MemorySaver remembers graph state when we pause for the user
StateGraph builds the step-by-step workflow
TypedDict gives our shared state a clear shape
*/
"""
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

""" /* read GROQ_API_KEY and OPENAI_API_KEY from .env if the file exists */ """
load_dotenv()


"""
/*
STEP 1 — Define the shared state
Think of this like one backpack every node can open and update.

Fields:
- topic: the question the user has to write about
- essay: the essay the user typed in
- language_score / language_review: evaluator 1 (grammar)
- clarity_score / clarity_review: evaluator 2 (clarity)
- coverage_score / coverage_review: evaluator 3 (topic coverage)
- total_score: added-up score from all three evaluators
- final_result: PASS or FAIL
- summary: full report printed at the end
*/
"""

class EssayState(TypedDict):
    topic: str
    essay: str
    language_score: int
    language_review: str
    clarity_score: int
    clarity_review: str
    coverage_score: int
    coverage_review: str
    total_score: int
    final_result: str
    summary: str


"""
/*
STEP 2 — Set up the LLM
We try Groq first (free), then OpenAI, then mock mode with fake answers.
*/
"""

""" /* student needs at least 50 out of 75 total points to pass */ """
PASS_THRESHOLD = 50

""" /* grab API keys from the environment (loaded from .env above) */ """
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

""" /* if neither key exists, skip real AI calls and use hard-coded demo values */ """
USE_MOCK = not GROQ_API_KEY and not OPENAI_API_KEY

""" /* tracks which provider we use: groq, openai, or mock */ """
LLM_PROVIDER = "mock"


def _create_llm():
    """Create ChatOpenAI pointed at Groq or OpenAI (both use the same client)."""
    global LLM_PROVIDER

    """ /* first choice: Groq — free tier and fast */ """
    if GROQ_API_KEY:
        LLM_PROVIDER = "groq"
        return ChatOpenAI(
            model="llama-3.3-70b-versatile",
            temperature=0.7,
            base_url="https://api.groq.com/openai/v1",
            api_key=GROQ_API_KEY,
        )

    """ /* second choice: OpenAI — only used if Groq key is missing */ """
    if OPENAI_API_KEY:
        LLM_PROVIDER = "openai"
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.7, api_key=OPENAI_API_KEY)

    """ /* no keys — caller will use mock responses instead */ """
    return None


""" /* build the LLM once when the file loads so every node shares the same client */ """
llm = _create_llm()


def _call_llm(system_prompt: str, user_prompt: str) -> str:
    """Send one prompt to the LLM and return the text reply."""
    """ /* in mock mode we pretend the AI answered with an empty string */ """
    if USE_MOCK:
        return ""

    """ /* system message = instructions, human message = the task or essay */ """
    response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    """ /* strip() removes extra spaces and newlines from the edges */ """
    return response.content.strip()


def _parse_evaluation(raw: str, mock_score: int, mock_review: str) -> tuple[int, str]:
    """Parse JSON {score, review} from the LLM. Falls back to mock values."""
    """ /* mock mode: return the fake score and review we prepared ahead of time */ """
    if USE_MOCK:
        return mock_score, mock_review

    """ /* the AI sometimes adds extra words, so we search for a {...} JSON block */ """
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            score = int(data.get("score", 0))
            review = str(data.get("review", "")).strip()
            """ /* never allow a score below 0 or above 25 */ """
            score = max(0, min(25, score))
            return score, review
        except (json.JSONDecodeError, ValueError, TypeError):
            """ /* if JSON is broken, fall through to the error message below */ """
            pass

    """ /* could not understand the AI reply */ """
    return 0, "Could not parse evaluator response."


"""
/*
STEP 3 — Graph nodes
Each function below is ONE step in the LangGraph workflow.
Every node gets the current state and returns only the fields it changed.
*/
"""

def generate_topic(state: EssayState) -> dict:
    """Node 1: Ask the LLM to create an essay topic for the user."""

    """ /* tell the AI what kind of topic we want */ """
    system = (
        "You are an essay coach. Generate ONE clear, thought-provoking essay topic "
        "suitable for a 200-400 word essay. Reply with ONLY the topic sentence, "
        "no quotes or extra explanation."
    )

    if USE_MOCK:
        """ /* fixed topic so we can demo without paying for API calls */ """
        topic = "Should schools limit screen time for students? Explain your view."
    else:
        topic = _call_llm(system, "Generate a new essay topic.")

    """ /* print the topic nicely so the user knows what to write about */ """
    print(f"\n" + "=" * 60)
    print(f"ESSAY TOPIC (write your essay on this):")
    print(f"=" * 60)
    print(topic)
    print(f"=" * 60 + "\n")

    """ /* save the topic into shared state for later nodes */ """
    return {"topic": topic}


def wait_for_essay(state: EssayState) -> dict:
    """
    Node 2: Collect the user's essay.

    In interactive mode the graph pauses BEFORE this node runs.
    The main() function asks for input and updates state, then resumes.
    """
    """
    /*
    this node does not do the typing itself —
    run_interactive() collects the essay and puts it in state first
    */
    """
    return {}


def evaluate_language(state: EssayState) -> dict:
    """Node 3: Evaluator 1 — Language and grammatical errors (out of 25)."""

    """ /* this prompt tells the AI to act like a grammar teacher */ """
    system = (
        "You are a language and grammar evaluator. "
        "Score the essay from 0 to 25 for correct grammar, spelling, punctuation, "
        "and sentence structure. Reply ONLY with JSON: "
        '{"score": <number>, "review": "<short feedback>"}'
    )
    """ /* send both the topic and the essay so the AI knows the full context */ """
    user = "Topic: " + state["topic"] + "\n\nEssay:\n" + state["essay"]

    raw = _call_llm(system, user)
    score, review = _parse_evaluation(
        raw,
        mock_score=20,
        mock_review="Good grammar overall. A few minor punctuation issues.",
    )

    print(f"\n[Language Evaluator] Score: {score}/25")
    print(f"  Review: {review}")

    return {"language_score": score, "language_review": review}


def evaluate_clarity(state: EssayState) -> dict:
    """Node 4: Evaluator 2 — Clarity of thought (out of 25)."""

    """ /* this evaluator cares about how easy the ideas are to follow */ """
    system = (
        "You are a clarity evaluator. "
        "Score the essay from 0 to 25 for how clearly ideas are expressed, "
        "logical flow, and coherence. Reply ONLY with JSON: "
        '{"score": <number>, "review": "<short feedback>"}'
    )
    user = "Topic: " + state["topic"] + "\n\nEssay:\n" + state["essay"]

    raw = _call_llm(system, user)
    score, review = _parse_evaluation(
        raw,
        mock_score=18,
        mock_review="Ideas are mostly clear. Some paragraphs could be better linked.",
    )

    print(f"\n[Clarity Evaluator] Score: {score}/25")
    print(f"  Review: {review}")

    return {"clarity_score": score, "clarity_review": review}


def evaluate_coverage(state: EssayState) -> dict:
    """Node 5: Evaluator 3 — How well the topic was covered (out of 25)."""

    """ /* this evaluator checks if the essay actually answers the topic */ """
    system = (
        "You are a topic coverage evaluator. "
        "Score the essay from 0 to 25 for how fully and relevantly it addresses "
        "the given topic. Reply ONLY with JSON: "
        '{"score": <number>, "review": "<short feedback>"}'
    )
    user = "Topic: " + state["topic"] + "\n\nEssay:\n" + state["essay"]

    raw = _call_llm(system, user)
    score, review = _parse_evaluation(
        raw,
        mock_score=22,
        mock_review="The topic is addressed well with relevant examples.",
    )

    print(f"\n[Coverage Evaluator] Score: {score}/25")
    print(f"  Review: {review}")

    return {"coverage_score": score, "coverage_review": review}


def aggregate_results(state: EssayState) -> dict:
    """Node 6: Combine all scores and reviews → PASS or FAIL."""

    """ /* add the three evaluator scores together (max is 75) */ """
    total = (
        state["language_score"]
        + state["clarity_score"]
        + state["coverage_score"]
    )

    """ /* compare total to PASS_THRESHOLD to decide PASS or FAIL */ """
    result = "PASS" if total >= PASS_THRESHOLD else "FAIL"

    """ /* build one readable report that we print at the end */ """
    summary = (
        f"Total score: {total}/75\n"
        f"  Language:  {state['language_score']}/25 — {state['language_review']}\n"
        f"  Clarity:   {state['clarity_score']}/25 — {state['clarity_review']}\n"
        f"  Coverage:  {state['coverage_score']}/25 — {state['coverage_review']}\n"
        f"\nFinal result: {result}"
    )

    print(f"\n" + "=" * 60)
    print(f"FINAL EVALUATION")
    print(f"=" * 60)
    print(summary)
    print(f"=" * 60)

    return {
        "total_score": total,
        "final_result": result,
        "summary": summary,
    }


"""
/*
STEP 4 — Build the LangGraph workflow
We connect nodes in order and pause before the user types their essay.
*/
"""

def build_graph():
    """Wire nodes together and compile the graph."""

    """ /* create a new graph that uses EssayState as its shared data type */ """
    builder = StateGraph(EssayState)

    """ /* register each Python function as a named node in the graph */ """
    builder.add_node("generate_topic", generate_topic)
    builder.add_node("wait_for_essay", wait_for_essay)
    builder.add_node("evaluate_language", evaluate_language)
    builder.add_node("evaluate_clarity", evaluate_clarity)
    builder.add_node("evaluate_coverage", evaluate_coverage)
    builder.add_node("aggregate_results", aggregate_results)

    """ /* edges say which node runs after which node (like a flow chart) */ """
    builder.add_edge(START, "generate_topic")
    builder.add_edge("generate_topic", "wait_for_essay")
    builder.add_edge("wait_for_essay", "evaluate_language")
    builder.add_edge("evaluate_language", "evaluate_clarity")
    builder.add_edge("evaluate_clarity", "evaluate_coverage")
    builder.add_edge("evaluate_coverage", "aggregate_results")
    builder.add_edge("aggregate_results", END)

    """ /* MemorySaver stores state so we can pause and come back later */ """
    memory = MemorySaver()
    """ /* stop right BEFORE wait_for_essay so the user can type first */ """
    return builder.compile(
        checkpointer=memory,
        interrupt_before=["wait_for_essay"],
    )


""" /* build the graph once at import time so we can reuse it */ """
essay_graph = build_graph()


"""
/*
STEP 5 — Run the agent interactively
This is what happens when you run: python3 -m essay_evaluation_agent.main
*/
"""

def _empty_state() -> EssayState:
    """Starting state with empty fields."""
    """ /* every field starts empty or zero before the workflow begins */ """
    return {
        "topic": "",
        "essay": "",
        "language_score": 0,
        "language_review": "",
        "clarity_score": 0,
        "clarity_review": "",
        "coverage_score": 0,
        "coverage_review": "",
        "total_score": 0,
        "final_result": "",
        "summary": "",
    }


def run_interactive(thread_id: str = "essay-session-1"):
    """Full interactive run: topic → user essay → evaluation → result."""

    """ /* thread_id is like a session name so MemorySaver knows which run to save */ """
    config = {"configurable": {"thread_id": thread_id}}

    if USE_MOCK:
        print(f"\n[Note] No GROQ_API_KEY or OPENAI_API_KEY found — using mock LLM responses.\n")
    else:
        print(f"\n[Using {LLM_PROVIDER} for LLM calls]\n")

    """
    /*
    phase 1: generate topic
    graph runs until it hits the interrupt before wait_for_essay
    */
    """
    essay_graph.invoke(_empty_state(), config)

    """ /* phase 2: user writes essay */ """
    print(f"Write your essay below. Press Enter on an empty line when done.\n")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            """ /* handles piped input or Ctrl+D */ """
            break
        """ /* blank line after at least one line means the user is done typing */ """
        if line == "" and lines:
            break
        lines.append(line)

    essay = "\n".join(lines).strip()
    if not essay:
        print(f"No essay provided. Exiting.")
        sys.exit(1)

    """ /* put the essay into graph state, then resume from where we paused */ """
    essay_graph.update_state(config, {"essay": essay})

    """ /* phase 3: run all evaluators and print PASS/FAIL */ """
    result = essay_graph.invoke(None, config)
    return result


def main():
    """ /* entry point — starts the full interactive session */ """
    run_interactive()


""" /* only run main() when this file is executed directly (not when imported) */ """
if __name__ == "__main__":
    main()
