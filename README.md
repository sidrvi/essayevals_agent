# Essay Evaluation Agent

This is a LangGraph demo I made for my AI Engineering internship at Infobell IT.

The project shows how LangGraph can be used to build a simple AI workflow that generates an essay topic, waits for human input, evaluates the essay using multiple AI evaluators, and returns a final **PASS** or **FAIL** result.

The workflow looks like this:

```
START → generate topic → [pause for user essay] → 3 evaluators → aggregate → PASS/FAIL → END
```

The idea is to demonstrate several core LangGraph concepts like sequential workflows, human-in-the-loop execution, shared state, and a simple multi-agent evaluation system.



## What this project does

The workflow is made up of several nodes that run one after another.

### 1. Generate topic

The first node asks the LLM to create an essay topic for the user.

### 2. Wait for essay

The workflow pauses and waits for the user to write their essay.

This is the **human-in-the-loop** step. Execution is interrupted until the user provides their essay, after which the graph resumes from where it stopped.

### 3. Evaluate language

The first evaluator reviews the essay's grammar, vocabulary, and language quality.

It returns a score from **0–25** along with feedback.

### 4. Evaluate clarity

The second evaluator checks how clearly the ideas are expressed and how well the essay is organized.

It also returns a score from **0–25** and feedback.

### 5. Evaluate coverage

The third evaluator checks whether the essay actually answers the given topic and covers it well.

It returns another score from **0–25** with comments.

### 6. Aggregate results

The final node combines all three evaluator scores.

The maximum score is **75**.

If the total score is **50 or higher**, the essay receives:

**PASS**

Otherwise it receives:

**FAIL**

The passing score can be changed by modifying the `PASS_THRESHOLD` constant in `main.py`.



## Project structure

```
essay_evaluation_agent/
 main.py              # LangGraph workflow and all graph nodes
 __init__.py
 requirements.txt
 .env.example         # copy to .env and add your API key
 .gitignore
 README.md
```



## Setup

From the repository root (`infobelltraining`):

```bash
cd essay_evaluation_agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Using Groq (recommended)

The project is configured to use **Groq** by default.

1. Create an account at https://console.groq.com (free tier available).
2. Generate an API key.
3. Add it to your `.env` file:

```bash
GROQ_API_KEY=your_api_key_here
```

Groq provides an OpenAI-compatible API, so the project uses the same `ChatOpenAI` client while pointing it to Groq's endpoint with the `llama-3.3-70b-versatile` model.

### Optional: OpenAI

If `GROQ_API_KEY` is not provided but `OPENAI_API_KEY` exists, the application automatically switches to OpenAI.

---

## Running the project

From the project root (`infobelltraining`), run:

```bash
python3 -m essay_evaluation_agent.main
```

The workflow then runs as follows:

1. The agent generates an essay topic.
2. You write your essay (multiple lines).
3. Press **Enter on a blank line** when you're finished.
4. Three evaluator agents review the essay.
5. Their scores are combined.
6. The final result is displayed as **PASS** or **FAIL**.

---

## LangGraph concepts used

This project demonstrates several important LangGraph features.

### StateGraph

The workflow is built using a **StateGraph**.

A shared `EssayState` dictionary is passed between every node so each step can read and update the workflow state.

### Sequential edges

The graph uses sequential edges so that each evaluator runs one after another before the final aggregation step.

### Human-in-the-loop

The graph pauses before essay collection using `interrupt_before`.

`MemorySaver` stores the graph state while execution is paused, allowing the workflow to resume once the user submits their essay.

### Multi-agent pattern

Instead of using one evaluator, the project uses three specialist evaluator agents:

* Language evaluator
* Clarity evaluator
* Coverage evaluator

A final aggregation node combines their scores into one decision.

---

## Dependencies

The project uses:

* **langgraph** — builds and executes the workflow graph
* **langchain-openai** — chat model client used for both Groq and OpenAI
* **python-dotenv** — loads API keys from the `.env` file

---

## References

* LangGraph Overview — https://docs.langchain.com/oss/python/langgraph/overview
* Deep Agents Overview — https://docs.langchain.com/oss/python/deepagents/overview
# essayevals_agent
