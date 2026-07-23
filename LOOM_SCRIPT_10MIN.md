# 10-Minute Loom Script — Oil & Gas Contract CRAG Agent

Read this in your own voice, don't recite word-for-word — the stage directions in
*[brackets]* tell you what to click/show. Numbers and quotes in this script are the
real, tested outputs from the project — don't need to fudge anything.

---

## Part 1 — The simple explanation (0:00–1:30)

*[Just talking to camera, no screen yet, or a title slide]*

"Hey, thanks for hopping on. I want to walk you through a project I built — it's an
AI system that reads legal contracts and answers questions about them, but the
interesting part isn't the AI-reads-documents bit, that's table stakes now. The
interesting part is what it does when it's *not sure*.

Here's the problem: imagine you're on a procurement team and you've got a folder of
supplier contracts — drilling agreements, equipment deals, that kind of thing — and
someone asks, 'what's the liability cap in the Falcon Well Services contract?' A
normal AI chatbot will search the documents, grab whatever looks relevant, and
answer confidently — even if it grabbed the wrong clause, or the clause it found
doesn't actually have a clear answer. In a legal or compliance context, that
confident-but-wrong answer is a real risk.

So what I built instead is a system that checks its own work *before* it answers.
It grades every piece of text it retrieves — is this actually relevant, is it
wrong, or is it unclear — and if something's off, it corrects itself: it rewrites
the question and searches again, or it says 'here's what I found, but it's
ambiguous, here's why' instead of guessing. And then, after it writes an answer, it
double-checks every citation to make sure the source actually says what the answer
claims. That's the whole idea in one sentence: an AI that catches its own mistakes
before you see them, not after."

---

## Part 2 — How it's structured (1:30–2:45)

*[Show the architecture diagram from README.md, or just describe it on screen]*

"At a high level, it works in five steps. A question comes in, the system searches
a database of contract clauses, an AI model grades what it found, and based on that
grade it takes one of three paths: if the retrieval was good, it just cleans up and
uses it; if it was bad, it rewrites the search and tries again; if it's mixed, it
combines both attempts. Then it writes the answer with inline citations, and
finally — this is the part most systems skip — it verifies each citation actually
holds up against the source text. If a claim isn't backed by what it's cited
against, it gets flagged, not silently passed through.

I built this as 18 fictional contracts — on purpose, some clean, some messy: a
liability cap that's just left blank, one deferred to a schedule that was never
attached, two contracts with straight-up conflicting numbers. So the system has
real problems to catch, not just easy questions."

---

## Part 3 — Live walkthrough, three examples (2:45–6:30)

*[Open the frontend in the browser: http://localhost:5173]*

"Let me show you this actually working. This is the interface — you type a
question, optionally pick a supplier, and hit Ask. I've got three example buttons
here that trigger the three different behaviors I just described.

### Example 1 — everything works cleanly (2:45–3:45)

*[Click "Try: Correct branch", then Ask, wait for response]*

"First one: 'What is the liability cap in the Falcon Well Services well
intervention agreement?' *[wait for the response]* And there's the answer — two
million dollars, with a citation right there in the text. If I open this trace
panel *[click to expand the trace]*, you can see exactly what happened: it
retrieved three chunks, graded each one — this one's marked incorrect, these two
are correct — decided the majority was correct, and just used them directly. No
correction needed, straightforward case.

### Example 2 — it catches a bad retrieval and self-corrects (3:45–5:00)

*[Click "Try: Incorrect branch", Ask, wait]*

"Now here's the more interesting one. I'm asking whether a different contract, this
one with Vantage Energy Logistics, covers pandemics under its force majeure clause.
*[wait for response]* Look at the trace — every chunk it first retrieved got graded
'incorrect,' because none of them actually mention pandemics. So instead of forcing
an answer out of the wrong text, it automatically rewrote the question — you can
see it expanded 'pandemics' into 'pandemics, epidemics, public health emergencies,
quarantines' — and searched again. And the final answer is honest: it says the
clause doesn't explicitly mention pandemics, rather than making something up. That
self-correction step, right there, is the whole point of this project.

### Example 3 — it refuses to guess when the source is genuinely unclear (5:00–6:30)

*[Click "Try: Ambiguous branch", Ask, wait]*

"Last one. This contract's liability clause literally says the cap will be 'set
forth in Schedule C,' but Schedule C was never attached to the document — so
there's no number to give. Watch what happens. *[wait for response]* The system
flags this as ambiguous, combines what it found with a broader search, and the
answer explicitly says the liability cap 'cannot be determined from the provided
clauses' rather than picking a number and hoping. That's the behavior I actually
wanted: a system that says 'I don't know, and here's exactly why' instead of
hallucinating a confident number. In something like contract compliance, that
honesty is worth more than a fluent-sounding wrong answer."

---

## Part 4 — What's under the hood (6:30–8:30)

*[Switch to VS Code / file explorer, briefly show the folder structure]*

"Quickly, on the engineering side, since I know that matters here too. This whole
correction flow is built as a state machine using LangGraph — so it's not a linear
chatbot pipeline, it's an actual graph with conditional branching, and every node
logs what it did, which is what powers that trace panel you just saw.

I also went a step further than just using an LLM for everything. I took the
grading step — the 'is this correct, incorrect, or ambiguous' decision — and built
a second version of it using classical machine learning: I used the LLM's own
judgments to auto-label a training set, then trained a small fine-tuned transformer
model with PyTorch, plus a simpler scikit-learn baseline for comparison. The
results were genuinely interesting — the fine-tuned model recovers about 79% of the
large model's accuracy, but runs twenty-two times faster with zero API cost. So now
the system has a real, tested option: use the big accurate model, or swap in the
fast cheap one, depending on what a deployment actually needs.

I did the same kind of honest comparison with LlamaIndex, a popular RAG framework —
rather than just using it because it's popular, I actually tested it side by side
against my own approach, found a real weakness in its default settings for this
kind of document, and documented exactly why. I'd rather show that kind of
evaluation than just list a tool on a resume."

---

## Part 5 — Production readiness (8:30–9:30)

*[Show docker-compose.yml or just talk over the file tree]*

"On the deployment side: this runs as a proper API — FastAPI backend, this React
frontend you've been watching, and it's containerized with Docker, with the
database running as its own separate service rather than bundled in, which is
closer to how you'd actually deploy something like this. I tested the whole
containerized stack end-to-end, not just the code — spun up both containers,
re-ran the data pipeline against a completely fresh database, and confirmed the
API still returns correct answers."

---

## Part 6 — Wrap-up (9:30–10:00)

*[Back to camera, or the frontend on screen]*

"So that's the project — an AI system that doesn't just answer questions, it checks
its own retrieval, corrects itself when it's wrong, and refuses to guess when the
source material genuinely doesn't have an answer. Happy to dig into any part of
this in more depth — the correction logic, the fine-tuning comparison, the
deployment setup — whatever's most useful for you. Thanks for watching."

---

## Notes for you before recording

- Total spoken word count is ~1,450 words, which reads at ~9:30–10:30 at a natural
  conversational pace — trim Part 4 slightly if you're running long, it's the most
  skippable section for a non-technical client.
- If your audience is non-technical, you can cut most of Part 4 (the LangGraph/
  PyTorch/LlamaIndex detail) and stay in Parts 1–3 and 5–6 — the three live examples
  are the strongest, most concrete part of the demo.
- Make sure both servers are running before you hit record (`uvicorn` on :8000,
  `npm run dev` on :5173) and do one practice run through all three example buttons
  first — the Groq API calls take a few seconds each, so there's a natural pause
  after each "Ask" click; don't panic and fill dead air, just let it load.
