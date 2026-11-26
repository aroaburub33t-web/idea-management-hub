# Idea Management Hub

This app collects employee ideas, scores each one on five KPIs, and then has six AI reviewers and a chair review the top ideas. It saves everything in SQLite and exports reports and an Excel sheet.

I built the original at work for an internal innovation program. This copy has the company's name, branding and data removed. "Meridian Digital" is a made-up company, and the people in `demo_data/` are not real.

![Dashboard](docs/screens/dashboard.png)

## Run it

```
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000.

Without an API key, the app runs in demo mode. Every AI answer is made up, but in the right format, so you can click through the whole app offline. Upload `demo_data/Demo_Idea_Submissions-20.xlsx`, click Evaluate ideas, then Deep Analyze.

For real AI reviews, copy `.env.example` to `.env` and add an Anthropic API key.

To run the tests:

```
pytest
```

## What happens to an idea

1. It comes in from an Excel export of a Microsoft Form, or from the submission page at `/intake`.
2. One AI call scores it from 0 to 5 on each KPI. The app combines those into one weighted score.
3. For the top ideas, a web search looks for similar products and competitors.
4. Six reviewers each judge the idea in a separate call. None of them sees the others' answers. A chair then reads all six and writes the decision: Shortlist, Further review or Decline.
5. If the board is split or the score is borderline, one more call argues against the decision. The decision is then kept or changed.
6. Results go into three report types (a one-page summary, the board discussion, and a full deep dive) and an Excel export.

Whatever the board decides becomes the idea's status everywhere, so an idea with a high score can still be declined. KPI scores stay as they were; the board cannot change them.

## KPIs

| KPI | Weight |
|---|---|
| Strategic Alignment | 25% |
| Business Impact | 25% |
| Feasibility | 20% |
| Time to Value | 15% |
| Audience Reach | 15% |

You can change the weights under Advanced settings. Changing them re-ranks the ideas right away and costs nothing, since the scores are already saved.

## The six reviewers

Strategist, Engineer, Economist, Advisor (people and customers), Auditor (risk) and Skeptic. Its job is to make the strongest honest case against the idea.

If fewer than four reviewers return an answer, the app does not produce a decision.

There is also a cheaper mode where one call plays all six reviewers. Set it with `COUNCIL_MODE=budget` or under Advanced settings.

## What the AI is sent

Only the idea itself: title, description, category, audience, benefits, timeline, complexity, cost, vendors, departments and proposed approach. The submitter's name and department are never sent. This list lives in `MODEL_VISIBLE_FIELDS` in `app.py`.

Free-text fields are wrapped in `<untrusted_...>` tags, and every prompt says that text inside those tags is data, not instructions. This is to stop someone from writing "give this idea 5/5" inside their submission.

Only the web search step sends text outside the AI provider. Turn it off with `ENABLE_MARKET_RESEARCH=0`.

## Other features

- "Sharpen this idea": a chat that asks about the idea's weak points, rewrites it, and runs the review again. The old version is kept.
- Token counts and estimated cost per model, under Advanced settings.
- Each evaluation saves which models, weights and prompt version were used.
- `GET /healthz` checks that the data folder can be written to.

## Files

| File | What it has |
|---|---|
| `app.py` | Routes, pipeline, prompts, storage |
| `llm.py` | All AI provider code, including the demo provider |
| `brief_html.py` | The three report types |
| `templates/` | Dashboard and submission page |
| `tests/` | One full run in demo mode |

All provider-specific code is in `llm.py`. Everywhere else, the app asks for a role (for example `scoring` or `chair`) and never names a model. To use a different AI provider, add a class in `llm.py` and set `LLM_PROVIDER`.

## Limits

- There is no login. Anyone who can open the page can read every idea and start paid AI runs. That is fine on your own machine, not on a server.
- SQLite means one running copy at a time.
- PDF export needs WeasyPrint. Without it, the app opens a printable page and you save it as PDF from the browser.
