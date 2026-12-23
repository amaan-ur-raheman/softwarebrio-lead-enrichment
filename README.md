# Lead Enrichment Agent

Give it company domains. It reads each company's public website in a headless browser and returns
structured JSON: a two-sentence overview, the target audience, contact emails, leaders with
LinkedIn URLs, and a confidence score. Every email, person and profile URL is checked against the
page or search result it came from before it is reported.

[`output.json`](output.json) is an unedited run on postman.com, supabase.com and vapi.ai.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python 3.12
for you) and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/amaan-ur-raheman/softwarebrio-lead-enrichment.git
cd softwarebrio-lead-enrichment
uv sync
uv run playwright install chromium
cp .env.example .env
```

Then fill in `.env`:

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | LLM extraction and navigation |
| `TAVILY_API_KEY` | No | Web search for leaders and LinkedIn URLs the site does not list ([get a key](https://app.tavily.com)) |

On Linux, use `uv run playwright install --with-deps chromium`. Without uv, use Python 3.12 or
newer: `pip install .`, then `playwright install chromium`, and drop `uv run` from the commands.

## Run

```bash
uv run lead-enricher postman.com supabase.com vapi.ai
```

This writes `output.json` and prints a summary:

```text
DOMAIN        STATUS   SCORE  EMAILS  LEADERS  TOKENS  COST (EST.)  TIME
postman.com   success  0.95   3       3        6,952   $0.0018      41s
supabase.com  success  0.87   5       3        7,924   $0.0025      44s
vapi.ai       success  0.87   2       2        10,703  $0.0032      39s

Total: 25,579 tokens, $0.0075

Wrote output.json
```

Use `-o results/leads.json` to choose the file and `-v` to log every step. From Python:

```python
import asyncio
from lead_enricher.config import Settings
from lead_enricher.pipeline import run

report = asyncio.run(run(["postman.com", "supabase.com"], Settings()))
```

## How it works

```mermaid
flowchart LR
    A[Domain] --> B[Crawl homepage<br>and best subpages]
    B --> C[Collect emails and<br>LinkedIn links]
    C --> D[Clean to markdown,<br>fit token budget]
    D --> E[LLM extraction<br>strict JSON Schema]
    E --> F[Check claims<br>against source text]
    F -->|no founder or CEO found| G[Agent: open page,<br>search, or finish]
    G --> F
    F --> H[Find missing<br>LinkedIn URLs]
    H --> I[Score and save]
```

| Module | Responsibility |
| --- | --- |
| [`urls.py`](src/lead_enricher/urls.py) | Normalise domains, rank links |
| [`crawler.py`](src/lead_enricher/crawler.py) | Playwright browser, robots.txt, sitemap, page status |
| [`preprocess.py`](src/lead_enricher/preprocess.py) | Contact evidence, markdown, token budget |
| [`llm.py`](src/lead_enricher/llm.py) | Groq client: rate limits, retries, fallback model, cost |
| [`extraction.py`](src/lead_enricher/extraction.py) | Schemas, prompt, source checks |
| [`agent.py`](src/lead_enricher/agent.py) | Tool-calling loop that looks for missing leaders |
| [`search.py`](src/lead_enricher/search.py) | Tavily search and LinkedIn profile matching |
| [`confidence.py`](src/lead_enricher/confidence.py) | Confidence score |
| [`pipeline.py`](src/lead_enricher/pipeline.py) | Runs the stages, isolates failures |

### Design decisions

**Links come from the site, not a fixed list.** vapi.ai returns 404 for `/about`, `/team`,
`/company` and `/contact`, and postman.com redirects `/team` to `/pricing`. The crawler ranks the
links a site really has, then its sitemap, and tries common paths only for page types it could not
find. Pages are classified by where they end up after redirects.

**The LLM never sees raw HTML.** Emails and LinkedIn links are collected first, because they are
usually in the footer. Then scripts, styles, SVGs, navigation and footers are removed and the rest
becomes markdown, with people pages first.

| Site | Raw HTML tokens (est.) | Sent to the LLM (est.) |
| --- | --- | --- |
| postman.com | 890,863 | 3,996 |
| supabase.com | 423,981 | 3,994 |
| vapi.ai | 1,560,966 | 2,549 |

**The LLM proposes and code verifies.** Supabase's company page lists about 40 angel investors with
titles such as "GitHub CTO". The schema makes the model state each person's employer and
relationship, and code then drops anyone who works elsewhere or whose name is not in the text. Titles
and LinkedIn URLs must appear near the name. Emails come from the page; the model only labels them.

**The agent runs only when there is a gap.** If the crawl finds no founder or chief executive, the
model gets three tools (`open_page`, `web_search`, `finish`) and at most five steps. It tries the
company's site before searching the web, and can open only pages on that site that the
crawl or a search has found, so text on a page cannot send the browser somewhere else.

**LinkedIn matches need a name and an employer.** A profile is accepted only if it is headed by the
person's name and shows a role at the company. Otherwise the URL stays `null`.

## When things go wrong

Every input domain gets one result with a `status` (`success`, `partial` or `failed`) and
`warnings`. Each page tried is listed with its own status.

| Problem | Behaviour |
| --- | --- |
| 404 or "not found" page | Recorded; does not use up the page budget |
| Bot challenge, 401, 403 | Recorded as `blocked`. The crawler does not try to evade it |
| Timeout, 5xx, dropped connection | One retry, then recorded |
| Page script that never yields | Abandoned after 35 s, retried once, then recorded as `timeout` |
| Slow site | Crawl stops at 150 s and uses the pages it has |
| Disallowed by robots.txt | Not fetched |
| Redirect to a private address | Refused. If a VPN maps every site to a private address, set `ALLOW_PRIVATE_HOSTS=true` |
| Groq per-minute limit | Waits up to 90 s as the API asks, then switches to the second model |
| Groq daily limit or outage | Switches to the second model; if that fails too, contacts are kept |
| Output that breaks the schema | Retried at a higher temperature |
| Search failure | Profile is returned without the missing URLs |
| Interrupted run | Finished domains are already saved |

## Confidence score

The score is calculated from what survived verification, not from the model's opinion of itself. The
parts are listed in `confidence_breakdown`.

| Part | Weight | Full marks |
| --- | --- | --- |
| Overview | 0.25 | Present |
| Target audience | 0.15 | Present |
| Contacts | 0.20 | At least one email (half marks for a contact page only) |
| Leadership | 0.25 | Three leaders with titles, from the company's own site |
| LinkedIn | 0.15 | Every leader has a profile listed on the company's site |

People and profiles found through search count for 70%, because they are less certain. The score
measures completeness and source quality. It is not a probability that every field is correct.

## Cost

Token counts come from Groq's usage data and are recorded per domain and per model. Costs use the
December 2026 list prices in [`llm.py`](src/lead_enricher/llm.py). They are estimates, and
free-tier calls are not billed. The sample run used 25,579 tokens for three companies, about $0.0075.
Answers that Groq itself rejects carry no usage data, so they are not counted.

## Tests

```bash
uv run pytest
uv run ruff check . && uv run mypy
```

Crawler and pipeline tests drive real Chromium against a local server that hangs, blocks, redirects
and renders with JavaScript. Groq and Tavily are faked, so no keys are needed. CI runs everything on
each pull request.

## Limitations

- Groq's free tier allows 8,000 tokens a minute and 100 requests a day per model. That limits
  throughput to about one domain every 30 seconds and a few dozen domains a day.
- Sites that block automated browsers return `blocked` rather than data.
- The overview and target audience are written by the model from the page text. Unlike names, emails
  and URLs, they are not checked word for word.
- Leaders with `"source": "search"` come from third-party pages, which can be out of date.
- Results can differ slightly between runs, because sites and search results change.
