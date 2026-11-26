"""Build the board-pack HTML: one clean A4 page per idea, neutral house style,
matching the reference layout. Used for both the on-screen view and PDF export
(WeasyPrint if available, else browser Print-to-PDF)."""
import os
import base64
import html as _html

APP_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(APP_DIR, "static")

# Palette
NAVY = "#0F172A"
GREEN = "#0F766E"
BLUE = "#2563EB"
INK = "#1f2937"
MUT = "#5F646A"
LINE = "#e5e7eb"

KPIS = [("strategicAlignment", "Strategic Alignment", 25),
        ("businessImpact", "Business Impact", 25),
        ("feasibility", "Feasibility", 20),
        ("timeToValue", "Time to Value", 15),
        ("audienceReach", "Audience Reach", 15)]

DECISION_CLASS = {"Shortlist": "ok", "Further review": "warn", "Decline": "no"}
VERDICT_CLASS = {"Yes": "yes", "Yes, with conditions": "cond", "Not sure": "unsure", "No": "no"}


def _b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _fonts_css():
    return ""  # system fonts only in the public version


def _esc(s):
    return _html.escape(str(s if s is not None else ""))


def _bullets(items, limit=5):
    """Render a list of strings as <li> bullets, capped at limit. Also accepts
    a plain string (some fields were single strings before bullet-list schemas
    were introduced) - wrapped as one bullet rather than iterated character by
    character, which is what a naive (items or [])[:limit] would silently do."""
    if isinstance(items, str):
        items = [items] if items.strip() else []
    return "".join(f"<li>{_esc(x)}</li>" for x in (items or [])[:limit])


def _score_color(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return MUT
    if v >= 4: return GREEN
    if v >= 3: return "#3A9D5A"
    if v >= 2: return "#E8A843"
    return "#D92338"


def _swot_grid(swot, per_col=None, cls=""):
    """Four-box SWOT grid. per_col caps bullets per quadrant (None = all).
    cls sizes it: 'mini' (1-page brief), 'mid' (2-page internal), '' (full deep-dive)."""
    swot = swot or {}
    def col(title, items, color):
        items = (items or [])[:per_col] if per_col else (items or [])
        lis = "".join(f"<li>{_esc(x)}</li>" for x in items) or "<li>—</li>"
        return (f'<div class="swot-col">'
                f'<div class="swot-head" style="color:{color}">{title}</div>'
                f'<ul>{lis}</ul></div>')
    return (f'<div class="swot-grid {cls}">'
            f'{col("Strengths", swot.get("strengths"), "#0f7a47")}'
            f'{col("Weaknesses", swot.get("weaknesses"), "#a8302f")}'
            f'{col("Opportunities", swot.get("opportunities"), "#1273a8")}'
            f'{col("Threats", swot.get("threats"), "#8a5a13")}'
            f'</div>')


# Same colors as the .pill.yes/.cond/.unsure/.no CSS text colors, kept in sync
# by hand since these are used inline here rather than via the pill classes.
_VERDICT_COLOR = {"yes": "#0f7a47", "cond": "#1273a8", "unsure": "#8a5a13", "no": "#a8302f"}


def _voice_grid(panel, cls="mid", limit=2):
    """Board panel members in the SAME compact box-grid as the 1-page brief's
    mini SWOT (identical .swot-grid/.swot-col CSS, no new styles needed) -
    one small card per member instead of one per SWOT quadrant. This is what
    makes the 2-page tier's board discussion read like the 1-page brief
    instead of the spacious, one-card-per-member deep-dive treatment."""
    cols = ""
    for p in panel or []:
        vcls = VERDICT_CLASS.get(p.get("verdict"), "unsure")
        color = _VERDICT_COLOR.get(vcls, MUT)
        role = (p.get("role") or "").split(" (")[0]  # drop the long parenthetical for a tight header
        icon = p.get("icon", "")
        lis = _bullets(p.get("points"), limit=limit) or "<li>—</li>"
        cols += (
            f'<div class="swot-col">'
            f'<div class="swot-head" style="color:{color}">{_esc(icon)} {_esc(role)} '
            f'<span class="pill {vcls}" style="font-size:9px;padding:1px 6px;vertical-align:1px">{_esc(p.get("verdict",""))}</span>'
            f'</div>'
            f'<ul>{lis}</ul></div>')
    return f'<div class="swot-grid {cls}">{cols}</div>'


def _pipeline_line(recs):
    """Describe the pipeline honestly, based on what actually produced these
    briefs. Full mode really does make six independent model calls; budget mode
    makes one that plays all six. Claiming the former when the latter ran would
    be a straightforwardly false claim in a board document."""
    modes = {(r.get("deepAnalysis") or {}).get("councilMode") for r in recs
             if r.get("deepAnalysis")}
    modes.discard(None)
    if modes == {"full"}:
        return ("six specialised AI reviewers assess each idea independently, without seeing "
                "one another's verdicts, and a chair then reconciles their actual positions.")
    if modes and "full" not in modes:
        return ("a panel of six specialised AI reviewer roles assesses each idea, and the "
                "resulting positions are reconciled into a single board view.")
    if "full" in modes:
        return ("six specialised AI reviewers assess each idea, independently for most ideas "
                "in this pack, and a chair reconciles their positions.")
    return ("a panel of six specialised AI reviewer roles assesses each idea and reconciles "
            "the result into a single board view.")


def _page(rec):
    deep = rec.get("deepAnalysis", {})
    ai = rec.get("aiEvaluation", {})
    sub_id = rec.get("submissionId", "")
    score = rec.get("weightedScore", 0)
    decision = deep.get("decision") or "Pending"
    dcls = DECISION_CLASS.get(decision, "warn")
    conf = deep.get("confidence") or "—"

    counts = {"Yes": 0, "Yes, with conditions": 0, "Not sure": 0, "No": 0}
    for p in deep.get("panel", []):
        if p.get("verdict") in counts:
            counts[p["verdict"]] += 1
    pills = (f'<span class="pill yes">{counts["Yes"]} Yes</span> '
             f'<span class="pill cond">{counts["Yes, with conditions"]} Yes, with conditions</span> '
             f'<span class="pill unsure">{counts["Not sure"]} Not sure</span> '
             f'<span class="pill no">{counts["No"]} No</span>')

    krows = "".join(
        f'<tr><td>{_esc(label)}</td><td>{w}%</td>'
        f'<td style="color:{_score_color(ai.get(k))};font-weight:700">{ai.get(k,"—")} / 5.0</td></tr>'
        for k, label, w in KPIS)

    benefits = rec.get("benefits", "")

    conds = deep.get("conditions", [])
    action_txt = deep.get("bottomLine") or (conds[0] if conds else "—")

    ch = deep.get("challenge") or {}
    if ch:
        outcome = ("decision upheld" if ch.get("decisionUpheld")
                   else f'decision revised to {_esc(deep.get("decision",""))}')
        challenge_li = (f'<li><strong>Challenge review:</strong> strongest objection tested · '
                        f'{outcome} · final confidence {_esc(ch.get("finalConfidence","—"))}</li>')
    else:
        challenge_li = ""

    # One compact line only - the full market-research section lives on the
    # deep-dive. A 1-page brief has no room for more than this without
    # pushing something else off the page.
    mr = rec.get("marketResearch")
    market_li = ""
    if mr:
        comps = mr.get("competitors") or []
        mconf = mr.get("confidence")
        conf_txt = f" · confidence {_esc(mconf)}" if mconf else ""
        if comps:
            top = comps[0].get("name", "") or ""
            if len(top) > 28:
                top = top[:27].rstrip() + "…"
            n = len(comps)
            extra = f" (e.g. {_esc(top)})" if top else ""
            market_li = f'<li><strong>Market:</strong> competes with {n} existing option{"s" if n!=1 else ""}{extra}{conf_txt}</li>'
        else:
            market_li = f'<li><strong>Market:</strong> no direct competitors found in search{conf_txt}</li>'

    score_cls = "declined" if decision == "Decline" else ""
    score_label = {"Shortlist": "Shortlisted for Committee Review",
                   "Further review": "Flagged for Further Review",
                   "Decline": "Declined"}.get(decision, "Pending Review")

    return f"""
    <div class="page">
      <div class="header-meta">
        <div class="wordmark">Meridian Digital</div>
        <div class="meta-right" style="display:flex;align-items:center">Meridian Digital · Network Services</div>
      </div>
      <h1 class="main-title">Network Services Innovation Portfolio</h1>
      <p class="sub-title">Proposal Evaluation Brief</p>
      <p class="archive-text">Idea Management · AI-Assisted Board Review</p>

      <div class="blue-bar"></div>
      <h2 class="section-heading">{_esc(rec.get("title","Untitled"))}</h2>
      <p class="section-subheading">{_esc(sub_id)} · {_esc(rec.get("submitter",""))} · {_esc(rec.get("submitterDept",""))} · {_esc(rec.get("category",""))}</p>
      <div class="green-bar"></div>

      <div class="label">Submission</div>
      <div class="content-box">{_esc(rec.get("description","—"))}</div>

      <div class="label">Expected Business Benefits</div>
      <div class="content-box">{_esc(benefits) or "—"}</div>

      <div class="label">Operational Logistics</div>
      <div class="content-box logistics-grid">
        <div><strong>Timeline:</strong> {_esc(rec.get("timeFrame","—"))}</div>
        <div><strong>Cost:</strong> {_esc(rec.get("cost","—"))}</div>
        <div><strong>Complexity:</strong> {_esc(rec.get("complexity","—"))}</div>
        <div><strong>Vendors:</strong> {_esc(rec.get("vendors","—"))}</div>
      </div>

      <div class="label">Weighted Score Breakdown</div>
      <div class="score-headline {score_cls}">{score:.2f} / 5.0 <span class="score-sub">KPI score · one input to the board's decision below</span></div>
      <table>
        <thead><tr><th>KPI Metric</th><th>Weight</th><th>Assigned Score</th></tr></thead>
        <tbody>{krows}</tbody>
      </table>

      <div class="label" style="margin-top:10px">Strengths, Weaknesses, Opportunities &amp; Threats (SWOT)</div>
      {_swot_grid(deep.get("swot"), per_col=2, cls="mini")}

      <div class="label">AI Rationale &amp; Board Verdict</div>
      <div class="content-box rationale-box">
        <ul>
          <li><strong>Outcome:</strong> <span class="deco {dcls}">{_esc(score_label)}</span> · confidence {_esc(conf)}</li>
          <li><strong>Board verdict:</strong> {pills}</li>
          <li><strong>Recommended action:</strong> {_esc(action_txt)}</li>
          {challenge_li}
          {market_li}
        </ul>
      </div>
    </div>"""


def _cover(recs):
    rows = ""
    for i, r in enumerate(sorted(recs, key=lambda x: x.get("weightedScore", 0), reverse=True), 1):
        d = r.get("deepAnalysis", {})
        dec = d.get("decision", "Pending")
        dcls = DECISION_CLASS.get(dec, "warn")
        rows += (f'<tr><td>{i}</td><td>{_esc(r.get("title",""))}</td>'
                 f'<td>{r.get("weightedScore",0):.2f}</td>'
                 f'<td><span class="pill {dcls}">{_esc(dec)}</span></td>'
                 f'<td>{_esc(d.get("confidence","—"))}</td></tr>')
    return f"""
    <div class="page">
      <div class="header-meta">
        <div class="wordmark">Meridian Digital</div>
        <div class="meta-right" style="display:flex;align-items:center">Meridian Digital · Network Services</div>
      </div>
      <h1 class="main-title">Network Services Innovation Portfolio</h1>
      <p class="sub-title">Board-Level Evaluation · Deep Analysis Summary</p>
      <p class="archive-text">Idea Management · AI-Assisted Board Review</p>

      <div class="ai-pipeline-banner">
        <strong>AI pipeline insight:</strong> {_pipeline_line(recs)} Each reviewer works to a
        fixed mandate, and administrative noise is filtered out so the most relevant proposals
        surface first. This lets management make faster, higher-quality decisions.
      </div>

      <div class="blue-bar"></div>
      <h2 class="section-heading">Portfolio Summary</h2>
      <p class="section-subheading">{len(recs)} idea(s) deep-analyzed, ranked by weighted score</p>
      <div class="green-bar"></div>

      <table>
        <thead><tr><th>#</th><th>Idea</th><th>Score</th><th>Decision</th><th>Confidence</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>"""


def _transcript_page(rec):
    """Full board discussion, every panel voice - styled like the 1-page
    brief (content-box, .swot-grid box system, tight bullets), not the
    spacious deep-dive card treatment. Only included when include_transcript=True."""
    deep = rec.get("deepAnalysis", {})
    sub_id = rec.get("submissionId", "")

    counts = {"Yes": 0, "Yes, with conditions": 0, "Not sure": 0, "No": 0}
    for p in deep.get("panel", []):
        if p.get("verdict") in counts:
            counts[p["verdict"]] += 1
    tally = (f'<span class="pill yes">{counts["Yes"]} Yes</span> '
             f'<span class="pill cond">{counts["Yes, with conditions"]} Yes, with conditions</span> '
             f'<span class="pill unsure">{counts["Not sure"]} Not sure</span> '
             f'<span class="pill no">{counts["No"]} No</span>')

    debate = _bullets(deep.get("keyDebate"), limit=4)

    ch = deep.get("challenge") or {}
    challenge_html = ""
    if ch:
        upheld = ch.get("decisionUpheld")
        outcome = ("Decision upheld" if upheld else
                   f'Decision revised to {_esc(deep.get("decision",""))} (was {_esc(deep.get("originalDecision",""))})')
        obj_lis = _bullets(ch.get("strongestObjection"), limit=3)
        resp_lis = _bullets(ch.get("boardResponse"), limit=3)
        challenge_html = (
            '<div class="label">Board Challenge Review</div>'
            '<div class="content-box">'
            f'<div class="sublabel">Strongest objection</div><ul>{obj_lis}</ul>'
            f'<div class="sublabel">Board response</div><ul>{resp_lis}</ul>'
            f'<div class="sublabel">Outcome</div>'
            f'<div>{outcome} · final confidence {_esc(ch.get("finalConfidence",""))}</div>'
            '</div>')

    # Compact market block. The 2-page tier is the board DISCUSSION tier, so it
    # gets the findings that shaped the debate, not the full competitor
    # write-up: summary bullets plus a single line naming who else is out there.
    # Full descriptions and sources stay in the deep-dive tier, and page 1
    # already carries the headline competitor count.
    mr = rec.get("marketResearch")
    market_html = ""
    if mr:
        summary_lis = _bullets(mr.get("marketSummary"), limit=2)
        comps = [c.get("name", "") for c in (mr.get("competitors") or []) if c.get("name")]
        if comps:
            shown = ", ".join(_esc(c) for c in comps[:3])
            extra = f" and {len(comps) - 3} more" if len(comps) > 3 else ""
            summary_lis += f'<li><strong>Who else does this:</strong> {shown}{extra}.</li>'
        else:
            summary_lis += '<li>No named competitors found in search.</li>'
        conf = mr.get("confidence")
        conf_txt = f' · confidence {_esc(conf)}' if conf else ''
        market_html = (
            f'<div class="label">Market Research{conf_txt}</div>'
            f'<div class="content-box"><ul>{summary_lis}</ul></div>')

    return f"""
    <div class="page transcript-page">
      <div class="header-meta">
        <div class="wordmark">Meridian Digital</div>
        <div class="meta-right" style="display:flex;align-items:center">Meridian Digital · Network Services</div>
      </div>
      <h2 class="section-heading" style="margin-top:14px">Full Board Discussion</h2>
      <p class="section-subheading">{_esc(sub_id)} · {_esc(rec.get("title",""))} · internal record, not for distribution</p>
      <div class="green-bar"></div>

      <div class="label">Board Verdict</div>
      <div class="content-box">{tally}</div>

      <div class="label" style="margin-top:10px">What Each Board Member Said</div>
      {_voice_grid(deep.get("panel"))}

      {f'<div class="label">Main Point of Disagreement</div><div class="content-box"><ul>{debate}</ul></div>' if debate else ''}
      {challenge_html}
      {market_html}
    </div>"""


def _complete_page(rec):
    """Comprehensive styled analysis — all content, all sections, no walls of text.
    Can span multiple pages naturally. This is the third export tier."""
    deep = rec.get("deepAnalysis", {})
    ai = rec.get("aiEvaluation", {})
    sub_id = rec.get("submissionId", "")
    score = rec.get("weightedScore", 0)
    decision = deep.get("decision") or "Pending"
    dcls = DECISION_CLASS.get(decision, "warn")
    conf = deep.get("confidence") or "—"

    # KPI rows
    krows = "".join(
        f'<tr><td>{_esc(label)}</td><td>{w}%</td>'
        f'<td style="color:{_score_color(ai.get(k))};font-weight:700">{ai.get(k,"—")} / 5.0</td></tr>'
        for k, label, w in KPIS)

    score_cls = "declined" if decision == "Decline" else ""
    score_label = {"Shortlist": "Shortlisted for Committee Review",
                   "Further review": "Flagged for Further Review",
                   "Decline": "Declined"}.get(decision, "Pending Review")

    # Vote tally
    counts = {"Yes": 0, "Yes, with conditions": 0, "Not sure": 0, "No": 0}
    for p in deep.get("panel", []):
        if p.get("verdict") in counts:
            counts[p["verdict"]] += 1
    pills = (f'<span class="pill yes">{counts["Yes"]} Yes</span> '
             f'<span class="pill cond">{counts["Yes, with conditions"]} Yes, with conditions</span> '
             f'<span class="pill unsure">{counts["Not sure"]} Not sure</span> '
             f'<span class="pill no">{counts["No"]} No</span>')

    # Full SWOT
    swot_html = _swot_grid(deep.get("swot"))

    # Panel voices (all members, with confidence)
    voices = ""
    for p in deep.get("panel", []):
        vcls = VERDICT_CLASS.get(p.get("verdict"), "unsure")
        conf_p = p.get("confidence", "")
        pts = "".join(f"<li>{_esc(pt)}</li>" for pt in (p.get("points") or []))
        voices += (
            f'<div class="voice">'
            f'<div class="vrow">'
            f'<span class="vrole">{_esc(p.get("icon",""))} {_esc(p.get("role",""))}</span>'
            f'<span class="pill {vcls}">{_esc(p.get("verdict",""))}</span>'
            f'{f"<span class=conf-badge>{_esc(conf_p)}</span>" if conf_p else ""}'
            f'</div>'
            f'<ul>{pts}</ul></div>')

    # Challenge round
    ch = deep.get("challenge") or {}
    challenge_html = ""
    if ch:
        upheld = ch.get("decisionUpheld")
        outcome_cls = "ok" if upheld else "warn"
        outcome_lbl = "Decision upheld" if upheld else f'Revised to {_esc(deep.get("decision",""))}'
        challenge_html = f"""
      <div class="compl-section">
        <div class="compl-head">Board Challenge Review</div>
        <div class="ch-grid">
          <div class="ch-cell">
            <div class="ch-label">Strongest objection</div>
            <div class="ch-body"><ul>{_bullets(ch.get("strongestObjection"), limit=3)}</ul></div>
          </div>
          <div class="ch-cell">
            <div class="ch-label">Board response</div>
            <div class="ch-body"><ul>{_bullets(ch.get("boardResponse"), limit=3)}</ul></div>
          </div>
        </div>
        <div style="margin-top:8px;font-size:11.5px">
          <span class="pill {outcome_cls}">{outcome_lbl}</span>
          &nbsp;Final confidence: <strong>{_esc(ch.get("finalConfidence",""))}</strong>
        </div>
      </div>"""

    # KSA context
    ksa = deep.get("ksaContext") or []
    ksa_html = ""
    if ksa:
        ksa_lis = "".join(f"<li>{_esc(x)}</li>" for x in ksa)
        ksa_html = f"""
      <div class="compl-section">
        <div class="compl-head">Fit with Saudi Vision 2030</div>
        <ul class="compl-list">{ksa_lis}</ul>
      </div>"""

    # Conditions
    conds = deep.get("conditions") or []
    conds_html = ""
    if conds:
        cond_lis = "".join(f"<li>{_esc(x)}</li>" for x in conds)
        conds_html = f"""
      <div class="compl-section">
        <div class="compl-head">Conditions &amp; Next Steps</div>
        <ul class="compl-list">{cond_lis}</ul>
      </div>"""

    # Market research (optional - only present if the idea was researched;
    # this is a live web-search finding, kept clearly separate from the
    # board's own scoring and rationale above)
    mr = rec.get("marketResearch")
    market_html = ""
    if mr:
        comp_cards = "".join(
            f'<div class="voice" style="border-left-color:{BLUE}">'
            f'<div style="font-weight:700;color:{NAVY};font-size:12.5px">{_esc(c.get("name",""))}</div>'
            f'<div class="compl-body" style="margin:3px 0">{_esc(c.get("whatTheyDo",""))}</div>'
            f'<div class="compl-body" style="color:#1c6f9c"><strong>vs. this idea:</strong> '
            f'{_esc(c.get("howThisIdeaCompares",""))}</div></div>'
            for c in (mr.get("competitors") or [])
        ) or f'<div class="compl-body">No named competitors found in search — may be a niche or internal-first idea.</div>'
        signal_lis = "".join(f"<li>{_esc(x)}</li>" for x in (mr.get("customerSignals") or []))
        gap_lis = "".join(f"<li>{_esc(x)}</li>" for x in (mr.get("marketGaps") or []))
        alt_lis = "".join(
            f'<li><strong>{_esc(a.get("competitor",""))}:</strong> {_esc(a.get("whyChooseThis",""))}</li>'
            for a in (mr.get("alternativePositioning") or [])
        )
        src_lis = "".join(
            f'<li><a href="{_esc(s.get("url",""))}">{_esc(s.get("title") or s.get("url",""))}</a></li>'
            for s in (mr.get("sources") or [])
        )
        conf = mr.get("confidence") or ""
        conf_col = GREEN if conf == "High" else ("#9a6a12" if conf == "Medium" else "#a8302f")
        conf_badge = (f'<span class="pill" style="background:#fff;color:{conf_col};'
                      f'border:1px solid {conf_col};font-size:10px;padding:2px 8px;margin-left:6px">'
                      f'confidence {_esc(conf)}</span>') if conf else ""
        summary_items = mr.get("marketSummary") or []
        if isinstance(summary_items, str):
            summary_items = [summary_items]
        summary_lis = "".join(f"<li>{_esc(x)}</li>" for x in summary_items if x)
        market_html = f"""
      <div class="compl-section section-flow">
        <div class="compl-head">Market Research {conf_badge}</div>
        {f'<ul class="compl-list" style="margin-bottom:2px">{summary_lis}</ul>' if summary_lis else ''}
        <div class="voices-grid" style="margin-top:14px">{comp_cards}</div>
        {f'<div style="font-weight:700;color:{NAVY};font-size:11.5px;margin:13px 0 5px">What users say about existing options</div><ul class="compl-list">{signal_lis}</ul>' if signal_lis else ''}
        {f'<div style="font-weight:700;color:{NAVY};font-size:11.5px;margin:13px 0 5px">Where this idea would sit</div><div class="compl-body">{_esc(mr.get("positioning",""))}</div>' if mr.get("positioning") else ''}
        {f'<div style="font-weight:700;color:{NAVY};font-size:11.5px;margin:13px 0 5px">Why choose this over each option</div><ul class="compl-list">{alt_lis}</ul>' if alt_lis else ''}
        {f'<div style="font-weight:700;color:{NAVY};font-size:11.5px;margin:13px 0 5px">Gaps / opportunities</div><ul class="compl-list">{gap_lis}</ul>' if gap_lis else ''}
        {f'<div style="font-weight:700;color:{NAVY};font-size:11.5px;margin:13px 0 5px">Sources</div><ul class="compl-list" style="font-size:11px">{src_lis}</ul>' if src_lis else ''}
      </div>"""

    return f"""
    <div class="page complete-page">
      <div class="header-meta">
        <div class="wordmark">Meridian Digital</div>
        <div class="meta-right" style="display:flex;align-items:center">Meridian Digital · Network Services</div>
      </div>
      <h1 class="main-title">Network Services Innovation Portfolio</h1>
      <p class="sub-title">Complete Board Analysis</p>
      <p class="archive-text">Idea Management · AI-Assisted Board Review · Internal Record</p>

      <div class="blue-bar"></div>
      <h2 class="section-heading">{_esc(rec.get("title","Untitled"))}</h2>
      <p class="section-subheading">{_esc(sub_id)} · {_esc(rec.get("submitter",""))} · {_esc(rec.get("submitterDept",""))} · {_esc(rec.get("category",""))}</p>
      <div class="green-bar"></div>

      <!-- Bottom line + summary -->
      {f'<div class="bottom-line-banner"><strong>Bottom line.</strong> {_esc(deep.get("bottomLine",""))}</div>' if deep.get("bottomLine") else ''}

      <div class="compl-two-col">
        <div>
          <div class="compl-head">Submission</div>
          <div class="compl-body">{_esc(rec.get("description","—"))}</div>
          <div class="compl-head" style="margin-top:12px">Executive Summary</div>
          <div class="compl-body">{_esc(deep.get("executiveSummary","—"))}</div>
        </div>
        <div>
          <div class="compl-head">Operational Logistics</div>
          <div class="compl-body">
            <strong>Timeline:</strong> {_esc(rec.get("timeFrame","—"))}<br>
            <strong>Cost:</strong> {_esc(rec.get("cost","—"))}<br>
            <strong>Complexity:</strong> {_esc(rec.get("complexity","—"))}<br>
            <strong>Vendors:</strong> {_esc(rec.get("vendors","—"))}
          </div>
          <div class="compl-head" style="margin-top:12px">KPI Score Breakdown</div>
          <table class="compl-table">
            <thead><tr><th>KPI</th><th>Wt.</th><th>Score</th></tr></thead>
            <tbody>{krows}</tbody>
          </table>
          <div class="score-headline {score_cls}" style="font-size:16px;margin:6px 0 2px">
            {score:.2f} / 5.0 <span class="score-sub">({score_label})</span>
          </div>
          <div style="margin-bottom:4px">{pills}</div>
          <div style="font-size:11px;color:{MUT}">Overall confidence: <strong>{_esc(conf)}</strong></div>
        </div>
      </div>

      <!-- SWOT -->
      <div class="compl-section">
        <div class="compl-head">Strengths, Weaknesses, Opportunities &amp; Risks (SWOT)</div>
        {swot_html}
      </div>

      <!-- Panel voices -->
      <div class="compl-section section-flow">
        <div class="compl-head">Full Board Discussion</div>
        <div class="voices-grid">{voices}</div>
      </div>

      {f'<div class="compl-section"><div class="compl-head">Main Point of Disagreement</div><div class="compl-body"><ul>{_bullets(deep.get("keyDebate"), limit=4)}</ul></div></div>' if deep.get("keyDebate") else ''}

      {challenge_html}
      {ksa_html}

      <!-- Final decision -->
      <div class="compl-section">
        <div class="compl-head">Final Decision</div>
        <div class="concl-band">
          <span class="pill {dcls}" style="font-size:13px;padding:4px 12px">{_esc(decision)}</span>
          &nbsp;&nbsp;<span style="font-size:12px">{_esc(deep.get("conclusion",""))}</span>
        </div>
      </div>

      {conds_html}
      {market_html}
    </div>"""


def build_html(records, include_transcript=False, complete=False):
    """Return a full branded HTML document.
    complete=True: renders the comprehensive third-tier view per idea.
    include_transcript=True: renders brief + full board discussion per idea."""
    recs = [r for r in records if r.get("deepAnalysis")]
    pages = ""
    if len(recs) > 1 and not complete:
        pages += _cover(recs)
    for r in sorted(recs, key=lambda x: x.get("weightedScore", 0), reverse=True):
        if complete:
            pages += _complete_page(r)
        else:
            pages += _page(r)
            if include_transcript:
                pages += _transcript_page(r)

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Network Services Innovation Portfolio - Board Briefs</title>
<style>
{_fonts_css()}
* {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
@page {{ size: A4; margin: 0; }}
body {{ font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif; color:{INK}; background:#f3f4f6;
        margin:0; padding:32px; display:flex; flex-direction:column; align-items:center; gap:32px; }}
.page {{ background:#fff; width:210mm; min-height:297mm; padding:22mm 20mm 16mm 20mm;
         box-sizing:border-box; box-shadow:0 10px 15px -3px rgba(0,0,0,.1); position:relative; }}
.page:not(:last-child) {{ page-break-after:always; }}
.complete-page {{ min-height:0; padding-bottom:20mm; }}
.header-meta {{ position:absolute; top:10mm; left:20mm; right:20mm; display:flex;
                justify-content:space-between; align-items:center; font-size:11px; color:{MUT}; font-weight:600; }}
.logo {{ height:28px; }}
.wordmark {{ font-weight:800; font-size:15px; letter-spacing:.02em; color:{NAVY}; }}
.meta-right {{ font-weight:700; color:{NAVY}; }}
.main-title {{ font-size:21px; font-weight:800; color:{NAVY}; margin:0 0 3px; letter-spacing:-.4px; width:fit-content; }}
/* Gradient title only where the renderer can actually clip a background to the
   glyphs. WeasyPrint parses these properties but does not clip, which turned
   the title into a solid filled bar; it fails this query, so it keeps the
   plain navy title above. Chrome, Edge, Safari and Firefox all pass. */
@supports ((background-clip: text) or (-webkit-background-clip: text)) {{
  .main-title {{ background:linear-gradient(90deg,#0F766E 0%,#2563EB 100%);
                 -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; }}
}}
.sub-title {{ font-size:12.5px; color:#374151; margin:0; font-weight:600; }}
.archive-text {{ font-size:10.5px; color:{MUT}; margin:2px 0 0; }}
.ai-pipeline-banner {{ background:#f6fbf9; border:1px solid #d7ece3; border-radius:12px 0 12px 0;
                       padding:11px 15px; margin-top:13px; font-size:12px; color:#33464f; line-height:1.5; }}
.blue-bar {{ height:4px; background:{BLUE}; margin:11px 0 14px; }}
.section-heading {{ font-size:18px; font-weight:800; color:{NAVY}; margin:0 0 3px; letter-spacing:-.3px; }}
.section-subheading {{ font-size:11.5px; color:#4b5563; margin:0; font-weight:600; }}
.green-bar {{ height:3px; background:{GREEN}; margin:8px 0 13px; }}
.label {{ font-size:10.5px; font-weight:800; color:{INK}; text-transform:uppercase;
          letter-spacing:.5px; margin:12px 0 5px; }}
.content-box {{ background:#fff; border:1px solid {LINE}; border-radius:12px 0 12px 0; padding:9px 14px;
                font-size:12.5px; line-height:1.45; color:#374151; }}
.content-box .sublabel {{ font-size:9.5px; font-weight:700; color:{MUT}; text-transform:uppercase;
                          letter-spacing:.4px; margin:8px 0 2px; }}
.content-box .sublabel:first-child {{ margin-top:0; }}
.content-box ul {{ margin:0; padding-left:18px; }}
.content-box li {{ margin-bottom:3px; }}
.content-box li:last-child {{ margin-bottom:0; }}
.logistics-grid {{ display:flex; gap:22px; flex-wrap:wrap; }}
.logistics-grid strong {{ color:{NAVY}; }}
.score-headline {{ font-size:19px; font-weight:800; color:{GREEN}; margin:11px 0 8px; letter-spacing:-.4px; }}
.score-headline.declined {{ color:#D92338; }}
.score-sub {{ font-size:11.5px; font-weight:600; color:{MUT}; letter-spacing:0; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; margin-bottom:12px; }}
th {{ text-align:left; font-weight:700; color:#4b5563; border-bottom:2px solid {LINE};
      padding:6px 10px; font-size:10px; text-transform:uppercase; letter-spacing:.5px; }}
td {{ padding:6.5px 10px; border-bottom:1px solid {LINE}; color:#374151; }}
td:first-child {{ font-weight:600; color:{NAVY}; }}
.rationale-box {{ background:#f9fafb; border-left:4px solid {NAVY}; }}
.pill {{ display:inline-block; padding:2px 8px; border-radius:6px 0 6px 0; font-weight:700; font-size:11.5px; }}
.pill.yes {{ background:#dcf5e8; color:#0f7a47; }}
.pill.cond {{ background:#e1f3fb; color:#1273a8; }}
.pill.unsure {{ background:#fef3d6; color:#8a5a13; }}
.pill.no {{ background:#fbe3e3; color:#a8231f; }}
.pill.ok {{ background:#dcf5e8; color:#0f7a47; }}
.pill.warn {{ background:#fef3d6; color:#8a5a13; }}
/* complete page */
.bottom-line-banner {{ background:#f0fdf4; border-left:4px solid {GREEN}; border-radius:6px 0 6px 0;
                       padding:12px 18px; font-size:13px; color:#1a4731; margin-bottom:20px; line-height:1.5; }}
.compl-two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:26px; margin-bottom:20px; }}
.compl-section {{ margin:13px 0; }}
.compl-head {{ font-size:11px; font-weight:800; color:{INK}; text-transform:uppercase;
               letter-spacing:.6px; margin-bottom:7px; border-bottom:2px solid {GREEN};
               padding-bottom:3px; display:inline-block; }}
.compl-body {{ font-size:12px; line-height:1.5; color:#374151; }}
.compl-body ul {{ margin:0; padding-left:17px; }}
.compl-body li {{ margin-bottom:3px; }}
.compl-body li:last-child {{ margin-bottom:0; }}
.compl-list {{ margin:0; padding-left:20px; font-size:12px; line-height:1.5; color:#374151; }}
.compl-list li {{ margin-bottom:5px; }}
.compl-table {{ font-size:11.5px; margin:6px 0 8px; }}
.compl-table th {{ padding:5px 8px; font-size:10px; }}
.compl-table td {{ padding:5px 8px; }}
.swot-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
.swot-col {{ background:#fafbfc; border-radius:12px 0 12px 0; padding:12px 16px; }}
.swot-head {{ font-size:12px; font-weight:700; margin-bottom:7px; }}
.swot-col ul {{ margin:0; padding-left:17px; font-size:12px; line-height:1.55; color:#374151; }}
.swot-col li {{ margin-bottom:4px; }}
.swot-grid.mini {{ gap:8px; }}
.swot-grid.mini .swot-col {{ padding:6px 10px; border-radius:8px 0 8px 0; }}
.swot-grid.mini .swot-head {{ font-size:10px; margin-bottom:2px; }}
.swot-grid.mini .swot-col ul {{ font-size:10px; line-height:1.3; padding-left:14px; }}
.swot-grid.mini .swot-col li {{ margin-bottom:1px; }}
.swot-grid.mid {{ gap:12px; }}
.swot-grid.mid .swot-col {{ padding:9px 13px; }}
.swot-grid.mid .swot-head {{ font-size:11px; margin-bottom:5px; }}
.swot-grid.mid .swot-col ul {{ font-size:11px; line-height:1.5; }}
.swot-grid.mid .swot-col li {{ margin-bottom:2px; }}
.voices-grid {{ display:flex; flex-direction:column; gap:12px; }}
.voice {{ border-left:3px solid {LINE}; background:#fafbfc; border-radius:8px 0 8px 0; padding:11px 16px; }}
.vrow {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }}
.vrole {{ font-weight:700; color:{NAVY}; font-size:13px; }}
.conf-badge {{ font-size:10.5px; color:{MUT}; background:#eef1f0; border-radius:4px 0 4px 0; padding:2px 7px; }}
.voice ul {{ margin:0; padding-left:18px; font-size:12px; color:#33464f; line-height:1.55; }}
.voice li {{ margin-bottom:3px; }}
.ch-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:10px; }}
.ch-cell {{ background:#fafbfc; border-radius:8px 0 8px 0; padding:12px 16px; }}
.ch-label {{ font-size:10.5px; font-weight:700; color:{MUT}; text-transform:uppercase; margin-bottom:5px; letter-spacing:.4px; }}
.ch-body {{ font-size:12px; color:#374151; line-height:1.55; }}
.ch-body ul {{ margin:0; padding-left:16px; }}
.ch-body li {{ margin-bottom:3px; }}
.ch-body li:last-child {{ margin-bottom:0; }}
.concl-band {{ background:#f9fafb; border:1px solid {LINE}; border-radius:12px 0 12px 0;
               padding:14px 18px; font-size:12.5px; display:flex; align-items:center; gap:12px; flex-wrap:wrap; line-height:1.5; }}
/* print */
.save-btn {{ display:none !important; }}
@media print {{
  body {{ background:#fff; padding:0; gap:0; }}
  .save-btn {{ display:none !important; }}

  /* ── SUMMARY pages: locked to exactly 1 A4 page ── */
  .page:not(.transcript-page):not(.complete-page) {{
    box-shadow:none; margin:0; width:210mm; height:297mm; min-height:0;
    overflow:hidden; break-inside:avoid; page-break-inside:avoid;
    padding:20mm 18mm 14mm 18mm;
  }}
  .page:not(.transcript-page):not(.complete-page) .label {{ margin:9px 0 4px; }}
  .page:not(.transcript-page):not(.complete-page) .blue-bar {{ margin:8px 0 10px; }}
  .page:not(.transcript-page):not(.complete-page) .green-bar {{ margin:6px 0 10px; }}
  .page:not(.transcript-page):not(.complete-page) .score-headline {{ margin:8px 0 6px; }}
  .page:not(.transcript-page):not(.complete-page) table {{ margin-bottom:8px; }}
  .page:not(.transcript-page):not(.complete-page) .content-box li {{ margin-bottom:2px; }}
  .page:not(.transcript-page):not(.complete-page) .label {{ margin:9px 0 4px; }}
  .page:not(.transcript-page):not(.complete-page) .content-box {{ padding:7px 12px; font-size:12px; }}
  .page:not(.transcript-page):not(.complete-page) td {{ padding:5px 8px; }}
  .page:not(.transcript-page):not(.complete-page) th {{ padding:5px 8px; }}
  .page:not(.transcript-page):not(.complete-page) .blue-bar {{ margin:9px 0 11px; }}
  .page:not(.transcript-page):not(.complete-page) .green-bar {{ margin:6px 0 10px; }}
  .page:not(.transcript-page):not(.complete-page) .score-headline {{ margin:8px 0 6px; }}

  /* ── TRANSCRIPT + COMPLETE pages: natural flow across sheets ── */
  /* Slightly tighter section rhythm on the discussion page. Boxes here are
     break-protected and move as whole units, so a small spacing surplus is
     what decides whether the last box fits or orphans onto its own sheet -
     an almost-empty extra page is worse than a few px of breathing room. */
  .transcript-page .label {{ margin:9px 0 4px; }}
  .transcript-page .content-box {{ padding:8px 13px; }}
  .transcript-page .content-box li {{ margin-bottom:2px; }}

  /* The absolute-positioned header only renders on the first physical sheet,
     so we switch it to a normal in-flow block for these pages. */
  .transcript-page,
  .complete-page {{
    box-shadow:none; margin:0; width:210mm; min-height:0;
    padding:14mm 18mm 14mm 18mm;  /* uniform padding — no top gap for abs header */
    position:relative;
  }}
  .transcript-page .header-meta,
  .complete-page .header-meta {{
    position:static;              /* flow it normally instead of absolute */
    display:flex;
    justify-content:space-between;
    align-items:center;
    margin-bottom:10mm;           /* gap between header and content */
  }}

  /* prevent individual deep-dive board voice cards from splitting across sheets */
  .voices-grid .voice {{
    break-inside:avoid;
    page-break-inside:avoid;
  }}

  /* prevent complete-page sections and SWOT/voice-grid columns from splitting -
     this also covers the 2-page tier's board-member grid, which reuses the
     same .swot-grid/.swot-col classes */
  .compl-two-col,
  .swot-grid,
  .swot-col,
  .ch-grid,
  .ch-cell,
  .concl-band,
  .bottom-line-banner {{
    break-inside:avoid;
    page-break-inside:avoid;
  }}

  /* prevent the 2-page tier's tally/debate/challenge/market boxes from
     splitting mid-box across a sheet boundary - page 1's .content-box uses
     are already covered by that whole page being forced atomic above */
  .transcript-page .content-box {{
    break-inside:avoid;
    page-break-inside:avoid;
  }}
  /* compl-sections avoid breaking EXCEPT the tall board-discussion one, which
     flows naturally (its voice cards keep their own break-inside:avoid) */
  .compl-section:not(.section-flow) {{
    break-inside:avoid;
    page-break-inside:avoid;
  }}

  /* keep section headings glued to their first content block */
  .compl-head {{ break-after:avoid; page-break-after:avoid; }}
  .label {{ break-after:avoid; page-break-after:avoid; }}

  .page:last-child {{ page-break-after:avoid; }}
}}
</style></head><body>
{pages}
</body></html>"""


