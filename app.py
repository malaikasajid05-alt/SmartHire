"""
SmartHire - Streamlit app (Day 4)

How Streamlit works (the only 3 ideas you need):
1. Streamlit runs this whole file from top to bottom every time the user clicks something.
2. Because of that, anything we want to REMEMBER (results, shortlist, current screen)
   is stored in st.session_state, which survives between runs.
3. Every st.something(...) call draws something on the page, in the order written.
"""

import html
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from preprocessing.pdf_extractor import extract_text_from_pdf
from utils.skills import extract_skills
from utils.prediction_service import (
    predict_single_resume,
    predict_custom_single_resume
)
st.set_page_config(page_title="SmartHire", page_icon="💼", layout="wide")

# ------------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------------
PLUM, MINT, PALE, MUTED, TRACK = "#5c1640", "#bde3d2", "#F4FAF7", "#6B4A5E", "#D5E8DE"
BASE_DIR = Path(__file__).resolve().parent

# The three jobs the model was trained on: name -> (job id, description file)
# Jobs supported by the trained Random Forest model
JOBS = {
    "Data Analyst": ("JD001", "JD001_data_analyst.txt"),
    "Node.js Backend Developer": ("JD002", "JD002_backend_developer.txt"),
    "Core Python Developer": ("JD003", "JD003_core_python_developer.txt"),
}

# Additional IT job categories
# These use the custom rule-based matching pipeline.
ADDITIONAL_JOB_OPTIONS = [
    "Java Developer",
    "Python Developer",
    "Frontend Developer",
    "Full Stack Developer",
    "Mobile App Developer",
    "AI/ML Engineer",
    "Data Scientist",
    "DevOps Engineer",
    "Cloud Engineer",
    "Cybersecurity Engineer",
    "QA / Software Tester",
    "Database Administrator",
    "Network Engineer",
    "IT Support Engineer",
]

# ------------------------------------------------------------------
# 2. LOOK AND FEEL (plain CSS that restyles Streamlit)
# ------------------------------------------------------------------
st.markdown(f"""<style>
/* Less empty space above the main content */
[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 2rem; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: {PLUM}; }}
[data-testid="stSidebar"] * {{ color: #ffffff; }}
[data-testid="stSidebar"] button {{ background: transparent; border: 0; justify-content: flex-start; }}
/* Left-align the nav labels (the text lives in inner div/p elements) */
[data-testid="stSidebar"] button div,
[data-testid="stSidebar"] button p {{ width: 100%; text-align: left; justify-content: flex-start; }}
[data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{ background: {MINT}; }}
[data-testid="stSidebar"] button[kind="primary"] *, [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] * {{ color: {PLUM}; font-weight: 700; }}
/* Note pinned to the bottom of the sidebar */
.sidebar-note {{ position: fixed; bottom: 1rem; left: 1.5rem; width: 16rem; font-size: 13px; line-height: 1.4; color: #e8d5e0; }}

.chip {{ display:inline-block; border-radius:14px; padding:3px 10px; margin:2px 4px 2px 0; font-size:12px; font-weight:600; }}
.ok {{ background:{MINT}; color:{PLUM}; }}
.no {{ background:#fff; color:{PLUM}; border:1px dashed {PLUM}; }}
.dark {{ background:{PLUM}; color:{MINT}; }}
.muted {{ color:{MUTED}; font-size:13px; }}
.step {{ display:inline-flex; align-items:center; gap:8px; margin-right:26px; font-size:14px; }}
.dot {{ width:26px; height:26px; border-radius:13px; border:2px solid {PLUM}; display:inline-flex; align-items:center; justify-content:center; font-weight:700; background:#fff; }}
.dot.now {{ background:{PLUM}; color:{MINT}; }}
.dot.done {{ background:{MINT}; }}
.evidence {{ background:{PALE}; border-left:4px solid {PLUM}; padding:8px 12px; border-radius:6px; margin:6px 0; font-size:14px; }}
.barwrap {{ display:flex; align-items:center; gap:10px; margin:8px 0; font-size:14px; }}
.bartrack {{ flex:1; height:10px; background:{TRACK}; border-radius:5px; }}
.barfill {{ height:10px; background:{PLUM}; border-radius:5px; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# 3. SMALL HELPERS THAT BUILD HTML (chips, score ring, bars, steps)
# ------------------------------------------------------------------
def chip(text, kind):
    return f'<span class="chip {kind}">{html.escape(str(text))}</span>'


def label_chip(label):
    return chip(label, {"Strong": "dark", "Moderate": "ok", "Low": "no"}[label])


def chips(items, kind, limit=4):
    shown = "".join(chip(x, kind) for x in items[:limit])
    if len(items) > limit:
        shown += f'<span class="muted">+{len(items) - limit} more</span>'
    return shown


def ring(pct, size=64):
    """Circular score drawn as SVG."""
    r = size * 0.39
    c = 2 * 3.1416 * r
    mid = size / 2
    w = size / 9
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" role="img" aria-label="{pct} percent match">'
        f'<circle cx="{mid}" cy="{mid}" r="{r:.1f}" fill="none" stroke="{TRACK}" stroke-width="{w:.1f}"/>'
        f'<circle cx="{mid}" cy="{mid}" r="{r:.1f}" fill="none" stroke="{PLUM}" stroke-width="{w:.1f}" stroke-linecap="round" '
        f'stroke-dasharray="{c * pct / 100:.1f} {c:.1f}" transform="rotate(-90 {mid} {mid})"/>'
        f'<text x="{mid}" y="{mid + size * 0.07:.1f}" text-anchor="middle" font-size="{size * 0.22:.0f}" '
        f'font-weight="700" fill="{PLUM}">{pct}%</text></svg>'
    )


def bar(label, pct):
    return (
        f'<div class="barwrap"><span style="width:120px">{label}</span>'
        f'<div class="bartrack"><div class="barfill" style="width:{min(pct, 100)}%"></div></div>'
        f'<b style="width:56px">{pct:.0f}%</b></div>'
    )


def stepper(active):
    names = ["Job description", "Add resumes", "Review ranking"]
    out = ""
    for i, name in enumerate(names, start=1):
        state = "done" if i < active else ("now" if i == active else "")
        mark = "✓" if i < active else i
        out += f'<span class="step"><span class="dot {state}">{mark}</span>{name}</span>'
    st.markdown(out, unsafe_allow_html=True)


UPLOAD_ILLUSTRATION = f"""<div style="text-align:center"><svg width="130" height="90" viewBox="0 0 120 84" aria-hidden="true">
<rect x="14" y="14" width="50" height="62" rx="6" fill="#fff" stroke="{PLUM}" stroke-width="2" transform="rotate(-8 39 45)"/>
<rect x="52" y="8" width="50" height="62" rx="6" fill="{MINT}" stroke="{PLUM}" stroke-width="2" transform="rotate(7 77 39)"/>
<path d="M62 28h26M62 38h26M62 48h16" stroke="{PLUM}" stroke-width="2" stroke-linecap="round"/>
<circle cx="60" cy="62" r="16" fill="{PLUM}"/>
<path d="M60 70V54M53 60l7-7 7 7" stroke="{MINT}" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg></div>"""


# ------------------------------------------------------------------
# 4. WORKER FUNCTIONS (reading PDFs, loading the AI, finding evidence)
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_pdf_text(data: bytes) -> str:
    """Return the text of a PDF, or '' if it cannot be read (e.g. a scan)."""
    try:
        return extract_text_from_pdf(BytesIO(data))
    except Exception:
        return ""


@st.cache_resource(show_spinner="Loading the AI models (the first time can take a minute)...")
def load_engine():
    """Load the AI parts once, then reuse them on every click."""
    from models.random_forest import load_model
    from utils.prediction_service import predict_single_resume
    return predict_single_resume, load_model()


def evidence_lines(text, matched_skills, limit=3):
    """Pick resume lines that mention a skill the candidate matched."""
    found = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) >= 25 and set(extract_skills(line)) & set(matched_skills):
            found.append(line[:180])
        if len(found) == limit:
            break
    return found



def run_ranking(job_name, jd_text, readable):
    """Score every readable resume and store the ranked table."""

    # Every job, built-in or pasted, goes through the same rule-based scoring so
    # rankings are produced the same way for any job description.
    is_custom = True

    rows, texts, skipped = [], {}, []

    # Load the appropriate prediction function
    if is_custom:
        from utils.prediction_service import predict_custom_single_resume
        predictor = predict_custom_single_resume
        bundle = None
    else:
        from utils.prediction_service import predict_single_resume
        from models.random_forest import load_model

        predictor = predict_single_resume
        bundle = load_model()
        job_id = JOBS[job_name][0]

    progress = st.progress(0.0, text="Starting...")

    for i, (rid, resume_text) in enumerate(readable, start=1):
        try:
            if is_custom:
                result = predictor(resume_text, jd_text)

                # Prepare common display fields
                result["matched_skills"] = result["matched_technical_skills"]
                result["missing_skills"] = result["missing_technical_skills"]
                result["skill_match_percentage"] = result["score_breakdown"]["technical_skills"]
                result["keyword_match_percentage"] = result["score_breakdown"]["technical_skills"]
                result["semantic_similarity_percentage"] = result["score_breakdown"]["semantic_similarity"]

            else:
                result = predictor(
                    resume_text,
                    job_id,
                    jd_text,
                    bundle
                )

            result["resume_id"] = rid

            rows.append(result)
            texts[rid] = resume_text

        except Exception as error:
            skipped.append(f"{rid}: {error}")

        progress.progress(
            i / len(readable),
            text=f"Analysed {i} of {len(readable)}: {rid}"
        )

    progress.empty()

    if rows:
        df = pd.DataFrame(rows)

        if is_custom:
            df = df.sort_values(
                by="custom_score",
                ascending=False
            )
        else:
            df = df.sort_values(
                ["strong_probability", "keyword_match_percentage"],
                ascending=False
            )

        df = df.reset_index(drop=True)
    else:
        df = None

    st.session_state.update(
        results=df,
        texts=texts,
        skipped=skipped,
        job_name=job_name,
        is_custom=is_custom,
        shortlist=[]
    )



# ------------------------------------------------------------------
# 5. MEMORY (session_state) AND BUTTON ACTIONS
# ------------------------------------------------------------------
defaults = {
    "page": "upload",
    "results": None,
    "texts": {},
    "skipped": [],
    "job_name": None,
    "shortlist": [],
    "selected": None,
    "is_custom": False
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)


def go(page):
    st.session_state.page = page


def open_detail(resume_id):
    st.session_state.selected = resume_id
    st.session_state.page = "detail"


def toggle_shortlist(resume_id):
    shortlist = st.session_state.shortlist
    if resume_id in shortlist:
        shortlist.remove(resume_id)
    else:
        shortlist.append(resume_id)


def shortlist_button(resume_id, key):
    chosen = resume_id in st.session_state.shortlist
    st.button("★ Shortlisted" if chosen else "☆ Shortlist", key=key,
              type="primary" if chosen else "secondary", use_container_width=True,
              on_click=toggle_shortlist, args=(resume_id,))


# ------------------------------------------------------------------
# 6. SIDEBAR (navigation)
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 💼 SmartHire")
    for page, label in [("upload", "New screening"), ("results", "Ranked results"), ("shortlist", "Shortlist")]:
        active = st.session_state.page == page or (page == "results" and st.session_state.page == "detail")
        st.button(label, key=f"nav_{page}", use_container_width=True,
                  type="primary" if active else "secondary", on_click=go, args=(page,))
    # Pinned to the bottom by the .sidebar-note CSS rule
    st.markdown('<div class="sidebar-note">You make the final hiring decision.<br>SmartHire only suggests.</div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------
# 7. SCREEN 1 - NEW SCREENING
# ------------------------------------------------------------------

def screen_upload():
    st.title("Screen resumes in 3 simple steps")
    st.markdown(
        '<p class="muted">Give SmartHire one job and many resumes. '
        'It ranks the best fits and shows why.</p>',
        unsafe_allow_html=True
    )

    stepper(2)

    left, right = st.columns(2, gap="large")

    # LEFT CARD: JOB DESCRIPTION
    with left, st.container(border=True):
        st.subheader("1 · Job description")

        job_options = (
            list(JOBS.keys())
            + ADDITIONAL_JOB_OPTIONS
            + ["Custom IT Job Description"]
        )

        job_name = st.selectbox(
            "Which job are you hiring for?",
            job_options
        )

        # Original three jobs use their saved descriptions.
        if job_name in JOBS:
            default_text = (
                BASE_DIR
                / "data"
                / "job_descriptions"
                / JOBS[job_name][1]
            ).read_text(encoding="utf-8")

            jd_text = st.text_area(
                "Job description (you can edit it)",
                value=default_text,
                height=250,
                key=f"jd_{job_name}"
            )

        # Additional categories and Custom IT use pasted descriptions.
        else:
            if job_name == "Custom IT Job Description":
                description_label = "Paste your IT job description here"
                placeholder_text = (
                    "Paste the complete IT job description here..."
                )
            else:
                description_label = (
                    f"Paste the job description for {job_name}"
                )
                placeholder_text = (
                    f"Paste the complete {job_name} job description here..."
                )

            jd_text = st.text_area(
                description_label,
                height=250,
                placeholder=placeholder_text,
                key=f"jd_custom_{job_name}"
            )

        skills = extract_skills(jd_text)

        st.markdown(
            ("Skills found: " + chips(skills, "ok", limit=8))
            if skills
            else '<span class="muted">No known skills found in this text.</span>',
            unsafe_allow_html=True
        )

    # RIGHT CARD: RESUME UPLOAD
    readable, unreadable = [], []
    invalid_reasons = []

    with right, st.container(border=True):
        st.subheader("2 · Resumes (PDF)")

        st.markdown(
            UPLOAD_ILLUSTRATION,
            unsafe_allow_html=True
        )

        files = st.file_uploader(
            "Drag and drop text-based PDF resumes",
            type=["pdf"],
            accept_multiple_files=True,
            help="Only PDF files are accepted. DOCX, TXT and image files are not supported."
        )

        used = set()

        for f in files or []:
            rid = Path(f.name).stem

            while rid in used:
                rid += "_2"

            used.add(rid)
            file_bytes = f.getvalue()

            if not file_bytes:
                unreadable.append(rid)
                invalid_reasons.append(
                    f"{f.name}: The PDF is empty (0 bytes). Upload a PDF containing resume content."
                )
                continue

            text = read_pdf_text(file_bytes)

            if not text.strip():
                unreadable.append(rid)
                invalid_reasons.append(
                    f"{f.name}: No readable text was found. The PDF may be blank, scanned as an image, or damaged/corrupted. Upload a text-based PDF."
                )
                continue

            # Very short files are usually incomplete and cannot be ranked reliably.
            if len(text.split()) < 30:
                unreadable.append(rid)
                invalid_reasons.append(
                    f"{f.name}: The resume contains too little readable text (fewer than 30 words). Upload a complete resume."
                )
                continue

            readable.append((rid, text))

        if readable:
            st.success(f"{len(readable)} resume(s) ready for screening.")

        if invalid_reasons:
            for reason in invalid_reasons:
                st.warning(reason)

        if not files:
            st.caption("No resumes uploaded yet. Upload at least one PDF resume.")

    # RANKING BUTTON
    if st.button(
        f"Rank {len(readable)} candidates  →",
        type="primary"
    ):
        validation_errors = []

        if not jd_text or not jd_text.strip():
            validation_errors.append(
                "Add a job description before ranking candidates."
            )

        if not files:
            validation_errors.append(
                "Upload at least one PDF resume before ranking candidates."
            )
        elif not readable:
            validation_errors.append(
                "No valid resumes are available. Check the file warnings above and upload readable PDF resumes."
            )

        if validation_errors:
            for message in validation_errors:
                st.error(message)
        else:
            run_ranking(job_name, jd_text, readable)

            st.session_state.skipped += [
                f"{rid}: file could not be read or did not contain enough text"
                for rid in unreadable
            ]

            go("results")
            st.rerun()

    st.markdown(
        '<p class="muted">Blank, damaged, scanned-without-text, and very short PDFs are skipped. '
        'Only readable PDF resumes are ranked.</p>',
        unsafe_allow_html=True
    )


def screen_results():
    df = st.session_state.results
    is_custom = st.session_state.get("is_custom", False)

    if df is None:
        st.title("Ranked results")
        st.info("No results yet. Start a new screening first.")
        st.button(
            "Start a new screening",
            type="primary",
            on_click=go,
            args=("upload",)
        )
        return

    st.title(f"Best fits for {st.session_state.job_name}")

    st.markdown(
        f'<p class="muted">{len(df)} resumes ranked. '
        'Open a candidate to see the evidence, then shortlist.</p>',
        unsafe_allow_html=True
    )

    stepper(3)

    # Same prediction key for predefined and custom jobs
    st.markdown(
        '<span class="muted">Prediction key: </span>'
        + label_chip("Strong")
        + label_chip("Moderate")
        + label_chip("Low")
        + '<span class="muted"> · ring = overall match</span>',
        unsafe_allow_html=True
    )

    # Candidate cards
    for rank, row in enumerate(df.to_dict("records"), start=1):
        rid = row["resume_id"]

        if is_custom:
            score = round(row["custom_score"])

            # The label is decided in prediction_service (score + core-skill checks)
            predicted_label = row["predicted_label"]

        else:
            score = round(row["strong_probability"])
            predicted_label = row["predicted_label"]

        with st.container(border=True):

            c_rank, c_ring, c_id, c_skills, c_btn = st.columns(
                [0.4, 1, 1.6, 5, 1.7],
                vertical_alignment="center"
            )

            # Ranking number
            c_rank.markdown(f"### {rank}")

            # Overall matching ring
            c_ring.markdown(
                ring(score),
                unsafe_allow_html=True
            )

            # Resume ID and prediction label
            c_id.markdown(
                f"**{html.escape(rid)}**<br>"
                f"{label_chip(predicted_label)}",
                unsafe_allow_html=True
            )

            # Matched and missing skills
            matched = row.get("matched_skills", []) or []
            missing = row.get("missing_skills", []) or []

            has = chips(matched, "ok")
            missing_chips = chips(missing, "no")

            pref_missing = row.get("preferred_missing_skills", []) or []
            pref_line = (
                f'<br><span class="muted">Nice to have</span> '
                f'{chips(pref_missing, "no")}'
                if pref_missing else ""
            )

            c_skills.markdown(
                f'<span class="muted">Has</span> '
                f'{has or "None found"}<br>'
                f'<span class="muted">Missing</span> '
                f'{missing_chips or "Nothing important"}'
                f'{pref_line}',
                unsafe_allow_html=True
            )

            if row.get("limited_skills"):
                c_skills.caption(
                    "Basic / learning level only: "
                    + ", ".join(row["limited_skills"])
                )

            for note in row.get("label_notes", []) or []:
                c_skills.caption(f"⚠ {note}")

            # Shortlist button
            with c_btn:
                shortlist_button(rid, f"short_{rid}")

                # Separate way to open candidate evidence
                st.button(
                    "View details",
                    key=f"view_{rid}",
                    use_container_width=True,
                    on_click=open_detail,
                    args=(rid,)
                )

    # Show skipped resumes
    for message in st.session_state.skipped:
        st.warning(f"Skipped - {message}")

    # CSV export
    if is_custom:
        export = df[
            [
                "resume_id",
                "predicted_label",
                "custom_score",
                "experience_status",
                "education_status",
                "matched_technical_skills",
                "missing_technical_skills"
            ]
        ]
    else:
        export = df[
            [
                "resume_id",
                "predicted_label",
                "strong_probability",
                "keyword_match_percentage",
                "semantic_similarity_percentage",
                "skill_match_percentage"
            ]
        ]

    st.download_button(
        "Download ranking (CSV)",
        export.to_csv(index=False).encode("utf-8"),
        "smarthire_ranking.csv",
        "text/csv"
    )

# ------------------------------------------------------------------
# 9. SCREEN 3 - CANDIDATE DETAIL
# ------------------------------------------------------------------

def screen_detail():
    df = st.session_state.results
    rid = st.session_state.selected
    is_custom = st.session_state.get("is_custom", False)

    if df is None or rid not in set(df["resume_id"]):
        go("results")
        st.rerun()

    row = df[df["resume_id"] == rid].iloc[0].to_dict()

    st.button("← Back to ranking", on_click=go, args=("results",))

    if is_custom:
        st.markdown(
            f"## {html.escape(rid)} &nbsp; "
            f"{label_chip(row['predicted_label'])} &nbsp; "
            f"**{row['custom_score']:.2f}% match**",
            unsafe_allow_html=True
        )
        for note in row.get("label_notes", []) or []:
            st.warning(note)
        for wanted, found in (row.get("equivalent_matches") or {}).items():
            st.caption(f"✓ {found} counted as a similar tool for: {wanted}")
        st.markdown(
            '<p class="muted">Custom IT job matching results and qualifications.</p>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"## {html.escape(rid)} &nbsp; "
            f"{label_chip(row['predicted_label'])}",
            unsafe_allow_html=True
        )
        st.markdown(
            '<p class="muted">Why? See the three scores and the resume evidence.</p>',
            unsafe_allow_html=True
        )

    left, right = st.columns([1, 2.4], gap="large")

    with left, st.container(border=True):
        if is_custom:
            st.markdown(
                f'<div style="text-align:center">'
                f'{ring(round(row["custom_score"]), 150)}'
                f'<br><b>Custom matching score</b>'
                f'<br><span class="muted">Skill and semantic matching</span>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div style="text-align:center">'
                f'{ring(round(row["strong_probability"]), 150)}'
                f'<br><b>Match score</b>'
                f'<br><span class="muted">How likely the model thinks this is a Strong fit</span>'
                f'</div>',
                unsafe_allow_html=True
            )

    with right:
        with st.container(border=True):
            if is_custom:
                breakdown = row["score_breakdown"]

                st.markdown(
                    bar("Technical skills", breakdown["technical_skills"])
                    + bar("Soft skills", breakdown["soft_skills"])
                    + bar("Semantic similarity", breakdown["semantic_similarity"]),
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    bar("Meaning (AI)", row["semantic_similarity_percentage"])
                    + bar("Keywords", row["keyword_match_percentage"])
                    + bar("Skills", row["skill_match_percentage"]),
                    unsafe_allow_html=True
                )


        if is_custom:
            with st.container(border=True):
                st.markdown("### Qualification Evaluation")

                exp = row.get("experience_evaluation") or {}
                edu = row.get("education_evaluation") or {}

                # Experience information
                st.markdown("**Experience**")

                if exp.get("resume_years") is not None:
                    st.write(
                        f"Experience found in resume: "
                        f"{exp['resume_years']} years"
                    )
                else:
                    st.write(
                        "Experience duration: Not explicitly mentioned in resume"
                    )

                if exp.get("required_minimum_years") is not None:
                    st.write(
                        f"Minimum experience required: "
                        f"{exp['required_minimum_years']} years"
                    )
                else:
                    st.write(
                        "Minimum experience required: Not specified in job description"
                    )

                st.caption(
                    f"Requirement status: {row['experience_status']}"
                )

                st.divider()

                # Education information
                st.markdown("**Education**")

                degrees = edu.get("resume_degrees", [])
                fields = edu.get("resume_fields", [])

                if degrees:
                    st.write("Education level:", ", ".join(degrees))
                else:
                    st.write("Education level: Not detected")

                if fields:
                    st.write("Fields of study:", ", ".join(fields))
                else:
                    st.write("Fields of study: Not detected")

                required_degrees = edu.get("required_degrees", [])
                required_fields = edu.get("required_fields", [])

                if required_degrees or required_fields:
                    st.write("Education requirements:")
                    if required_degrees:
                        st.write("Required degree:", ", ".join(required_degrees))
                    if required_fields:
                        st.write("Required field:", ", ".join(required_fields))
                else:
                    st.write(
                        "Education requirements: Not specified in job description"
                    )

                st.caption(
                    f"Requirement status: {row['education_status']}"
                )

        with st.container(border=True):
            st.markdown("**Evidence from the resume**")

            lines = evidence_lines(
                st.session_state.texts.get(rid, ""),
                row["matched_skills"]
            )

            for line in lines:
                st.markdown(
                    f'<div class="evidence">{html.escape(line)}</div>',
                    unsafe_allow_html=True
                )

            if not lines:
                st.markdown(
                    '<span class="muted">No matching lines found.</span>',
                    unsafe_allow_html=True
                )

            st.markdown(
                "Has: "
                + (chips(row["matched_skills"], "ok", 10) or "none")
                + "<br>Missing: "
                + (chips(row["missing_skills"], "no", 10) or "nothing important"),
                unsafe_allow_html=True
            )

            if is_custom:
                st.markdown("**Soft skills mentioned**")
                st.markdown(
                    "Has: "
                    + (chips(row["matched_soft_skills"], "ok", 10) or "none")
                    + "<br>Missing: "
                    + (chips(row["missing_soft_skills"], "no", 10) or "none"),
                    unsafe_allow_html=True
                )

    shortlist_button(rid, f"detail_short_{rid}")


# ------------------------------------------------------------------
# 10. SHORTLIST PAGE
# ------------------------------------------------------------------

def screen_shortlist():
    st.title("Your shortlist")

    chosen = st.session_state.shortlist
    df = st.session_state.results
    is_custom = st.session_state.get("is_custom", False)

    if not chosen or df is None:
        st.info(
            "Nobody is shortlisted yet. Open Ranked results "
            "and press ☆ Shortlist on the candidates you like."
        )
        return

    st.markdown(
        f'<p class="muted">{len(chosen)} candidate(s) chosen by you.</p>',
        unsafe_allow_html=True
    )

    selected_df = df[df["resume_id"].isin(chosen)]

    for row in selected_df.to_dict("records"):
        with st.container(border=True):
            a, b, c, d = st.columns(
                [1, 2, 5, 2],
                vertical_alignment="center"
            )

            if is_custom:
                a.markdown(
                    ring(round(row["custom_score"]), 56),
                    unsafe_allow_html=True
                )
                b.markdown(
                    f"**{html.escape(row['resume_id'])}**"
                    f"<br>{label_chip(row['predicted_label'])} "
                    f"{row['custom_score']:.2f}% match",
                    unsafe_allow_html=True
                )
            else:
                a.markdown(
                    ring(round(row["strong_probability"]), 56),
                    unsafe_allow_html=True
                )
                b.markdown(
                    f"**{html.escape(row['resume_id'])}**"
                    f"<br>{label_chip(row['predicted_label'])}",
                    unsafe_allow_html=True
                )

            c.markdown(
                chips(row["matched_skills"], "ok", 6),
                unsafe_allow_html=True
            )

            if is_custom:
                c.markdown(
                    f'<span class="muted">Experience: '
                    f'{html.escape(row["experience_status"])}'
                    f' · Education: '
                    f'{html.escape(row["education_status"])}</span>',
                    unsafe_allow_html=True
                )

            with d:
                shortlist_button(
                    row["resume_id"],
                    f"sl_{row['resume_id']}"
                )

    if is_custom:
        export = selected_df[
            [
                "resume_id",
                "predicted_label",
                "custom_score",
                "experience_status",
                "education_status"
            ]
        ]
    else:
        export = selected_df[
            [
                "resume_id",
                "predicted_label",
                "strong_probability"
            ]
        ]

    st.download_button(
        "Download shortlist (CSV)",
        export.to_csv(index=False).encode("utf-8"),
        "smarthire_shortlist.csv",
        "text/csv"
    )

# ------------------------------------------------------------------
# 11. SHOW THE RIGHT SCREEN
# ------------------------------------------------------------------
{"upload": screen_upload, "results": screen_results,
 "detail": screen_detail, "shortlist": screen_shortlist}[st.session_state.page]()
