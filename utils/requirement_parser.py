"""
Smarter skill matching for custom job descriptions.

The old logic treated every skill mentioned anywhere in the job description as an
equally important, must-have skill. That is wrong for real job descriptions:

  * "Redux Toolkit OR React Query"        -> only ONE of them is needed
  * "Tailwind CSS, Material UI, or similar" -> only ONE of them is needed
  * "PREFERRED QUALIFICATIONS: Node.js"     -> nice to have, not a must-have
  * "Cypress" vs "Playwright"               -> same job, should earn partial credit
  * "React (basic)" vs 3 years of React     -> not the same level of skill

This module reads the job description section by section and scores the resume
with those rules. Every number used in the scoring is a named constant below,
so it is easy to tune.
"""

import re

from utils.skills import (
    alias_pattern,
    SKILL_DICTIONARY,
    SKILL_IMPLIES,
    SKILL_FAMILIES,
    SKILL_EQUIVALENTS,
    GENERIC_SKILLS,
)

# ------------------------------------------------------------------
# Scoring constants (tune here)
# ------------------------------------------------------------------
REQUIRED_WEIGHT = 1.0      # a normal required skill
PREFERRED_WEIGHT = 0.5     # a "nice to have" skill counts half as much
CORE_MULTIPLIER = 2.0      # the skill in the job title counts double
EQUIVALENT_CREDIT = 0.75   # e.g. JD wants Cypress, resume has Playwright
LIMITED_CREDIT = 0.3       # skill is only "basic" / "learning" in the resume
PROCESS_MULTIPLIER = 0.4   # Agile/Scrum/Jira are ways of working, not core tech

# A job with many listed technologies cannot expect every candidate to know all
# of them. The share of requirements a strong candidate is expected to cover
# shrinks as the list grows: 6 items -> ~95%, 12 -> ~77%, 20+ -> 55%.
TARGET_BASE = 1.13
TARGET_PER_ITEM = 0.03
TARGET_FLOOR = 0.55
TARGET_CEILING = 0.95

PROCESS_SKILLS = {"Agile", "Scrum", "Jira", "Confluence"}
# Only used as proof on a resume (e.g. "event-driven" backs up Microservices).
# Never required just because the job description mentions it.
EVIDENCE_ONLY_SKILLS = {"Event-Driven Architecture", "SOAP Web Services", "SVN"}


# ------------------------------------------------------------------
# 1. Reading the job description section by section
# ------------------------------------------------------------------
IGNORE_HEADERS = (
    "about the company", "about us", "company description", "who we are",
    "what we offer", "we offer", "benefits", "perks", "why join",
    "equal opportunity", "why ", "hiring process", "interview process",
    "how to apply", "application process", "compensation", "salary",
)
PREFERRED_HEADERS = (
    "preferred", "nice to have", "good to have", "bonus", "a plus",
    "plus points", "desirable", "optional",
)
REQUIRED_HEADERS = (
    "requirement", "qualification", "responsibilit", "key skills", "skills",
    "must have", "what we want", "what you", "your role", "duties",
    "about the role", "job description", "the role", "role overview",
)

_BULLET = ("•", "-", "*", "–", "·", "●")


def _looks_like_header(line):
    if line.startswith(_BULLET) or len(line) > 60 or line.endswith("."):
        return False
    return line.isupper() or line.endswith(":") or len(line.split()) <= 4


def _header_kind(line):
    low = line.lower()
    if any(h in low for h in IGNORE_HEADERS):
        return "ignore"
    if any(h in low for h in PREFERRED_HEADERS):
        return "preferred"
    if any(h in low for h in REQUIRED_HEADERS):
        return "required"
    return None


def split_sections(jd_text):
    """Return [(section, line), ...]. Lines before any header count as required."""
    section = "required"
    result = []
    for raw in jd_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _looks_like_header(line):
            kind = _header_kind(line)
            if kind:
                section = kind
                continue
        result.append((section, line))
    return result


# ------------------------------------------------------------------
# 2. Finding skills (with their position in the text)
# ------------------------------------------------------------------
_ALIAS_PATTERNS = {
    skill: [
        re.compile(alias_pattern(alias), re.IGNORECASE)
        for alias in aliases
    ]
    for skill, aliases in SKILL_DICTIONARY.items()
}


def extract_skill_spans(text):
    """
    Return [(start, end, skill)] sorted by position.

    A match that sits inside a longer match is dropped, so "React Query" does
    not also count as "React", and "Next.js" does not also count as "JavaScript".
    """
    spans = []
    for skill, patterns in _ALIAS_PATTERNS.items():
        for pattern in patterns:
            for m in pattern.finditer(text):
                spans.append((m.start(), m.end(), skill))

    kept = []
    for a in spans:
        inside_longer = any(
            b is not a
            and b[0] <= a[0] and a[1] <= b[1]
            and (b[1] - b[0]) > (a[1] - a[0])
            for b in spans
        )
        if not inside_longer:
            kept.append(a)

    return sorted(set(kept))


def _skills_in(text):
    ordered = []
    for _, _, skill in extract_skill_spans(text):
        if skill not in ordered:
            ordered.append(skill)
    return ordered


# ------------------------------------------------------------------
# 3. "X or Y" groups
# ------------------------------------------------------------------
_CONNECTOR = re.compile(r"\s*(?:,\s*or|,|/|\bor\b)\s*", re.IGNORECASE)
_OR_SIMILAR = re.compile(
    r"\s*,?\s*or\s+(?:a\s+|an\s+)?(?:similar|equivalent|comparable)",
    re.IGNORECASE,
)


def _find_or_groups(line, spans):
    """
    Find alternatives such as 'Redux Toolkit or React Query' or
    'Tailwind CSS, Material UI, or a similar styling approach'.
    Returns a list of skill lists. A comma-only list ('Jest, RTL, and Cypress')
    is NOT a group, because every item is required.
    """
    groups = []
    i = 0
    while i < len(spans):
        chain = [spans[i]]
        has_or = False
        j = i + 1
        while j < len(spans):
            between = line[chain[-1][1]:spans[j][0]]
            if _CONNECTOR.fullmatch(between):
                if re.search(r"\bor\b", between, re.IGNORECASE):
                    has_or = True
                chain.append(spans[j])
                j += 1
            else:
                break

        if _OR_SIMILAR.match(line[chain[-1][1]:]):
            has_or = True

        # "A, B or C" is ambiguous. If the last item is a known kind of tool,
        # leading items of a DIFFERENT known kind are separate requirements
        # ("Git, Maven or Gradle"); otherwise everything is an alternative
        # ("Power BI, Tableau, Looker Studio or Python").
        if len(chain) >= 3:
            last_family = SKILL_FAMILIES.get(chain[-1][2])
            if last_family:
                while (len(chain) > 2
                       and SKILL_FAMILIES.get(chain[0][2])
                       and SKILL_FAMILIES.get(chain[0][2]) != last_family):
                    chain = chain[1:]

        skills = []
        for _, _, s in chain:
            if s not in skills:
                skills.append(s)

        if has_or and len(skills) >= 2:
            groups.append(skills)

        i = j if j > i + 1 else i + 1
    return groups


# ------------------------------------------------------------------
# 4. Turning a job description into a list of requirements
# ------------------------------------------------------------------
_DEGREE_CLAUSE = re.compile(
    r"\b(?:degree|bachelor'?s?|master'?s?|b\.?\s?sc?\.?|m\.?\s?sc?\.?|bs|ms|"
    r"graduate|graduation|diploma)\b[^\n]*?\b(?:in|of)\b[^.\n]*",
    re.IGNORECASE,
)


def _strip_degree_clause(line):
    """'A degree in Statistics, Business or CS' names fields of study, not skills."""
    if re.search(r"\bexperience\b", line, re.IGNORECASE):
        return line
    return _DEGREE_CLAUSE.sub(" ", line)


def _collect(lines):
    singles, groups = [], []
    for line in lines:
        line = _strip_degree_clause(line)
        spans = [
            sp for sp in extract_skill_spans(line)
            if sp[2] not in EVIDENCE_ONLY_SKILLS
        ]
        line_groups = _find_or_groups(line, spans)
        grouped = {s for g in line_groups for s in g}
        for g in line_groups:
            if g not in groups:
                groups.append(g)
        for _, _, skill in spans:
            if skill not in grouped and skill not in singles:
                singles.append(skill)

    # A skill that is part of an "or" group somewhere is not also a must-have
    in_group = {s for g in groups for s in g}
    singles = [s for s in singles if s not in in_group]

    # A generic term is covered by its specific form ("Redux" by "Redux Toolkit")
    present = set(singles) | in_group
    singles = [
        s for s in singles
        if not (s in GENERIC_SKILLS
                and any(child in present for child in GENERIC_SKILLS[s]))
    ]
    return singles, groups


_YEARS_WITH_SKILL = re.compile(
    r"\d+\s*\+?\s*years?[^.\n]{0,40}?experience[^.\n]{0,20}?"
    r"\b(?:with|in|using)\s+([^.\n;]+)",
    re.IGNORECASE,
)


def _core_skills(jd_text):
    """Skills in the job title and in '2+ years of experience with X'."""
    core = set()
    first_line = next((l.strip() for l in jd_text.splitlines() if l.strip()), "")
    core.update(_skills_in(first_line))
    for m in _YEARS_WITH_SKILL.finditer(jd_text):
        core.update(_skills_in(m.group(1)))
    return core


def parse_jd_requirements(jd_text):
    """
    Returns a list of requirement items:
      {"label", "options", "tier", "weight", "core"}
    """
    sections = split_sections(jd_text)
    required_lines = [l for s, l in sections if s == "required"]
    preferred_lines = [l for s, l in sections if s == "preferred"]

    req_singles, req_groups = _collect(required_lines)
    pref_singles, pref_groups = _collect(preferred_lines)

    # Something listed as required AND preferred is simply required
    req_all = set(req_singles) | {s for g in req_groups for s in g}
    pref_singles = [s for s in pref_singles if s not in req_all]
    pref_groups = [g for g in pref_groups if not (set(g) & req_all)]

    core = _core_skills(jd_text)

    items = []

    def add(options, tier):
        base = REQUIRED_WEIGHT if tier == "required" else PREFERRED_WEIGHT
        is_core = tier == "required" and bool(set(options) & core)
        is_process = set(options) <= PROCESS_SKILLS
        weight = base * (CORE_MULTIPLIER if is_core else 1.0)
        if is_process:
            weight *= PROCESS_MULTIPLIER
        items.append({
            "label": " / ".join(options),
            "options": options,
            "tier": tier,
            "weight": weight,
            "core": is_core,
        })

    for s in req_singles:
        add([s], "required")
    for g in req_groups:
        add(g, "required")
    for s in pref_singles:
        add([s], "preferred")
    for g in pref_groups:
        add(g, "preferred")

    return items


# ------------------------------------------------------------------
# 5. How deep is the candidate's skill? ("React (basic)" is not React expert)
# ------------------------------------------------------------------
_WEAK_IN_BRACKETS = re.compile(
    r"\s*\([^)]*\b(?:basic|beginner|familiar|learning|exposure|limited)\b",
    re.IGNORECASE,
)
_WEAK_SENTENCE = re.compile(
    r"\b(?:recently started|started working|just started|currently learning|"
    r"learning project|to learn|beginner|exposure to|familiar with|"
    r"familiarity with|self-taught|"
    r"basic (?:knowledge|understanding|proficiency|skills?|level)|"
    r"eager to|keen to|interested in|aiming to|hope to|plan to|want to learn)\b",
    re.IGNORECASE,
)
# A skills line headed "Learning: Docker, Kafka" -> every skill on it is basic
_LEARNING_LINE = re.compile(
    r"^\W*(?:currently\s+)?(?:learning|exploring|studying|in progress|"
    r"familiar with|exposure to|basic knowledge of)\s*:",
    re.IGNORECASE,
)


def skill_depth(resume_text, skill):
    """'strong', 'limited' (mostly basic/learning mentions) or 'missing'."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", resume_text)
    mentions = weak = 0

    for sentence in sentences:
        spans = extract_skill_spans(sentence)
        mine = [sp for sp in spans if sp[2] == skill]
        if not mine:
            continue
        mentions += 1

        bracket_weak = any(
            _WEAK_IN_BRACKETS.match(sentence[sp[1]:]) for sp in mine
        )
        # Sentence-level wording only counts for sentences, not skill lists
        distinct = {sp[2] for sp in spans}
        sentence_weak = len(distinct) < 3 and bool(_WEAK_SENTENCE.search(sentence))
        learning_line = bool(_LEARNING_LINE.match(sentence))

        if bracket_weak or sentence_weak or learning_line:
            weak += 1

    if mentions == 0:
        return "missing"
    return "limited" if weak / mentions >= 0.5 else "strong"


# ------------------------------------------------------------------
# 6. Scoring a resume against the requirements
# ------------------------------------------------------------------
def _resume_skill_set(resume_text):
    skills = set(_skills_in(resume_text))
    # follow chains: Next.js -> React -> JavaScript
    changed = True
    while changed:
        changed = False
        for skill in list(skills):
            for implied in SKILL_IMPLIES.get(skill, []):
                if implied not in skills:
                    skills.add(implied)
                    changed = True
    return skills


def match_weighted_requirements(resume_text, jd_text):
    """
    Compare a resume with the requirements of a custom job description.
    The returned dict keeps the keys the rest of the app already uses
    (matched_keywords, missing_keywords, keyword_match_percentage, ...).
    """
    if not isinstance(resume_text, str):
        resume_text = ""

    items = parse_jd_requirements(jd_text)
    resume_skills = _resume_skill_set(resume_text)

    matched, missing = [], []
    pref_matched, pref_missing = [], []
    limited, equivalent, core_problems = [], {}, []
    earned = total = 0.0
    required_weight = missing_weight = 0.0
    required_found = limited_found = 0

    for item in items:
        credit, found, how = 0.0, None, None

        # 1. exact skill (or one option of an "or" group)
        for option in item["options"]:
            if option in resume_skills:
                depth = skill_depth(resume_text, option)
                # skills that are only implied (e.g. React from Next.js) are fine
                option_credit = LIMITED_CREDIT if depth == "limited" else 1.0
                if option_credit > credit:
                    credit, found = option_credit, option
                    how = "limited" if depth == "limited" else "exact"

        # 2. equivalent tool (Playwright for Cypress, ...)
        if credit < 1.0:
            for option in item["options"]:
                for alt in SKILL_EQUIVALENTS.get(option, []):
                    if alt in resume_skills and EQUIVALENT_CREDIT > credit:
                        credit, found, how = EQUIVALENT_CREDIT, alt, "equivalent"
                        equivalent[item["label"]] = alt

        total += item["weight"]
        earned += item["weight"] * credit

        if item["tier"] == "required":
            required_weight += item["weight"]
            if found:
                required_found += 1
                if how == "limited":
                    limited_found += 1
            else:
                missing_weight += item["weight"]
            if found:
                if found not in matched:
                    matched.append(found)
                if how == "limited" and found not in limited:
                    limited.append(found)
            else:
                missing.append(item["label"])
        else:
            entry = found if found else item["label"]
            target = pref_matched if found else pref_missing
            if entry not in target:
                target.append(entry)

        if item["core"] and credit < EQUIVALENT_CREDIT:
            core_problems.append(
                f"{item['label']} is the core skill for this role but the resume "
                + ("only shows basic / learning-level use" if found
                   else "does not show it")
            )

    pct = (earned / total * 100) if total else 0.0
    ratio = (earned / total) if total else 0.0

    required_count = sum(1 for i in items if i["tier"] == "required")
    target = max(
        TARGET_FLOOR,
        min(TARGET_CEILING, TARGET_BASE - TARGET_PER_ITEM * required_count),
    )
    adjusted_pct = min(100.0, pct / target) if total else 0.0

    return {
        "matched_keywords": matched,
        "missing_keywords": missing,
        "preferred_matched": pref_matched,
        "preferred_missing": pref_missing,
        "limited_skills": limited,
        "equivalent_matches": equivalent,
        "core_problems": core_problems,
        "keyword_match_ratio": round(ratio, 2),
        "keyword_match_percentage": round(pct, 2),
        "adjusted_match_percentage": round(adjusted_pct, 2),
        "coverage_target": round(target, 2),
        "required_count": required_count,
        "missing_weight_share": round(
            missing_weight / required_weight, 2) if required_weight else 0.0,
        "limited_share": round(
            limited_found / required_found, 2) if required_found else 0.0,
        "required_found": required_found,
    }
