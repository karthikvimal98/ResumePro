"""Engineered prompts for resume section classification and entity extraction.

Prompt design notes:
- Hard-constrained output schema (JSON only, no prose) to minimize parsing failures.
- Few-shot examples for ambiguous cases (e.g. "Projects" vs "Experience").
- Explicit label list — prevents the model from inventing new labels.
- Low temperature (set in config) keeps outputs deterministic.
"""

from __future__ import annotations

from langchain_core.prompts import PromptTemplate

from resumepro.schema import SectionLabel

SECTION_LABELS_LIST = ", ".join(SectionLabel.all_labels())


SECTION_CLASSIFICATION_PROMPT = PromptTemplate(
    input_variables=["chunk_text", "labels"],
    template="""You are an expert resume parser. Classify the following resume chunk \
into EXACTLY ONE of these labels:

ALLOWED LABELS: {labels}

LABEL DEFINITIONS:
- header: Name, contact info, location, links (LinkedIn/GitHub) at the top of resume
- summary: Professional summary or objective paragraph
- education: Degrees, schools, GPA, graduation dates
- experience: Paid professional work, internships, full-time jobs at companies
- projects: Personal, academic, or open-source projects (NOT paid work)
- skills: Lists of programming languages, tools, frameworks, technologies
- certifications: Professional certifications (AWS, Azure, PMP, etc.)
- other: Awards, publications, hobbies, references, anything not above

DISAMBIGUATION RULES:
1. If a chunk lists a company name with employment dates and bullet points → experience
2. If a chunk describes a project name with a tech stack but no employer → projects
3. If a chunk is mostly a comma-separated list of technologies → skills
4. If unsure between summary and header → header wins if it contains contact info

OUTPUT FORMAT:
Return ONLY a single valid JSON object with these exact keys:
{{
  "label": "<one label from ALLOWED LABELS>",
  "confidence": <float between 0.0 and 1.0>,
  "reasoning": "<one short sentence>"
}}

Do not include markdown code fences. Do not include any text before or after the JSON.

RESUME CHUNK:
\"\"\"
{chunk_text}
\"\"\"

JSON:""",
)


ENTITY_EXTRACTION_PROMPT = PromptTemplate(
    input_variables=["chunk_text", "section_label"],
    template="""You are an expert resume entity extractor. The following chunk has been \
classified as section type: {section_label}

Extract ALL relevant entities from the chunk. Use these entity types:
- For 'experience': company, job_title, date_range, location
- For 'education': institution, degree, field_of_study, gpa, date_range
- For 'projects': project_name, tech_stack
- For 'skills': skill (one entity per distinct skill, group similar ones)
- For 'header': name, email, phone, location, linkedin, github
- For other sections: extract any obvious named entities

OUTPUT FORMAT:
Return ONLY a valid JSON array of entities. Each entity has:
{{
  "type": "<entity_type>",
  "value": "<extracted text exactly as it appears>"
}}

If there are no entities, return: []

Do not include markdown fences or any text outside the JSON array.

CHUNK:
\"\"\"
{chunk_text}
\"\"\"

JSON ARRAY:""",
)


def build_classification_prompt(chunk_text: str) -> str:
    """Render the classification prompt for a given chunk."""
    return SECTION_CLASSIFICATION_PROMPT.format(
        chunk_text=chunk_text,
        labels=SECTION_LABELS_LIST,
    )


def build_entity_prompt(chunk_text: str, section_label: str) -> str:
    """Render the entity extraction prompt."""
    return ENTITY_EXTRACTION_PROMPT.format(
        chunk_text=chunk_text,
        section_label=section_label,
    )
