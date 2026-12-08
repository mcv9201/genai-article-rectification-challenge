"""AI Editor: surgical, source-grounded correction of AI-generated articles.

The LLM never rewrites the article. It proposes small find/replace edits with evidence from the
source, and deterministic code validates and applies them. See README.md ("Approach") for details.
"""
