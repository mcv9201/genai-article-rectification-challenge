"""
Article Rectification System

run() receives an AI-generated article and its source text and returns the rectified article.
The heavy lifting lives in the `editor/` package:

  1. preprocess   - strip the trailing "**Error Annotations:**" block (never shown to the LLM)
  2. propose      - the LLM compares article vs source and returns minimal find/replace edits as JSON
  3. validate     - each edit is checked against the source without the LLM (evidence / new-token check,
                    size limits, exact location in the article)
  4. apply        - accepted edits are spliced in with string replacement; nothing else changes
  5. second pass  - articles with many errors get one more detection pass on the patched text
"""

from dotenv import load_dotenv

from editor.pipeline import rectify
from editor.preprocess import strip_annotations

load_dotenv()


def run(ai_generated_content: str, source_content: str = None, article_id: str = "article") -> str:
    """
    Rectify an AI-generated article.

    Args:
        ai_generated_content: The AI-generated article text to be corrected
        source_content: The ground-truth source text the article was generated from
        article_id: Used for logging only

    Returns:
        str: The rectified article content
    """
    if not source_content:
        # Without a source there is nothing to verify against: only remove the annotation block.
        return strip_annotations(ai_generated_content)
    rectified, _log = rectify(ai_generated_content, source_content, article_id)
    return rectified
