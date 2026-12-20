"""Input validation, safe file decoding, and prompt-injection hygiene."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ValidationOutcome:
    """Result of validating user-submitted source code."""

    valid: bool
    cleaned_code: str
    errors: list[str]
    warnings: list[str]


def validate_code_input(
    code: str | None,
    max_chars: int = 20000,
    max_lines: int = 600,
) -> ValidationOutcome:
    """Validate pasted or uploaded code without executing it."""
    errors: list[str] = []
    warnings: list[str] = []

    if code is None:
        return ValidationOutcome(False, "", ["Please enter or upload source code to analyze."], [])

    # Normalize line endings cleanly
    cleaned = code.replace("\r\n", "\n").replace("\r", "\n")

    if "\x00" in cleaned:
        return ValidationOutcome(
            False,
            "",
            ["Binary or null-byte content detected. Please upload a plain-text source code file."],
            [],
        )

    if not cleaned.strip():
        return ValidationOutcome(False, "", ["Code input is empty. Paste a snippet first."], [])

    if len(cleaned) > max_chars:
        errors.append(
            f"Input length ({len(cleaned):,} chars) exceeds the configured limit "
            f"({max_chars:,} chars). Please analyze a smaller file or function."
        )

    lines = cleaned.split("\n")
    if len(lines) > max_lines:
        errors.append(
            f"Input has {len(lines):,} lines, exceeding the configured limit ({max_lines:,} lines)."
        )

    if len(cleaned.strip()) < 15:
        warnings.append(
            "Very short snippet (< 15 chars): language detection and semantic matching "
            "may have lower confidence."
        )

    if len(cleaned) > 1800:
        warnings.append(
            "Longer snippet detected: UniXcoder processes up to 512 tokens; if exceeded, "
            "DL analysis will truncate the tail and display a truncation notice."
        )

    return ValidationOutcome(len(errors) == 0, cleaned, errors, warnings)


def decode_uploaded_file(raw_bytes: bytes, filename: str, max_bytes: int = 200_000) -> tuple[str, str | None]:
    """Safely decode an uploaded source file to UTF-8 text."""
    if not raw_bytes:
        return "", f"File '{filename}' is empty."
    if len(raw_bytes) > max_bytes:
        return "", f"File '{filename}' ({len(raw_bytes):,} bytes) exceeds the {max_bytes:,}-byte limit."
    if b"\x00" in raw_bytes:
        return "", f"File '{filename}' appears to be binary, not plain-text source code."
    try:
        return raw_bytes.decode("utf-8"), None
    except UnicodeDecodeError:
        try:
            return raw_bytes.decode("latin-1"), None
        except UnicodeDecodeError:
            return "", f"Could not decode '{filename}' as text."


def wrap_untrusted_code(code: str, tag: str = "user_code") -> str:
    """Wrap user code in explicit delimiters to mitigate prompt injection."""
    safe_code = code.replace(f"</{tag}>", f"<\\/{tag}>")
    return f"<{tag}>\n{safe_code}\n</{tag}>"


def validate_natural_language_prompt(prompt: str | None, max_chars: int = 2000) -> ValidationOutcome:
    """Validate natural-language prompts for code generation or chat."""
    if prompt is None or not prompt.strip():
        return ValidationOutcome(False, "", ["Please enter a prompt or question."], [])
    cleaned = prompt.strip()
    if len(cleaned) > max_chars:
        return ValidationOutcome(
            False,
            "",
            [f"Prompt ({len(cleaned):,} chars) exceeds maximum length ({max_chars:,} chars)."],
            [],
        )
    if len(cleaned) < 4:
        return ValidationOutcome(False, "", ["Prompt is too short. Add a bit more detail."], [])
    return ValidationOutcome(True, cleaned, [], [])
