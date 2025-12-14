import re

def clean_latex(text: str) -> str:
    # Normalize line breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove purely visual spacing commands
    text = re.sub(r"\\[,;!]", " ", text)

    # Remove \left and \right (visual only)
    text = re.sub(r"\\left\s*", "", text)
    text = re.sub(r"\\right\s*", "", text)

    # Normalize equation environments to $$
    text = re.sub(
        r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}",
        r"$$\1$$",
        text,
        flags=re.S
    )

    # Collapse excessive whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

