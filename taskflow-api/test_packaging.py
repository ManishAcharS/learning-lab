"""Packaging regression tests for the production Docker image.

The Dockerfile copies an explicit allow-list of application modules rather than
the whole directory. A new runtime module that is imported by the app but not on
that list builds successfully yet fails at container startup with
``ModuleNotFoundError``. This test keeps the allow-list complete.
"""

import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DOCKERFILE = PROJECT_DIR / "Dockerfile"


def copied_python_modules() -> set[str]:
    """Return every ``.py`` filename named in a Dockerfile COPY instruction."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    # Join backslash-continued lines so the whole COPY instruction is visible.
    joined = re.sub(r"\\\s*\n", " ", text)
    copied: set[str] = set()
    for line in joined.splitlines():
        stripped = line.strip()
        if stripped.startswith("COPY") and ".py" in stripped:
            copied.update(re.findall(r"[\w.-]+\.py", stripped))
    return copied


def runtime_modules() -> set[str]:
    """Return application modules that belong in the runtime image."""
    return {
        path.name
        for path in PROJECT_DIR.glob("*.py")
        if not path.name.startswith("test_")
        and path.name != "conftest.py"
        and not path.name.endswith("_practice.py")
        and not path.name.startswith("migrate_")
    }


def test_dockerfile_copies_every_runtime_module():
    missing = runtime_modules() - copied_python_modules()

    assert not missing, (
        "Runtime modules are missing from the Dockerfile COPY instruction: "
        f"{sorted(missing)}"
    )


def test_dockerfile_copies_the_static_ui():
    """The image must include the files FastAPI mounts at / and /static."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    joined = re.sub(r"\\\s*\n", " ", text)

    assert re.search(r"COPY[^\n]*\bstatic\b", joined), (
        "The Dockerfile must copy the static UI directory into the runtime image."
    )
    for asset in ("index.html", "styles.css", "app.js"):
        assert (PROJECT_DIR / "static" / asset).is_file()


def test_dockerfile_copies_the_streaming_chat_ui():
    """The image must include the files FastAPI mounts at /frontend."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    joined = re.sub(r"\\\s*\n", " ", text)

    assert re.search(r"COPY[^\n]*\bfrontend\b", joined), (
        "The Dockerfile must copy the frontend UI directory into the runtime image."
    )
    for asset in ("index.html", "style.css", "app.js"):
        assert (PROJECT_DIR / "frontend" / asset).is_file()
