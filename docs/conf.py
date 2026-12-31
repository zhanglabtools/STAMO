import json
from pathlib import Path
from shutil import copyfile

project = "STAMO"
author = "Xiang Zhou"
release = "1.0.0"
extensions = ["myst_nb"]
smartquotes = False
myst_enable_extensions = ["linkify"]
nb_execution_mode = "off"
html_theme = "sphinx_rtd_theme"
html_title = "STAMO"
html_theme_options = {"navigation_depth": 4}
html_show_sourcelink = False
exclude_patterns = ["_build", "**/.ipynb_checkpoints"]

# Stage tracked sources for Sphinx without changing the original notebooks.
docs = Path(__file__).resolve().parent
root = docs.parent
generated = docs / "tutorials"
generated.mkdir(exist_ok=True)
for notebook in sorted((root / "Tutorials").glob("Tutorial*.ipynb")):
    data = json.loads(notebook.read_text(encoding="utf-8"))
    # Normalize heading levels only in the generated documentation.
    for cell in data["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        body = "".join(cell["source"]).replace("ablility", "ability")
        title = body.lstrip("# ")
        if title.startswith("Tutorial "):
            body = "# " + title
        elif title.startswith(("This tutorial ", "Cross-species comparison between", "(Estimated time")):
            body = title
        elif body.startswith("#### "):
            body = body[1:]
        elif notebook.stem.startswith("Tutorial7_") and body.startswith("### "):
            body = body[1:]
        cell["source"] = body
    (generated / notebook.name).write_text(json.dumps(data), encoding="utf-8")
copyfile(root / "STAMO.png", docs / "overview.png")

