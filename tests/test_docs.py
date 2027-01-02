"""``docs/WHERE_IS_IT.md``: each file and each name that it gives for this package must exist."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "hijax_bluesky"


def test_the_names_of_the_map_exist():
    text = (ROOT / "docs" / "WHERE_IS_IT.md").read_text()
    wrong, files, names = [], set(), 0
    for line in text.split("## BlueSky Gym")[1].split("## Not here")[0].splitlines():
        if not line.startswith("| ") or line.startswith("| Original") or line.startswith("| What"):
            continue
        source = None
        for word in re.findall(r"`([^`]+)`", line.strip("| ").split(" | ", 1)[1]):
            if word.endswith(".py"):
                source = SRC / word
                files.add(word)
                if not source.is_file():
                    wrong.append(word)
            elif source is not None and source.is_file():
                names += 1
                if not re.search(rf"^\s*(def|class) {word}\b|^{word} = ", source.read_text(), re.M):
                    wrong.append(f"{source.name}: {word}")
    assert not wrong
    assert len(files) >= 30 and names >= 60                    # the page was read
    for script in re.findall(r"`(scripts/\w+\.py)`", text):
        assert (ROOT / script).is_file(), script
