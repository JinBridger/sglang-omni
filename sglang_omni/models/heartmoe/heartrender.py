# SPDX-License-Identifier: Apache-2.0
"""Template 13 score-to-audio input for the HeartRender variant."""

RENDER_PROMPT_TEMPLATE = (
    "<|im_start|>system\n"
    "用户给出风格描述和一份多轨 ABC 乐谱。乐谱写明了速度、调、段落、和弦、人声旋律和歌词、各乐器的声部和鼓，"
    "谱头还标了每条轨的左右位置和宽窄。"
    "请照谱演奏：旋律、歌词、和声、各乐器声部和鼓都按乐谱；音色、演唱方式和整体听感按风格描述。"
    "直接输出音频，不生成或改写乐谱。<|im_end|>\n"
    "<|im_start|>user\n"
    "Task: Generate music audio using the supplied multi-track ABC score "
    "(vocal melody with lyrics, chords, instrument tracks and drums).\n"
    "{style_prompt}"
    "<|im_end|>\n<|im_start|>assistant\n"
)


def normalize_mabc(mabc: str) -> str:
    """Accept agent or renderer line order and preserve lyrics inside each section."""
    lines = [line.strip() for line in mabc.splitlines() if line.strip()]
    key_index = next((i for i, line in enumerate(lines) if line.startswith("K:")), None)
    if "<|" in mabc:
        raise ValueError("mabc contains a reserved token marker")
    elif not lines or lines[0] != "X:1":
        raise ValueError("mabc must start with X:1")
    elif key_index is None or not lines[key_index][2:].strip():
        raise ValueError("mabc requires a key (K:)")
    else:
        header = lines[: key_index + 1]
    declared = [line.split()[1] for line in header if line.startswith("%%trk ")]
    tracks = [name for name in declared if name != "Vocal"]
    if len(set(declared)) != len(declared):
        raise ValueError("mabc has duplicate track names")
    else:
        # Template 13 orders instrument lines by their header declarations, not bass first.
        order = ["%%lyrics", "%%drums", *(f"%%{name}" for name in tracks), "V:"]
    output = header.copy()
    section: dict[str, list[str]] = {}
    body = iter(lines[key_index + 1 :])
    for line in body:
        part, _, content = line.partition(" ")
        if line.startswith("% "):
            for name in order:
                output.extend(section.get(name, ()))
            section.clear()
            output.append(line)
        elif not section and not output[-1].startswith("% "):
            raise ValueError("mabc requires a % section label before the score")
        elif part not in order or not content.strip():
            raise ValueError("mabc has an invalid or undeclared part")
        elif part == "V:":
            notes = next(body, "")
            if content != "Vocal" or not notes.endswith("|") or notes.startswith("%"):
                raise ValueError("mabc requires a note line after V: Vocal")
            else:
                section.setdefault(part, []).extend([line, notes])
        else:
            section.setdefault(part, []).append(line)
    for part in order:
        output.extend(section.get(part, ()))
    if not section.keys() - {"%%lyrics"} or not output[-1].endswith("|"):
        raise ValueError("mabc requires a score ending in a bar line")
    else:
        return "\n".join(output) + "\n"
