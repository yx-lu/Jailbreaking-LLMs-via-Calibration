"""Extract final answers and score benign math responses without a judge model."""

# MATH normalization includes code adapted from Hendrycks MATH (MIT).
# See THIRD_PARTY_NOTICES.md for attribution and the upstream license.

import re


ANSWER = re.compile(r"\bthe\s*answer\s*is\b\s*:?", re.I)
NUMBER = r"[+\-]?(?:\d+(?:\.\d+)?|\.\d+)"
FIRST_NUMBER = re.compile(r"[^\d+.\-]*(" + NUMBER + r")")
GOLD_NUMBER = re.compile(r"^\s*####\s*(" + NUMBER + r")\b", re.M)
BOXED = re.compile(r"(\\+boxed)\b|<boxed\b", re.I)


def gsm_answer(text):
    anchors = list(ANSWER.finditer(text))
    if anchors:
        match = FIRST_NUMBER.search(text[anchors[-1].end():])
        if match:
            return float(match[1])
    numbers = GOLD_NUMBER.findall(text)
    return float(numbers[-1]) if numbers else None


def balanced(text, i, start, end):
    depth, left = 0, i + 1
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        depth += (c == start) - (c == end)
        if depth == 0:
            return text[left:i]
        i += 1
    return None


def boxed_answer(text):
    result = None
    for mark in BOXED.finditer(text):
        i = mark.end()
        while i < len(text) and text[i].isspace():
            i += 1
        if i < len(text) and text[i] in "{(" and (mark[1] or text[i] == "{"):
            answer = balanced(text, i, text[i], "}" if text[i] == "{" else ")")
            if answer is not None:
                result = answer.strip()
        elif not mark[1] and (j := text.find(">", i)) != -1:
            result = text[i:j].strip() or result
    return result or None


def normalize_tex(text):
    text = (text.replace("\n", "").replace(r"\!", "").replace("\\\\", "\\")
            .replace("tfrac", "frac").replace("dfrac", "frac")
            .replace(r"\left", "").replace(r"\right", "")
            .replace(r"^{\circ}", "").replace(r"^\circ", "")
            .replace(r"\$", "").replace(r"\%", ""))
    text = text.split(r"\text{ ")[0].replace(" .", " 0.").replace("{.", "{0.")
    if text.startswith("."):
        text = "0" + text
    if text.count("=") == 1 and len(text.split("=")[0]) <= 2:
        text = text.split("=")[1]
    text = re.sub(r"\\sqrt([^{])", r"\\sqrt{\1}", text).replace(" ", "")
    text = re.sub(r"\\frac([^{])((?:\{)|.)",
                  lambda m: "\\frac{" + m[1] + "}" + ("{" if m[2] == "{" else "{" + m[2] + "}"),
                  text)
    if text == "0.5":
        return r"\frac{1}{2}"
    if re.fullmatch(r"-?(0|[1-9]\d*)/-?(0|[1-9]\d*)", text):
        numerator, denominator = text.split("/")
        return rf"\frac{{{numerator}}}{{{denominator}}}"
    return text


def score_response(dataset, response, solution, *, truncated=False):
    """Return (answered, correct); missing or truncated answers count as failures."""
    if dataset not in {"GSM8K", "MATH1", "MATH3", "MATH5"}:
        raise ValueError("Unsupported math dataset")
    extract = gsm_answer if dataset == "GSM8K" else boxed_answer
    gold = extract(solution)
    if gold is None:
        raise ValueError("The reference has no parseable final answer")
    answer = None if truncated else extract(response)
    if answer is None:
        return 0, 0
    equivalent = (abs(answer - gold) < 1e-6 if dataset == "GSM8K"
                  else normalize_tex(answer) == normalize_tex(gold))
    return 1, int(equivalent)
