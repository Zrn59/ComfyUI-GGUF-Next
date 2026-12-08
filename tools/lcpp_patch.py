# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Writes tools/lcpp.patch (image models for llama-quantize) from tools/lcpp.patch.in and the architecture table in
gguf_next/arch/lcpp.py, so that the patch knows every architecture tools/convert.py writes (PLAN.md M12).

    python tools/lcpp_patch.py           # write tools/lcpp.patch
    python tools/lcpp_patch.py --check   # exit status 1 if tools/lcpp.patch is not what the table gives

The template is the patch with the generated lines replaced by placeholders, each on a line of its own:
{{arch_enum}}, {{arch_names}}, {{arch_cases}}, {{generic_cases}}, {{keep_flux}}, {{keep_generic}}, {{arch_rules}}.
Every hunk header is recomputed from the lines, so the patch stays valid when the table grows. The "index" lines keep
the blob hashes of the patch as committed: git apply doesn't check them (only --3way uses them). The patch is written
with LF line endings, which git apply needs; a CRLF checkout of the template or the patch (Windows) reads the same.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "lcpp.patch.in")
PATCH = os.path.join(HERE, "lcpp.patch")

try:  # imported as part of the pack
    from ..gguf_next.arch import lcpp as registry
except ImportError:  # run as a script: the pack's folder on the path
    sys.path.insert(0, os.path.dirname(HERE))
    from gguf_next.arch import lcpp as registry

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def _quoted(names):
    return ", ".join(f'"{n}"' for n in names)


def _rows(spec):
    """A KEEP_LISTS entry as rows of names: a tuple of names is one row."""
    return spec if spec and isinstance(spec[0], tuple) else (spec,)


def _cases(suffixes):
    return [f"        case LLM_ARCH_{s}:" for s in suffixes]


def _rules_block(archs):
    """The per-architecture cases of img_tensor_allows_quantization: architectures with the same rules share a case
    group, in the order their first one appears; the generic ones are left to the default branch."""
    groups = []
    for _, suffix, rules in archs:
        if rules == registry.GENERIC:
            continue
        for group in groups:
            if group[1] == rules:
                group[0].append(suffix)
                break
        else:
            groups.append(([suffix], rules))
    lines = []
    for suffixes, rules in groups:
        lines += _cases(suffixes)
        if isinstance(rules, str):  # a list the patch defines once
            lines.append(f"            keep = {rules};")
        elif rules.exact:
            lines.append(f"            keep  = {{ {_quoted(rules.keep)} }};")
            lines.append(f"            exact = {{ {_quoted(rules.exact)} }};")
        else:
            lines.append(f"            keep = {{ {_quoted(rules.keep)} }};")
        lines.append("            break;")
    return lines


def blocks(reg=registry):
    """{placeholder: the lines it stands for, without the leading '+'}."""
    archs = reg.ARCHS
    width = max(len(f"LLM_ARCH_{s},") for _, s, _ in archs) + 1
    return {
        "arch_enum": [f"    LLM_ARCH_{s}," for _, s, _ in archs],
        "arch_names": [f"    {{ {f'LLM_ARCH_{s},':<{width}}\"{a}\" }}," for a, s, _ in archs],
        "arch_cases": _cases(s for _, s, _ in archs),
        "generic_cases": _cases(s for _, s, r in archs if r == reg.GENERIC),
        "keep_flux": [f"        {_quoted(row)}," for row in _rows(reg.KEEP_LISTS["keep_flux"])],
        "keep_generic": [f"        {_quoted(row)}," for row in _rows(reg.KEEP_LISTS["keep_generic"])],
        "arch_rules": _rules_block(archs),
    }


def _fix_hunk_headers(lines):
    """Recompute every hunk's counts and new start line from its lines (git's format: ",1" counts left out)."""
    out, delta = [], 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            delta = 0
        m = HUNK.match(line)
        if not m:
            out.append(line)
            i += 1
            continue
        old_start, tail = int(m.group(1)), m.group(5)
        j, old, new = i + 1, 0, 0
        while j < len(lines) and not lines[j].startswith(("@@ ", "diff --git ")):
            kind = lines[j][:1]
            if kind in (" ", ""):
                old, new = old + 1, new + 1
            elif kind == "-":
                old += 1
            elif kind == "+":
                new += 1
            j += 1  # "\ No newline at end of file" counts for neither
        new_start = old_start + delta
        delta += new - old
        span = lambda start, n: f"{start}" if n == 1 else f"{start},{n}"  # noqa: E731
        out.append(f"@@ -{span(old_start, old)} +{span(new_start, new)} @@{tail}")
        out.extend(lines[i + 1:j])
        i = j
    return out


def render(template_text, reg=registry):
    """The patch for this template and registry, with LF line endings."""
    template_text = template_text.replace("\r\n", "\n")
    generated = blocks(reg)
    final_newline = template_text.endswith("\n")
    lines = []
    for line in (template_text[:-1] if final_newline else template_text).split("\n"):
        m = re.fullmatch(r"\{\{(\w+)\}\}", line)
        if m:
            lines += ["+" + g for g in generated[m.group(1)]]
        else:
            lines.append(line)
    return "\n".join(_fix_hunk_headers(lines)) + ("\n" if final_newline else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only compare with tools/lcpp.patch")
    args = ap.parse_args(argv)
    with open(TEMPLATE, encoding="utf-8", newline="") as f:
        patch = render(f.read())
    if args.check:
        with open(PATCH, encoding="utf-8", newline="") as f:
            same = f.read().replace("\r\n", "\n") == patch
        print("tools/lcpp.patch is up to date" if same else "tools/lcpp.patch differs: run python tools/lcpp_patch.py")
        return 0 if same else 1
    with open(PATCH, "w", encoding="utf-8", newline="") as f:
        f.write(patch)
    print(f"wrote {PATCH} ({len(registry.ARCHS)} architectures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
