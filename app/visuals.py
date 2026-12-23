"""HTML for CERTA's animated parts. Plain strings for st.markdown(..., unsafe_allow_html=True); the motion lives in
ui.css (classes cx-*) and is switched off there for devices that ask for reduced motion. Each string is one line:
Streamlit's markdown turns indented or blank-line-separated HTML into code blocks."""
from html import escape as esc

DASH = "—"


def lanes(bn, en, bn_label, en_label, result, play=True):
    """Two answer lanes (Bangla, English) that merge into an answer when both letters are present and the same,
    and split into "not sure" otherwise. bn, en: a letter or None (a reply that could not be read)."""
    agree = bool(bn) and bn == en
    kind = "agree" if agree else "split"

    def lane(cls, i, name, letter):
        return (f'<div class="cx-lane {cls}" style="--i:{i}"><span class="cx-tag">{esc(name)}</span>'
                f'<span class="cx-bar"></span><span class="cx-ans">{esc(letter or DASH)}</span></div>')
    return (f'<div class="cx-lanes {kind}{"" if play else " still"}" role="img" '
            f'aria-label="{esc(bn_label)} {esc(bn or DASH)}, {esc(en_label)} {esc(en or DASH)}: {esc(result)}">'
            + lane("bn", 0, bn_label, bn) + lane("en", 1, en_label, en)
            + f'<div class="cx-result">{esc(result)}</div></div>')


def steps(items):
    """Numbered step cards that appear one after the other. items: (title, sentence) pairs."""
    cards = "".join(f'<div class="cx-step" style="--i:{i}"><span class="cx-num">{i + 1}</span>'
                    f"<b>{esc(title)}</b><span>{esc(text)}</span></div>" for i, (title, text) in enumerate(items))
    return f'<div class="cx-steps">{cards}</div>'


def flip(front_html, back_html):
    """A card that turns over to show its back. Both faces are HTML the caller has already escaped."""
    return (f'<div class="cx-card"><div class="cx-face cx-front">{front_html}</div>'
            f'<div class="cx-face cx-back">{back_html}</div></div>')
