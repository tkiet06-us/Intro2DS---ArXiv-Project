"""Unit tests cho src/m2_parsing/tree/."""

from src.m2_parsing.tree.blocks import _normalize_display_math
from src.m2_parsing.tree.builder import build_tree as _parse_tree
from src.m2_parsing.tree.builder import parse_version_dir, to_nested
from src.schemas import Kind


def _build(latex: str) -> dict:
    """Adapter: ``build_tree`` trả list[ParsedNode]; test cũ duyệt dạng cây lồng nhau."""
    return to_nested(_parse_tree(latex, 1))


# Cây trả về dạng dict lồng nhau, nên cần hàm duyệt cây thay cho list node cũ.
def _walk(node):
    yield node
    for child in node["children"]:
        yield from _walk(child)
 
 
def _outline(node, depth=0):
    """Làm phẳng cây thành list (độ sâu, id, kind, content) theo thứ tự tiền thứ tự."""
    out = [(depth, node["id"], node["kind"], node["content"])]
    for child in node["children"]:
        out.extend(_outline(child, depth + 1))
    return out
 

def _sentences(node):
    return [n["content"] for n in _walk(node) if n["kind"] == Kind.SENTENCE]
 

def _headings(node):
    return [n["content"] for n in _walk(node) if n["kind"] == Kind.HEADING]
 
 
def test_normalize_display_math():
    assert _normalize_display_math("E = mc^2") == r"\begin{equation} E = mc^2 \end{equation}"
    assert _normalize_display_math("  a + b = c  ") == r"\begin{equation} a + b = c \end{equation}"
 
 
def test_display_math_conversion():
    tex = r"""\begin{document}
$$x^2 + y^2 = z^2$$
\[a = b\]
\end{document}"""
    tree = _build(tex)
    formulas = [n for n in _walk(tree) if n["kind"] == Kind.FORMULA]
    assert len(formulas) == 2
    assert formulas[0]["content"] == r"\begin{equation} x^2 + y^2 = z^2 \end{equation}"
    assert formulas[1]["content"] == r"\begin{equation} a = b \end{equation}"
 
 
def test_auto_close_missing_end():
    tex = r"""\begin{document}
\section{First}
\begin{figure}[ht]
\caption{My figure}
\section{Second}
Some text.
\end{document}"""
    tree = _build(tex)
    figures = [n for n in _walk(tree) if n["kind"] == Kind.FIGURE]
    assert len(figures) == 1
    assert figures[0]["content"].endswith(r"\end{figure}")
    # Hình thiếu \end phải dừng tại heading kế tiếp, không nuốt "Second" và câu sau nó
    assert _headings(tree) == ["First", "Second"]
    assert _sentences(tree) == ["Some text."]
 
 
# Ví dụ hoàn chỉnh ở mục 8 của latex_spec.md: đầu vào 8.1 -> cây 8.2.
SPEC_TEX = r"""\documentclass[11pt]{article}
\usepackage{amsmath,graphicx}
 
\begin{document}
 
\begin{abstract}
Graph coloring is a fundamental problem in computer science. We present a linear-time heuristic bound.
\end{abstract}
 
\section{Introduction}
Graph coloring has been studied extensively~\cite{brooks1941colouring}. Let $G=(V, E)$ be a connected graph.
\begin{itemize}
    \item Planar graphs are 4-colorable.
    \item Bipartite graphs are 2-colorable.
\end{itemize}
 
\subsection{Brooks' Bound}
The chromatic number satisfies the following upper bound:
\begin{equation}
\chi(G) \leq \Delta(G) + 1 \label{eq:brooks}
\end{equation}
where $\Delta(G)$ denotes the maximum degree.
 
\begin{figure}[ht]
\caption{Visualization of 4-coloring on a planar triangulation.}
\label{fig:planar_graph}
\end{figure}
 
\section*{Acknowledgments}
This research was supported by the VNU-HCM Research Grant.
 
\begin{thebibliography}{99}
\bibitem{brooks1941colouring}
R.~L. Brooks, \emph{On colouring the nodes of a network}, Math. Proc. Cambridge, 1941.
\end{thebibliography}
 
\appendix
\section{Omitted Proofs}
The detailed proof of correctness follows by induction on $|V|$.
 
\end{document}
"""
 
SPEC_OUTLINE = [
    (0, "root1", "document", "Version 1 root"),
    (1, "v1-h1", "heading", "Abstract"),
    (2, "v1-s1", "sentence", "Graph coloring is a fundamental problem in computer science."),
    (2, "v1-s2", "sentence", "We present a linear-time heuristic bound."),
    (1, "v1-h2", "heading", "Introduction"),
    (2, "v1-s3", "sentence", "Graph coloring has been studied extensively \\cite{brooks1941colouring}."),
    (2, "v1-s4", "sentence", "Let $G=(V, E)$ be a connected graph."),
    (2, "v1-list1", "itemize", ""),
    (3, "v1-it1", "item", ""),
    (4, "v1-s5", "sentence", "Planar graphs are 4-colorable."),
    (3, "v1-it2", "item", ""),
    (4, "v1-s6", "sentence", "Bipartite graphs are 2-colorable."),
    (2, "v1-h3", "heading", "Brooks' Bound"),
    (3, "v1-s7", "sentence", "The chromatic number satisfies the following upper bound:"),
    (
        3,
        "v1-f1",
        "formula",
        "\\begin{equation}\n\\chi(G) \\leq \\Delta(G) + 1 \\label{eq:brooks}\n\\end{equation}",
    ),
    (3, "v1-s8", "sentence", "where $\\Delta(G)$ denotes the maximum degree."),
    (
        3,
        "v1-fig1",
        "figure",
        (
            "\\begin{figure}[ht]\n\\caption{Visualization of 4-coloring on a planar triangulation.}\n"
            "\\label{fig:planar_graph}\n\\end{figure}"
        ),
    ),
    (1, "v1-h4", "heading", "Acknowledgments"),
    (2, "v1-s9", "sentence", "This research was supported by the VNU-HCM Research Grant."),
    (1, "v1-h5", "heading", "Omitted Proofs"),
    (2, "v1-s10", "sentence", "The detailed proof of correctness follows by induction on $|V|$."),
]


def test_spec_full_example():
    assert _outline(_build(SPEC_TEX)) == SPEC_OUTLINE


# Mục 4.1: level động.
def test_dynamic_levels():
    tex = r"""\begin{document}
\chapter{C}
\section{S}
\subsection{T}
Deep text.
\section{S2}
\end{document}"""
    tree = _build(tex)
    assert [(d, c) for d, _, k, c in _outline(tree) if k == "heading"] == [
        (1, "C"), (2, "S"), (3, "T"), (2, "S2"),
    ]
 
    # Nhảy cấp section -> subsubsection: không sinh nút rỗng trung gian.
    tex = r"\begin{document}\section{A}\subsubsection{B}Text here.\end{document}"
    tree = _build(tex)
    assert [(d, c) for d, _, k, c in _outline(tree) if k == "heading"] == [(1, "A"), (2, "B")]
 
 
# Mục 4.2: văn bản trước heading đầu tiên và bài không có heading gắn vào root.
def test_text_without_heading_attaches_to_root():
    tree = _build(r"\begin{document}Intro text. More text.\end{document}")
    assert [c["kind"] for c in tree["children"]] == ["sentence", "sentence"]
 
 
# Mục 4.3.
def test_heading_title_cleanup():
    tex = (
        r"\begin{document}"
        r"\section{A \textbf{bold} \label{sec:a} and $\Delta$-Coloring}"
        r"\section{\texorpdfstring{$\alpha$ test}{Alpha test}}"
        r"\end{document}"
    )
    assert _headings(_build(tex)) == ["A bold and $\\Delta$-Coloring", "Alpha test"]
 
 
# Mục 5.1: không tách sai ở viết tắt, số thập phân, URL, toán nội dòng, tên viết tắt.
def test_sentence_splitting_protects_entities():
    tex = (
        r"\begin{document}"
        r"Smith et al. showed the bound. The value is 3.14 and .05 here. "
        r"See Fig. 2 for details, i.e. the plot. Visit \url{http://a.b/c.d} now. "
        r"Let $x = 1. 5$ hold. J. D. Watson wrote it."
        r"\end{document}"
    )
    assert _sentences(_build(tex)) == [
        "Smith et al. showed the bound.",
        "The value is 3.14 and .05 here.",
        "See Fig. 2 for details, i.e. the plot.",
        r"Visit \url{http://a.b/c.d} now.",
        "Let $x = 1. 5$ hold.",
        "J. D. Watson wrote it.",
    ]
 
 
# Mục 5.2: công thức giữa câu -> chuỗi 3 nút sentence, formula, sentence.
def test_formula_splits_sentence():
    tex = r"""\begin{document}
Friction is defined by
\begin{equation}
f = \mu N
\end{equation}
where $\mu$ is the coefficient.
\end{document}"""
    tree = _build(tex)
    assert [c["kind"] for c in tree["children"]] == ["sentence", "formula", "sentence"]
 
 
# Mục 5.2, 5.3: align giữ nguyên raw, bảng là figure, toán nội dòng không thành formula.
def test_block_environments_kinds():
    tex = r"""\begin{document}
\begin{align}
a &= b \label{eq:1}
\end{align}
\begin{table}[t]
\begin{tabular}{ll} a & b \end{tabular}
\caption{T}
\end{table}
Inline $x^2$ stays.
\end{document}"""
    tree = _build(tex)
    kinds = [c["kind"] for c in tree["children"]]
    assert kinds == ["formula", "figure", "sentence"]  # tabular nằm trong table, không tách riêng
    assert tree["children"][0]["content"] == "\\begin{align}\na &= b \\label{eq:1}\n\\end{align}"
    assert tree["children"][2]["content"] == "Inline $x^2$ stays."


def test_rotated_and_long_floats_stay_single_figure_blocks():
    """PR #22: sidewaysfigure/sidewaystable/longtable phải như figure/table."""
    tex = r"""\begin{document}
\begin{sidewaysfigure} Rotated figure. \end{sidewaysfigure}
\begin{sidewaystable} Wide table. \end{sidewaystable}
\begin{longtable}{ll} a & b \end{longtable}
\end{document}"""
    tree = _build(tex)

    assert [child["kind"] for child in tree["children"]] == ["figure", "figure", "figure"]
    assert "Rotated figure." in tree["children"][0]["content"]
    assert "Wide table." in tree["children"][1]["content"]
    assert "a & b" in tree["children"][2]["content"]


# Mục 5.4: danh sách lồng nhau.
def test_nested_lists():
    tex = r"""\begin{document}
\section{S}
\begin{itemize}
\item Outer one.
\item Outer two.
  \begin{enumerate}
  \item Inner a.
  \end{enumerate}
\end{itemize}
\end{document}"""
    got = [(d, k, c) for d, _, k, c in _outline(_build(tex))][2:]
    assert got == [
        (2, "itemize", ""),
        (3, "item", ""),
        (4, "sentence", "Outer one."),
        (3, "item", ""),
        (4, "sentence", "Outer two."),
        (4, "itemize", ""),
        (5, "item", ""),
        (6, "sentence", "Inner a."),
    ]
 
 
# Mục 6.1, 6.2, 6.3: bỏ References, giữ Ack và Appendix.
def test_references_removed_ack_and_appendix_kept():
    tex = r"""\begin{document}
\section{Intro}
Hello world.
\section*{Acknowledgments}
Thanks.
\section*{References}
\begin{thebibliography}{9}
\bibitem{a} A. Author, Title.
\end{thebibliography}
\appendix
\section{Proof}
Done.
\end{document}"""
    tree = _build(tex)
    assert _headings(tree) == ["Intro", "Acknowledgments", "Proof"]
    assert _sentences(tree) == ["Hello world.", "Thanks.", "Done."]
 
 
# Mục 6.1: References dạng heading thường, phạm vi kết thúc ở heading cùng cấp.
def test_references_heading_scope_ends_at_next_heading():
    tex = r"""\begin{document}
\section{Intro}
Hello.
\section{References}
Some entry text. Another entry.
\subsection{Part of refs}
Nested entry.
\section{Appendix A}
Proof.
\bibliography{refs}
\end{document}"""
    tree = _build(tex)
    assert _headings(tree) == ["Intro", "Appendix A"]
    assert _sentences(tree) == ["Hello.", "Proof."]
 
 
# Mục 6.3: phụ lục đứng sau References vẫn được giữ (\appendix kết thúc phạm vi References).
def test_appendix_after_references_heading():
    tex = r"""\begin{document}
\section{Intro}
Hello.
\section{References}
Entry one.
\appendix
Appendix intro.
\section{Extra}
Details.
\end{document}"""
    tree = _build(tex)
    assert _headings(tree) == ["Intro", "Extra"]
    assert _sentences(tree) == ["Hello.", "Appendix intro.", "Details."]
 
 
# Mục 6.4: abstract và môi trường acknowledgments (revtex) thành heading con của root.
def test_abstract_and_acknowledgments_environments():
    tex = r"""\begin{document}
\begin{abstract}
We prove it.
\end{abstract}
\section{Intro}
Body.
\begin{acknowledgments}
We thank everyone.
\end{acknowledgments}
\end{document}"""
    tree = _build(tex)
    assert [(c["kind"], c["content"]) for c in tree["children"]] == [
        ("heading", "Abstract"),
        ("heading", "Intro"),
        ("heading", "Acknowledgments"),
    ]
 
 
# Mục 6.5: comment bị bỏ, `\%` không phải comment.
def test_comments_removed():
    tex = (
        "\\begin{document}\nReal sentence. % Hidden \\section{Nope}\n"
        "Next one. Gain was 50\\% higher.\n\\end{document}"
    )
    tree = _build(tex)
    assert _headings(tree) == []
    assert _sentences(tree) == ["Real sentence.", "Next one.", "Gain was 50\\% higher."]
 
 
# Mục 6.6: môi trường định lý trong suốt, nội dung gắn vào section hiện tại.
def test_transparent_environments():
    tex = r"""\begin{document}
\section{S}
\begin{theorem}[Brooks]
Every graph is colorable.
\end{theorem}
\end{document}"""
    tree = _build(tex)
    section = tree["children"][0]
    assert [c["content"] for c in section["children"]] == ["Every graph is colorable."]
 
 
# Mục 7.1 và 7.5.
def test_empty_input_and_empty_section():
    tree = _build("")
    assert tree == {"id": "root1", "kind": "document", "content": "Version 1 root", "children": []}
 
    tree = _build(r"\begin{document}\section{Empty}\end{document}")
    assert tree["children"][0]["content"] == "Empty"
    assert tree["children"][0]["children"] == []


# --- Cải tiến M2: title, macro tùy biến, sentence cleanup ---


def test_title_from_latex_fills_document_root():
    tex = (
        r"\documentclass{article}\title{ViTOC: A Captioner}"
        r"\begin{document}Body text.\end{document}"
    )
    assert _build(tex)["content"] == "ViTOC: A Captioner"


def test_parse_version_dir_uses_title_hint_for_root_selection(tmp_path):
    (tmp_path / "draft_a.tex").write_text(
        "\\documentclass{article}\n\\title{Wrong Paper}\n\\begin{document}\nWRONG_MARKER.\n\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "document_b.tex").write_text(
        "\\documentclass{article}\n\\title{The Right Paper}\n\\begin{document}\nRIGHT_MARKER.\n\\end{document}\n",
        encoding="utf-8",
    )
    tree = to_nested(parse_version_dir(tmp_path, 1, title="The Right Paper"))
    assert tree["content"] == "The Right Paper"
    assert any("RIGHT_MARKER" in node["content"] for node in _walk(tree))


def test_explicit_title_argument_overrides_latex_title():
    tex = r"\documentclass{article}\title{Old Title}\begin{document}Body.\end{document}"
    assert to_nested(_parse_tree(tex, 1, title="New Title"))["content"] == "New Title"


def test_heading_text_command_keeps_hyphen():
    tex = r"\begin{document}\section{non-\text{Hermitant} matrices}\end{document}"
    assert _headings(_build(tex)) == ["non-Hermitant matrices"]


def test_safe_custom_macro_heading_and_identity_wrapper():
    tex = r"""\documentclass{article}
\newcommand{\RC}[1]{\ifEDITINGFLAG\textcolor{rblue}{#1}\else #1\fi}
\newcommand{\newparagraph}[1]{\vspace{0.4em}\noindent\textbf{#1}\quad}
\begin{document}
\section{\RC{Main results}}
\newparagraph{BRDF estimation.}
Text follows.
\end{document}"""
    assert _headings(_build(tex)) == ["Main results", "BRDF estimation."]


def test_safe_custom_macro_section_wrapper_becomes_heading():
    """Macro dạng ``\\newcommand{\\x}[1]{\\section{#1}}`` phải expand thành heading, không crash."""
    tex = r"""\documentclass{article}
\newcommand{\mysec}[1]{\section{#1}}
\begin{document}
\mysec{Introduction}
Text follows.
\end{document}"""
    assert _headings(_build(tex)) == ["Introduction"]


def test_inline_wrapper_macro_not_promoted_to_heading():
    tex = r"""\documentclass{article}
\newcommand{\blue}[1]{\textcolor{blue}{#1}}
\newcommand{\newparagraph}[1]{\vspace{0.4em}\noindent\textbf{#1}\quad}
\begin{document}
\section{Results}
\blue{1.49$\times$} speedup follows.
\newparagraph{Details.}
\end{document}"""
    tree = _build(tex)
    assert _headings(tree) == ["Results", "Details."]
    assert any("1.49$\\times$ speedup follows." in s for s in _sentences(tree))


def test_empty_heading_command_dropped():
    tex = r"""\begin{document}
\section*{}
\section{Introduction}
Text follows.
\end{document}"""
    tree = _build(tex)
    assert _headings(tree) == ["Introduction"]
    assert _sentences(tree) == ["Text follows."]


def test_textcolor_heading_unwrapped():
    tex = r"\begin{document}\section{\textcolor{black}{BiasJailbreak} Approach}\end{document}"
    assert _headings(_build(tex)) == ["BiasJailbreak Approach"]


def test_bold_numbered_paragraph_becomes_heading():
    tex = (
        r"\begin{document}\subsection{Results}"
        "\n\\noindent\\textbf{4.2.1 Comparable Baselines.}\n"
        "We follow previous works.\n\\end{document}"
    )
    assert _headings(_build(tex)) == ["Results", "4.2.1 Comparable Baselines."]


def test_revtex_textit_dash_heading_becomes_section():
    tex = (
        r"\begin{document}"
        "\n\\textit{Introduction.---}We study routing."
        "\n\\textit{2D routing.---}We map atoms."
        r"\end{document}"
    )
    assert _headings(_build(tex)) == ["Introduction", "2D routing"]


def test_linebreak_only_sentence_dropped():
    tex = "\\begin{document}Before. \\\\\nAfter.\\end{document}"
    assert _sentences(_build(tex)) == ["Before.", "After."]


def test_eqn_abbreviation_not_split():
    tex = r"\begin{document}Based on Eqn. \ref{eq:1}, we continue.\end{document}"
    assert _sentences(_build(tex)) == [r"Based on Eqn. \ref{eq:1}, we continue."]