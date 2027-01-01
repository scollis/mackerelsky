"""PDF reports made with Matplotlib, so that no LaTeX is needed."""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from ..core.interfaces import OUTPUTS

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from ..core.interfaces import Page

INK = "#191919"
MUTED = "#666666"
MARGIN = 0.5
"""Inches around the contents of a page."""
HEADING = 0.9
"""Inches for the title above a figure."""
PAGE_HEIGHT = 8.5
"""Inches. A page grows when its notes need more room."""
_LINE = 0.16
_NOTE_WIDTH = 150


@OUTPUTS.register("pdf")
class Pdf:
    """One PDF page for each figure, with the title above and the notes below."""

    def write(self, pages: Sequence[Page], path: Path) -> Path:
        """Write the pages and return the path of the file."""
        with PdfPages(path) as pdf:
            for page in pages:
                # A page whose data is all missing still says so.
                figures = page.figures or (Figure(figsize=(10, 1)),)
                for number, figure in enumerate(figures, start=1):
                    part = f" ({number} of {len(figures)})" if len(figures) > 1 else ""
                    _save(pdf, figure, page.title + part, page.notes)
        return path


def _save(pdf: PdfPages, figure: Figure, title: str, notes: Sequence[str]) -> None:
    """Save a figure with text around it, outside the figure's own area."""
    lines = [
        line
        for note in notes
        for line in textwrap.wrap(note, _NOTE_WIDTH, subsequent_indent="   ")
    ]
    width, height = figure.get_size_inches()
    _freeze(figure)
    first, _, rest = title.partition("\n")
    figure.text(0, 1 + 0.6 / height, first, size=15, weight="bold", color=INK)
    figure.text(0, 1 + 0.25 / height, rest, size=12, color=MUTED)
    for number, line in enumerate(lines):
        figure.text(0, -(0.35 + _LINE * number) / height, line, size=8, color=MUTED)
    below = max(
        PAGE_HEIGHT - height - HEADING - MARGIN, 0.35 + _LINE * len(lines) + MARGIN
    )
    box = Bbox.from_extents(-MARGIN, -below, width + MARGIN, height + HEADING + MARGIN)
    pdf.savefig(figure, bbox_inches=box)


def _freeze(figure: Figure) -> None:
    """Fix everything in place, because a larger page would move some legends."""
    figure.draw_without_rendering()
    figure.set_layout_engine("none")
    for legend in figure.legends:
        corner = legend.get_window_extent().transformed(figure.transFigure.inverted())
        legend.set_bbox_to_anchor((corner.x0, corner.y0, 0, 0), figure.transFigure)
        legend.set_loc((0, 0))
