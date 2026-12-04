"""Complete saved sweep data and deterministic inline display for notebook 15."""
from pathlib import Path
import csv
from io import BytesIO
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results/notebooks/15_n14_srednicki_sweep'
FIGURES = ROOT / 'figures/notebooks/15_n14_srednicki_sweep'
FIELDS = [0., .001, .002, .003, .005, .01, .02, .03, .05,
          .1, .2, .3, .5, 1., 1.5, 2., 3.]


def configure_display():
    import matplotlib.pyplot as plt
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    # Discard orphan figures from interrupted cells before making another plot.
    plt.close('all')
    plt.ioff()
    plt.rcParams.update({'figure.dpi': 300, 'savefig.dpi': 300})
    set_matplotlib_formats('png')


def display_figure(fig):
    """Display exactly this figure as a 300-DPI PNG, then release it."""
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    buffer = BytesIO()
    try:
        fig.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        display(Image(data=buffer.getvalue(), width=round(fig.get_figwidth()*100)))
    finally:
        plt.close(fig)


def read_complete_table(filename, per_field=1):
    with (DATA / filename).open() as file:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    counts = {h: sum(row['h'] == h for row in rows) for h in FIELDS}
    if (len(rows) != len(FIELDS)*per_field
            or any(count != per_field for count in counts.values())):
        raise ValueError(f'{filename} is incomplete; rerun its calculation cell '
                         'to rebuild all 17 fields from the saved state files.')
    return sorted(rows, key=lambda row: row['h'])


def save_field_table(rows, path):
    """Update fields atomically without discarding unvisited fields on reruns."""
    path = Path(path)
    if not rows:
        return
    keys = ('h', 'width') if 'width' in rows[0] else ('h',)
    def identity(row):
        return tuple(float(row[key]) for key in keys)
    previous = []
    if path.exists():
        with path.open() as file:
            previous = list(csv.DictReader(file))
    merged = {identity(row): row for row in previous}
    merged.update({identity(row): row for row in rows})
    columns = list(rows[0])
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(merged[key] for key in sorted(merged))
    temporary.replace(path)
