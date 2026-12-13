"""RH Offline desktop app (PySide6).

Left: pick a design by its original name, choose the board. Centre: source, reading, board and comparison views
(wheel to zoom, drag to pan). Right: the recipe - one row per structure, editable (build/drop, rows, unit size,
fill gap). Rebuild applies the edited recipe; the board is never edited by hand. Inspection tab: true-size tiles
from the project's inspect_board.py, a per-tile verdict form, fill_form and gate.
"""
import datetime
import json
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QItemSelectionModel, QObject, QRectF, QRunnable, QSignalBlocker, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QAction, QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QToolBar, QVBoxLayout, QWidget)

from . import catalogue, config, pipeline as PL, render
from .export import read_recipe
from .geom import apply


BOARD_PIXELS_PER_MM = 3.0


# ---------------------------------------------------------------------- background work
class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)
    log = Signal(str)


class Job(QRunnable):
    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args
        self.signals = _Signals()

    @Slot()
    def run(self):
        try:
            res = self.fn(*self.args, log=self.signals.log.emit)
            self.signals.done.emit(res)
        except Exception:                     # noqa: BLE001 - shown to the user in full
            self.signals.failed.emit(traceback.format_exc())


# ---------------------------------------------------------------------- image view
class ImageView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self._has = False

    def show_image(self, pil_image):
        self.item.setPixmap(QPixmap.fromImage(ImageQt(pil_image.convert('RGB'))))
        self.scene().setSceneRect(self.item.boundingRect())
        if not self._has:
            self.fitInView(self.item, Qt.KeepAspectRatio)
            self._has = True

    def fit(self):
        self.fitInView(self.item, Qt.KeepAspectRatio)

    def clear_image(self):
        self.item.setPixmap(QPixmap())
        self.scene().setSceneRect(QRectF())
        self._has = False

    def wheelEvent(self, ev):
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        self.scale(f, f)


class BoardView(ImageView):
    def __init__(self):
        super().__init__()
        self.pair_marks = []

    def clear_pair(self):
        for item in self.pair_marks:
            self.scene().removeItem(item)
        self.pair_marks.clear()

    def focus_pair(self, pair):
        self.clear_pair()
        (ax, ay), (bx, by) = np.asarray(pair['centres_mm']) * BOARD_PIXELS_PER_MM
        pen = QPen(QColor('#b11428' if pair['below_gate_floor'] else '#a45800'), 2)
        pen.setCosmetic(True)
        scene = self.scene()
        self.pair_marks.append(scene.addLine(ax, ay, bx, by, pen))
        radius = (config.RADIUS + 0.6) * BOARD_PIXELS_PER_MM
        for x, y in ((ax, ay), (bx, by)):
            self.pair_marks.append(scene.addEllipse(x - radius, y - radius, 2 * radius, 2 * radius, pen))
        margin = 12 * BOARD_PIXELS_PER_MM
        focus = QRectF(min(ax, bx) - margin, min(ay, by) - margin,
                       abs(ax - bx) + 2 * margin, abs(ay - by) + 2 * margin)
        self.fitInView(focus, Qt.KeepAspectRatio)


# ---------------------------------------------------------------------- main window
COLS = ['structure', 'kind', 'construction', 'source x copies', 'board', 'action', 'setting', 'named changes']


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('RH Offline - stone reduction')
        self.resize(1500, 900)
        self.pool = QThreadPool.globalInstance()
        self.src = self.reading = self.plan = self.result = self.audit = None
        self.folder = None
        self._build_generation = 0
        self._built_plan = None
        self._build_ui()
        self._fill_list('')

    # ---------------------------------------------------------------- layout
    def _build_ui(self):
        tb = QToolBar('main')
        self.addToolBar(tb)
        self.actions = {}
        for key, label, fn in [('read', 'Read', self.do_read), ('build', 'Build', self.do_build),
                               ('save', 'Save board', self.do_save), ('inspect', 'Inspect', self.do_inspect),
                               ('gate', 'Gate', self.do_gate), ('open', 'Open recipe...', self.do_open_recipe),
                               ('fit', 'Fit view', self.fit_views)]:
            a = QAction(label, self)
            a.triggered.connect(fn)
            tb.addAction(a)
            self.actions[key] = a

        left = QWidget()
        lv = QVBoxLayout(left)
        self.search = QLineEdit()
        self.search.setPlaceholderText('search: e.g. "remi 618" or "wb 018"')
        self.search.textChanged.connect(self._fill_list)
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda *_: self.do_open())
        lv.addWidget(QLabel('Design (source path or catalogue file name)'))
        lv.addWidget(self.search)
        lv.addWidget(self.list, 1)
        btn = QPushButton('Open design')
        btn.clicked.connect(self.do_open)
        lv.addWidget(btn)
        box = QGroupBox('Board')
        form = QFormLayout(box)
        self.board = QComboBox()
        self.board.addItems(['small', 'big'])
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.0, 2.0)
        self.scale.setDecimals(3)
        self.scale.setSingleStep(0.01)
        self.scale.setSpecialValueText('auto')
        self.rotation = QComboBox()
        self.rotation.addItems(['auto', '0', '90'])
        self.floor = QDoubleSpinBox()
        self.floor.setRange(config.GATE_FLOOR, 4.5)
        self.floor.setDecimals(2)
        self.floor.setSingleStep(0.05)
        self.floor.setValue(config.FLOOR)
        self.widen = QDoubleSpinBox()
        self.widen.setRange(0.0, 10.0)
        self.widen.setDecimals(1)
        self.widen.setValue(1.5)
        form.addRow('size', self.board)
        form.addRow('layout scale', self.scale)
        form.addRow('rotation', self.rotation)
        form.addRow('builder floor (mm)', self.floor)
        form.addRow('band may open (mm)', self.widen)
        lv.addWidget(box)
        self.facts = QLabel('')
        self.facts.setWordWrap(True)
        lv.addWidget(self.facts)

        self.tabs = QTabWidget()
        self.views = {}
        for key, label in [('source', 'Source'), ('reading', 'Reading'), ('construction', 'Construction'),
                           ('board', 'Board'),
                           ('compare', 'Source | board'), ('tile', 'Inspection tile')]:
            if key == 'construction':
                widget = QWidget()
                panel = QVBoxLayout(widget)
                self.construction_filter = QComboBox()
                self.construction_filter.setToolTip('Isolate one interpretation against the source')
                self.construction_filter.currentIndexChanged.connect(self._filter_construction)
                panel.addWidget(self.construction_filter)
                self.views[key] = ImageView()
                panel.addWidget(self.views[key])
                self.tabs.addTab(widget, label)
            elif key == 'board':
                self.board_panel = self._board_panel()
                self.tabs.addTab(self.board_panel, label)
            else:
                self.views[key] = ImageView()
                self.tabs.addTab(self.views[key], label)
        self.tabs.addTab(self._inspection_panel(), 'Inspection form')

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(QLabel('Recipe: one row per structure (edit, then Build)'))
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        rv.addWidget(self.table, 1)
        self.audit_box = QPlainTextEdit()
        self.audit_box.setReadOnly(True)
        self.audit_box.setMaximumHeight(220)
        rv.addWidget(QLabel('Audit (points at places to look; never an acceptance)'))
        rv.addWidget(self.audit_box)
        self.review_spacing = QPushButton('Locate spacing pairs on board')
        self.review_spacing.setEnabled(False)
        self.review_spacing.clicked.connect(self._open_spacing_review)
        rv.addWidget(self.review_spacing)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.addWidget(right)
        split.setSizes([280, 760, 520])
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(4000)
        vs = QSplitter(Qt.Vertical)
        vs.addWidget(split)
        vs.addWidget(self.log_box)
        vs.setSizes([720, 160])
        self.setCentralWidget(vs)

    def _board_panel(self):
        split = QSplitter(Qt.Vertical)
        self.views['board'] = BoardView()
        split.addWidget(self.views['board'])
        review = QWidget()
        layout = QVBoxLayout(review)
        self.spacing_status = QLabel('Build a candidate to review spacing.')
        self.spacing_status.setWordWrap(True)
        layout.addWidget(self.spacing_status)
        self.spacing_table = QTableWidget(0, 4)
        self.spacing_table.setHorizontalHeaderLabels(['Board part A', 'Board part B', 'Bridge (mm)', 'Finding'])
        self.spacing_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.spacing_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.spacing_table.setSelectionMode(QAbstractItemView.SingleSelection)
        header = self.spacing_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.spacing_table.currentCellChanged.connect(self._show_spacing_pair)
        layout.addWidget(self.spacing_table)
        split.addWidget(review)
        split.setSizes([600, 180])
        return split

    def _inspection_panel(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        col = QVBoxLayout()
        col.addWidget(QLabel('Tiles (open every one; judge beside the source)'))
        self.tiles = QListWidget()
        self.tiles.currentItemChanged.connect(self._show_tile)
        col.addWidget(self.tiles, 1)
        lay.addLayout(col, 1)
        form = QFormLayout()
        self.inspector = QLineEdit()
        self.inspector.setPlaceholderText('your name or model')
        form.addRow('Inspector', self.inspector)
        self.tile_verdict = QComboBox()
        self.tile_verdict.addItems(['', 'PASS', 'WAIVE', 'FIX'])
        self.tile_note = QLineEdit()
        self.tile_note.setPlaceholderText('what you saw on this tile')
        save_tile = QPushButton('Record this tile')
        save_tile.clicked.connect(self._record_tile)
        form.addRow('Tile verdict', self.tile_verdict)
        form.addRow('Tile note', self.tile_note)
        form.addRow('', save_tile)
        self.board_q = {}
        for key in ['Silhouette', 'Centre', 'Edges', 'Fills', 'No orphan', 'Symmetry', 'One concrete difference']:
            e = QLineEdit()
            self.board_q[key] = e
            form.addRow(key, e)
        self.waivers = QPlainTextEdit()
        self.waivers.setPlaceholderText('one waiver per line: "D2, D4: reason (the protected structure)"')
        self.waivers.setMaximumHeight(80)
        form.addRow('Waivers', self.waivers)
        write = QPushButton('Write answers + fill INSPECTION.md')
        write.clicked.connect(self._write_answers)
        form.addRow('', write)
        lay.addLayout(form, 2)
        self.tile_answers = {}
        return w

    # ---------------------------------------------------------------- helpers
    def log(self, text):
        self.log_box.appendPlainText(str(text))

    def _run(self, fn, done, *args):
        job = Job(fn, *args)
        job.signals.log.connect(self.log)
        job.signals.done.connect(done)
        job.signals.failed.connect(lambda tb: (self.log(tb), QMessageBox.warning(self, 'RH Offline', tb[-1500:])))
        self.pool.start(job)

    def fit_views(self):
        for v in self.views.values():
            v.fit()

    def _open_spacing_review(self):
        self.tabs.setCurrentWidget(self.board_panel)
        if self.spacing_table.currentRow() < 0:
            self.spacing_table.setCurrentCell(0, 0)

    def _fill_spacing_review(self):
        pairs = (self.audit or {}).get('spacing_pairs', [])
        self.views['board'].clear_pair()
        with QSignalBlocker(self.spacing_table):
            self.spacing_table.setRowCount(0)
            self.spacing_table.setRowCount(len(pairs))
            for row, pair in enumerate(pairs):
                label = 'Below inspection floor' if pair['below_gate_floor'] else 'Below build floor'
                a, b = pair['parts']
                centres = ' and '.join(f'({x:.4f}, {y:.4f})' for x, y in pair['centres_mm'])
                tip = f'Centres {centres} mm · centre distance {pair["distance_mm"]:.4f} mm'
                for column, value in enumerate((a, b, f'{pair["bridge_mm"]:.4f}', label)):
                    item = QTableWidgetItem(value)
                    item.setToolTip(tip)
                    self.spacing_table.setItem(row, column, item)
        if pairs:
            self.spacing_status.setText(f'{len(pairs)} tight pairs. Select one to locate its holes and recipe rows.')
        elif self.audit is None:
            self.spacing_status.setText('Build a candidate to review spacing.')
        else:
            self.spacing_status.setText('No pairs below the build or inspection floor.')
        self.review_spacing.setEnabled(bool(pairs))

    def _show_spacing_pair(self, row, _column, _previous_row, _previous_column):
        if row < 0 or self.audit is None:
            self.views['board'].clear_pair()
            return
        pair = self.audit['spacing_pairs'][row]
        self.views['board'].focus_pair(pair)
        structures = self.result['part_info']
        report = self.result['report']
        ids = {structures[part]['structure'] for part in pair['parts']}
        ids.update(report[sid].get('master', sid) for sid in tuple(ids))
        self.table.clearSelection()
        first = None
        selection = self.table.selectionModel()
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            if item.text() in ids:
                index = self.table.indexFromItem(item)
                selection.select(index, QItemSelectionModel.Select | QItemSelectionModel.Rows)
                if first is None:
                    first = item
        if first is not None:
            self.table.scrollToItem(first)

    def _clear_candidate(self):
        self._build_generation += 1
        self.result = self.audit = None
        self._built_plan = None
        self.audit_box.clear()
        self._fill_spacing_review()
        self.views['board'].clear_image()
        self.views['compare'].clear_image()

    def _fill_list(self, text):
        self.list.clear()
        try:
            rows = catalogue.search(text, limit=400)
        except Exception as exc:          # noqa: BLE001
            self.log(f'catalogue: {exc}')
            return
        for r in rows:
            it = QListWidgetItem(f'{r["name"]}   ({r["stones"]})')
            it.setData(Qt.UserRole, r['name'] or r['file'])
            self.list.addItem(it)

    def _global_plan(self):
        g = self.plan['global']
        g['board'] = self.board.currentText()
        g['scale'] = self.scale.value() or None
        g['rotation'] = None if self.rotation.currentText() == 'auto' else int(self.rotation.currentText())
        g['floor'] = self.floor.value()
        g['band_max_widen'] = self.widen.value()

    # ---------------------------------------------------------------- actions
    def do_open(self):
        it = self.list.currentItem()
        if not it:
            return
        name = it.data(Qt.UserRole)
        self.src = self.reading = self.plan = self.folder = None
        self._clear_candidate()
        self.table.setRowCount(0)
        self.construction_filter.clear()
        self.views['construction'].clear_image()
        self.views['reading'].clear_image()

        def work(log):
            return PL.open_design(name, log=log)

        self._run(work, self._opened)

    def _opened(self, src):
        self.src = src
        c = src.checks
        self.facts.setText(f'<b>{src.name}</b><br>{c["stones"]} stones, hole {src.hole} mm, pitch '
                           f'{c["pitch_median"]:.2f} mm<br>extent {c["centre_extent"][0]:.0f} x '
                           f'{c["centre_extent"][1]:.0f} mm<br>' +
                           ('<br>'.join('check: ' + p for p in c['problems']) or 'source checks: clean'))
        self.views['source'].show_image(render.source_image(src, px=2.0))
        self.views['source'].fit()
        self.tabs.setCurrentWidget(self.views['source'])
        self.do_read()

    def do_read(self):
        if self.src is None:
            return
        src = self.src
        self._run(lambda log: (src, PL.read(src, log=log)), self._read_done)

    @Slot(object)
    def _read_done(self, job_result):
        src, reading = job_result
        if src is not self.src:
            return
        self._clear_candidate()
        self.reading = reading
        self.plan = PL.default_plan(reading, self.board.currentText())
        self._show_construction()
        self.views['reading'].show_image(render.reading_image(self.src, reading, px=2.0, by='structure'))
        self.views['reading'].fit()
        self.tabs.setCurrentWidget(self.views['reading'])
        self._fill_table()
        self.do_build()

    def _show_construction(self):
        stats, groups = render.construction_layers(self.reading)
        with QSignalBlocker(self.construction_filter):
            self.construction_filter.clear()
            self.construction_filter.addItem(f"All source stations ({stats['unique_stations']})",None)
            if groups.keys() & {'translated_strip','piece_array'}:
                self.construction_filter.addItem('Trim repeat boundaries', 'trim_units')
            for key, ids in groups.items():
                label = render.CONSTRUCTION_COLOURS[key][0]
                self.construction_filter.addItem(f"{label} ({len(ids)})",key)
        self._filter_construction()
        self.views['construction'].fit()

    def _filter_construction(self):
        if self.reading is not None and self.src is not None:
            key = self.construction_filter.currentData()
            if key == 'trim_units':
                image = render.trim_image(self.src, self.reading, px=2.0)
            else:
                image = render.construction_image(self.src, self.reading, px=2.0, focus=key)
            self.views['construction'].show_image(image)

    def _fill_table(self):
        rows = []
        for cls in self.reading['classes']:
            n = 1 + len(cls['copies'])
            for s in cls['structures']:
                rows.append((s, n))
        rep = (self.result or {}).get('report', {})
        self.table.setRowCount(len(rows))
        for r, (s, n) in enumerate(rows):
            sid = s['id']
            p = self.plan['structures'].setdefault(sid, {'action': 'build'})
            rr = rep.get(sid, {})
            copies = rr.get('copies', n * (1 + sum(1 for x in rows if x[0].get('repeat_of') == sid)))
            vals = [sid, s['kind'], s['construction'] + (f' (repeat of {s["repeat_of"]})' if 'repeat_of' in s else ''),
                    f'{len(s["stones"])} x {copies}', str(rr.get('board_stones', '')), None, None,
                    '; '.join(rr.get('notes', []))]
            for c, v in enumerate(vals):
                if v is not None:
                    it = QTableWidgetItem(v)
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(r, c, it)
            act = QComboBox()
            act.addItems(['build', 'drop'])
            act.setCurrentText(p.get('action', 'build'))
            act.currentTextChanged.connect(lambda t, sid=sid: self.plan['structures'][sid].__setitem__('action', t))
            if 'repeat_of' in s:
                act.setEnabled(False)
                act.setToolTip('built with its master structure')
            self.table.setCellWidget(r, 5, act)
            setw = None
            if s['kind'] == 'band':
                setw = QComboBox()
                setw.setEditable(True)
                setw.addItems(['auto', 'all', 'source'] + [str(k) for k in range(len(s['courses']), 0, -1)])
                setw.setCurrentText(str(p.get('rows', 'auto')))
                setw.currentTextChanged.connect(lambda t, sid=sid: self.plan['structures'][sid].__setitem__(
                    'rows', int(t) if t.isdigit() else t))
                setw.setToolTip('rows: auto = as many as fit (band may open), all = every source row, N')
            elif s['kind'] == 'unit':
                setw = QComboBox()
                setw.addItems(['true', 'layout'])
                setw.setCurrentText(p.get('size', 'true'))
                setw.currentTextChanged.connect(lambda t, sid=sid: self.plan['structures'][sid].__setitem__('size', t))
                setw.setToolTip('unit size: true = keep stone count and spacing; layout = scale with the board')
            elif s['kind'] == 'region' and s['construction'] in ('contour_rows', 'flow_rows'):
                setw = QDoubleSpinBox()
                setw.setRange(config.FLOOR, 6.0)
                setw.setSingleStep(0.1)
                setw.setValue(float(p.get('gap', config.PITCH)))
                setw.valueChanged.connect(lambda v, sid=sid: self.plan['structures'][sid].__setitem__('gap', v))
                setw.setToolTip('stone spacing of the fill (fill band 4.1-4.6; never denser than the source)')
                if s['construction'] == 'flow_rows':
                    gapw, setw = setw, QWidget()
                    lay = QHBoxLayout(setw)
                    lay.setContentsMargins(0, 0, 0, 0)
                    fl = QDoubleSpinBox()
                    fl.setRange(config.GATE_FLOOR, config.PITCH)
                    fl.setSingleStep(0.05)
                    fl.setValue(float(p.get('floor', config.FLOOR)))
                    fl.setPrefix('floor ')
                    fl.valueChanged.connect(lambda v, sid=sid: self.plan['structures'][sid].__setitem__('floor', v))
                    fl.setToolTip('closest stones of the fill: 4.0 = builder floor (the default, owner 2026-11-24); '
                                  'may be lowered to 3.9 (owner ruling 2026-10-25: fills may spread within 3.9-4.2)')
                    lay.addWidget(gapw)
                    lay.addWidget(fl)
            if setw is not None:
                self.table.setCellWidget(r, 6, setw)
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(7, 400)

    def do_build(self):
        if self.reading is None:
            return
        self._global_plan()
        src, reading, plan = self.src, self.reading, json.loads(json.dumps(self.plan))
        self._build_generation += 1
        generation = self._build_generation

        def work(log):
            return generation, plan, PL.build(src, reading, plan, log=log)

        self._run(work, self._built)

    @Slot(object)
    def _built(self, job_result):
        generation, plan, res = job_result
        if generation != self._build_generation:
            return
        self._built_plan = plan
        self.result, self.audit = res
        P = np.asarray(self.result['stones'], float).reshape(-1, 2)
        W, H = self.result['fit']['board']
        board_im = render.board_image(P, (W, H), BOARD_PIXELS_PER_MM)
        self.views['board'].show_image(board_im)
        A = np.asarray(self.result['fit']['matrix'])
        S = apply(A, self.src.points)
        src_im = render.source_on_board_image(S, self.src.hole * self.result['fit']['scale'], (W, H), BOARD_PIXELS_PER_MM)
        self.views['compare'].show_image(render.side_by_side(src_im, board_im))
        self.views['board'].fit()
        self.views['compare'].fit()
        self.tabs.setCurrentWidget(self.views['compare'])
        self._fill_table()
        self._fill_spacing_review()
        a = self.audit
        lines = [a['verdict'], '',
                 f'{a["stones"]} holes (source {a["source_stones"]}), scale {a["scale"]:.4f}, rotation {a["rotation"]}',
                 f'min centre {a.get("min_centre", 0):.3f} mm, extent {a.get("hole_extent", [0, 0])[0]:.1f} x '
                 f'{a.get("hole_extent", [0, 0])[1]:.1f} mm',
                 f'copies checked {a["copies_checked"]}, max deviation {a["copy_max_deviation"]:.4f} mm, '
                 f'ownership exact {a["ownership_exact"]}', '']
        lines += [f'{k}: {v}' for k, v in a.get('nearest_bridge_bands', {}).items()]
        if a['hard_failures']:
            lines += ['', 'HARD FAILURES:'] + a['hard_failures']
        lines += ['', f'{len(a["named_changes"])} named changes (see the table)']
        self.audit_box.setPlainText('\n'.join(lines))

    def do_save(self):
        if self.result is None:
            return
        src, reading, plan = self.src, self.reading, self._built_plan
        result, audit = self.result, self.audit
        out = QFileDialog.getExistingDirectory(self, 'Save board under (a revision folder r<N> is created)',
                                               str(config.workspace() / PL.slug(reading['design'])))
        if not out:
            return
        self.folder = PL.save(src, reading, plan, result, audit, out, log=self.log)

    def do_open_recipe(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open recipe.json', str(config.workspace()), 'recipe (*.json)')
        if not path:
            return
        reading, plan = read_recipe(path)
        from . import source
        src = source.load(reading['source'])
        if src.sha256 != reading['source_sha256']:
            QMessageBox.warning(self, 'RH Offline', 'The source file changed since this reading. Read it again.')
            return
        self._clear_candidate()
        self.src = src
        self.reading, self.plan = reading, plan
        self.folder = Path(path).parent
        g = plan['global']
        self.board.setCurrentText(g.get('board', 'small'))
        self.scale.setValue(g.get('scale') or 0)
        self.rotation.setCurrentText('auto' if g.get('rotation') is None else str(g['rotation']))
        self.floor.setValue(g.get('floor', config.FLOOR))
        self._show_construction()
        self.views['reading'].show_image(render.reading_image(self.src, reading, px=2.0, by='structure'))
        self._fill_table()
        self.do_build()

    def do_inspect(self):
        if self.folder is None:
            QMessageBox.information(self, 'RH Offline', 'Save the board first (Save board).')
            return
        folder = self.folder
        self._run(lambda log: PL.inspect(folder, log=log), self._inspected)

    def _inspected(self, res):
        out, code = res
        self.tiles.clear()
        tiles = sorted((Path(out) / 'tiles').glob('*.png'))
        for t in [Path(out) / 'compare_full.png', Path(out) / 'compare_fair.png', Path(out) / 'defects_full.png'] + tiles:
            if t.exists():
                it = QListWidgetItem(t.stem)
                it.setData(Qt.UserRole, str(t))
                self.tiles.addItem(it)
        self.log(f'inspection written to {out} ({len(tiles)} tiles). Open every tile, record what you see, '
                 f'then write the answers and run the gate.')
        self.tabs.setCurrentWidget(self.views['tile'])

    def _show_tile(self, cur, _prev=None):
        if cur is None:
            return
        from PIL import Image
        self.views['tile'].show_image(Image.open(cur.data(Qt.UserRole)))
        self.views['tile'].fit()
        name = cur.text()
        v, note = self.tile_answers.get(name, ('', ''))
        self.tile_verdict.setCurrentText(v)
        self.tile_note.setText(note)

    def _record_tile(self):
        cur = self.tiles.currentItem()
        if cur is None or not self.tile_verdict.currentText():
            return
        if not self.tile_note.text().strip():
            QMessageBox.information(self, 'RH Offline', 'Write what you saw on the tile.')
            return
        self.tile_answers[cur.text()] = (self.tile_verdict.currentText(), self.tile_note.text().strip())
        cur.setText(cur.text())
        cur.setForeground(Qt.darkGreen)
        self.log(f'tile {cur.text()}: {self.tile_verdict.currentText()} - {self.tile_note.text().strip()}')

    def _write_answers(self):
        if self.folder is None:
            return
        tiles = {k: list(v) for k, v in self.tile_answers.items() if k.startswith('r')}
        all_tiles = [self.tiles.item(i).text() for i in range(self.tiles.count())
                     if self.tiles.item(i).text().startswith('r')]
        missing = [t for t in all_tiles if t not in tiles]
        if missing:
            QMessageBox.warning(self, 'RH Offline', f'{len(missing)} tiles have no recorded verdict yet: '
                                                    f'{", ".join(missing[:12])}')
            return
        if not self.inspector.text().strip():
            QMessageBox.warning(self, 'RH Offline', 'Name the inspector.')
            return
        answers = {'inspector': self.inspector.text().strip(), 'date': datetime.date.today().isoformat(),
                   'board': {k: e.text().strip() for k, e in self.board_q.items() if e.text().strip()},
                   'waivers': [w for w in self.waivers.toPlainText().splitlines() if w.strip()],
                   'tiles': tiles}
        path = self.folder / 'inspection' / 'answers.json'
        path.write_text(json.dumps(answers, indent=1), encoding='utf-8')
        PL.fill_form(self.folder, path, log=self.log)
        self.log(f'answers written: {path}. Run the gate next.')

    def do_gate(self):
        if self.folder is None:
            return
        folder = self.folder
        self._run(lambda log: PL.gate(folder, log=log), lambda code: self.log(f'gate exit code {code}'))


def run():
    app = QApplication.instance() or QApplication(sys.argv)
    w = Main()
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(run())
