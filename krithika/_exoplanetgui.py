"""Window of the ExoplanetViewer. This is a separate file, so that Qt is imported only when the window is opened."""
import sys
import threading
from html import escape
from urllib.parse import quote

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterSciNotation

try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets
except ImportError as err:
    raise ImportError('ExoplanetViewer needs a Qt package for Python, e.g., pip install PyQt5: ' + str(err)) from err

from .exoplanetviewer import (NUMERIC_OPERATORS, PLANET_PAGE, PLANETS_FILE, PROGRAM_PAGE, TEXT_OPERATORS, DownloadCancelled, available_parameters,
                              filter_mask, is_numeric, load_population, parameter_label,
                              save_table, update_cache)

Qt = QtCore.Qt

INK, INK2, MUTED = '#191919', '#666666', '#9a9a9a'
GRID, AXIS, BORDER = '#ececec', '#c2c2c2', '#e2e4e8'
PAGE, SURFACE, ACCENT = '#f4f5f8', '#ffffff', '#257de0'
MISSING = '#cfd2d8'
JWST_COLOR = '#f47230'
# Only three hues can be told apart by everyone in a scatter plot, so they are followed by a dark neutral color
CATEGORIES = ['#257de0', '#f47230', '#00b894', '#3b3f4a']
OTHER = '#b9bdc6'
COLORMAPS = ['viridis', 'plasma', 'magma', 'cividis', 'Blues', 'YlOrRd', 'coolwarm']

MIN_AREA, MAX_AREA, AREA = 8., 170., 24.
SAVE_DPI = 300
# Properties in the hover window, and the columns with the same information (they are not shown twice)
TOOLTIP_COLUMNS = {'pl_orbper': (), 'pl_bmasse': ('pl_bmassj', 'pl_masse', 'pl_massj'), 'pl_rade': ('pl_radj',),
                   'pl_eqt': (), 'pl_dens': (), 'st_teff': (), 'sy_jmag': ()}

STYLE = f"""
QWidget {{ color: {INK}; font-size: 13px; }}
#window {{ background: {PAGE}; }}
#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
#sidebar, #sidebar > QWidget > QWidget {{ background: transparent; border: none; }}
#title {{ font-size: 20px; font-weight: 600; }}
#heading {{ font-size: 16px; font-weight: 600; }}
#section {{ font-size: 13px; font-weight: 600; }}
#note {{ color: {INK2}; font-size: 12px; }}
#error {{ color: #b3261e; font-size: 12px; }}
#filter {{ background: {PAGE}; border-radius: 8px; }}
QComboBox, QLineEdit {{ background: {SURFACE}; border: 1px solid #d3d6dc; border-radius: 7px; padding: 5px 8px;
    min-height: 18px; selection-background-color: {ACCENT}; selection-color: white; }}
QComboBox {{ padding-right: 22px; }}
QComboBox:hover, QLineEdit:hover {{ border-color: #aeb4bf; }}
QComboBox:focus, QLineEdit:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: none; }}
QComboBox QLineEdit {{ border: none; padding: 0; background: transparent; min-height: 0; }}
QLineEdit[invalid="true"] {{ border-color: #dc3c3d; background: #fdf3f3; }}
QAbstractItemView {{ background: {SURFACE}; border: 1px solid #d3d6dc; outline: none;
    selection-background-color: #e4effc; selection-color: {INK}; }}
QAbstractItemView::item {{ min-height: 24px; padding-left: 6px; }}
QPushButton {{ background: {SURFACE}; border: 1px solid #d3d6dc; border-radius: 7px; padding: 6px 14px; }}
QPushButton:hover {{ background: #f0f3f8; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {MUTED}; }}
QPushButton#remove {{ border: none; background: transparent; color: {INK2}; font-size: 16px; padding: 0; }}
QPushButton#remove:hover {{ color: {INK}; background: #e3e6ec; }}
QToolBar {{ background: transparent; border: none; spacing: 2px; }}
QToolButton {{ background: transparent; border: none; border-radius: 6px; padding: 4px; }}
QToolButton:hover {{ background: #eef1f6; }}
QToolButton:checked {{ background: #dbe9fb; }}
QProgressBar {{ background: #e3e6ec; border: none; border-radius: 2px; max-height: 4px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #cdd1d9; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
#tooltip {{ background: {SURFACE}; border: 1px solid #d3d6dc; border-radius: 9px; }}
"""


# ----------------------------------------------------
# Formatting of the numbers
# ----------------------------------------------------
def _number(value, digits=4):
    """Short text for a number without uncertainties."""
    value = float(value)
    if value == int(value) and abs(value) < 1e9:
        return str(int(value))
    return f'{value:.10g}' if 1e5 <= abs(value) < 1e9 else f'{value:.{digits}g}'


def _with_errors(value, upper, lower):
    """Text for a number, with as many digits as the uncertainties justify."""
    errors = [abs(e) for e in (upper, lower) if e is not None and np.isfinite(e) and e != 0]
    if len(errors) < 2:
        return _number(value, 7)
    digits = int(np.clip(1 - np.floor(np.log10(min(errors))), 0, 12))
    if max(abs(value), *errors) >= 1e9:
        return _number(value)
    value, upper, lower = (f'{v:.{digits}f}' for v in (value, abs(upper), abs(lower)))
    while '.' in value and all(text.endswith(('0', '.')) for text in (value, upper, lower)):
        value, upper, lower = value[:-1], upper[:-1], lower[:-1]
    return value + ' ± ' + upper if upper == lower else value + ' +' + upper + ' −' + lower


def format_value(data, row, column):
    """Text for one parameter of a planet, including its uncertainties, limits, and units."""
    value = data[column].iat[row]
    if value is None or value != value:
        return '–'
    if not is_numeric(data, column):
        return str(value)

    def extra(suffix):
        return data[column + suffix].iat[row] if column + suffix in data else None

    limit = extra('lim')
    if limit in (1, -1):
        text = ('< ' if limit == 1 else '> ') + _number(value)
    else:
        text = _with_errors(value, extra('err1'), extra('err2'))
    label, label_unit = parameter_label(column, unit=False), parameter_label(column)
    if label != label_unit:
        text += ' ' + label_unit[len(label) + 2:-1]
    calculated = data.attrs['calculated'].get(column)
    return text + ' (calculated)' if calculated is not None and calculated[row] else text


class _LogFormatter(LogFormatterSciNotation):
    """Show 0.1, 1, 10, ... instead of powers of ten, unless the numbers are very small or large."""

    def __call__(self, x, pos=None):
        text = super().__call__(x, pos)
        return f'{x:g}' if text and 1e-3 <= abs(x) < 1e5 else text


# ----------------------------------------------------
# Widgets
# ----------------------------------------------------
class _ComboBox(QtWidgets.QComboBox):
    """Drop-down menu with a drawn arrow, that ignores the mouse wheel (it is inside a scrolling panel)."""

    def __init__(self, items=()):
        super().__init__()
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(4)
        self.addItems(list(items))

    def wheelEvent(self, event):
        event.ignore()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(INK2 if self.isEnabled() else MISSING), 1.5))
        x, y = self.width() - 13, self.height() / 2
        painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x - 4, y - 2), QtCore.QPointF(x, y + 2),
                                              QtCore.QPointF(x + 4, y - 2)]))
        painter.end()


class _ParameterBox(_ComboBox):
    """Drop-down menu of the parameters that can be searched by typing a part of the name (or of the column)."""

    changed = QtCore.Signal()

    def __init__(self, none=None):
        super().__init__()
        self.none = none
        self.setEditable(True)
        self.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        self.setMaxVisibleItems(18)
        self.view().setTextElideMode(Qt.TextElideMode.ElideRight)
        completer = self.completer()
        completer.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setMaxVisibleItems(14)
        completer.popup().setStyleSheet(STYLE)
        self.lineEdit().installEventFilter(self)
        self.lineEdit().editingFinished.connect(self._restore_text)
        self.currentIndexChanged.connect(self._index_changed)

    def eventFilter(self, widget, event):
        if event.type() == QtCore.QEvent.Type.FocusIn:
            QtCore.QTimer.singleShot(0, self.lineEdit().selectAll)
        return super().eventFilter(widget, event)

    def _index_changed(self):
        self._restore_text()
        self.changed.emit()

    def _restore_text(self):
        self.setEditText(self.itemText(self.currentIndex()))
        self.lineEdit().setCursorPosition(0)
        self.setToolTip(self.currentText())

    def showPopup(self):
        width = self.view().sizeHintForColumn(0) + 30
        self.view().setMinimumWidth(min(max(width, self.width()), 480))
        super().showPopup()

    def fill(self, columns, column):
        """Replace the list of parameters, and select one of them, without emitting ``changed``."""
        self.blockSignals(True)
        self.clear()
        if self.none is not None:
            self.addItem(self.none, None)
        for c in columns:
            label = parameter_label(c)
            self.addItem(label if label == c else label + '  ·  ' + c, c)
        self.setCurrentIndex(max(self.findData(column) if column is not None else 0, 0))
        self._restore_text()
        self.blockSignals(False)
        self.completer().popup().setMinimumWidth(400)

    def column(self):
        return self.currentData()


class _Switch(QtWidgets.QCheckBox):
    """Check box drawn as a switch."""

    def sizeHint(self):
        return QtCore.QSize(42 + self.fontMetrics().boundingRect(self.text()).width(), 24)

    minimumSizeHint = sizeHint

    def hitButton(self, position):
        return self.rect().contains(position)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        y = self.height() / 2
        track = QtCore.QRectF(1.5, y - 8, 28, 16)
        color = ACCENT if self.isChecked() else '#c3c8d1'
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(color if self.isEnabled() else '#e3e6ec'))
        painter.drawRoundedRect(track, 8, 8)
        painter.setBrush(QtGui.QColor('white'))
        painter.drawEllipse(QtCore.QPointF(track.right() - 8 if self.isChecked() else track.left() + 8, y), 6, 6)
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor('#8fbdf2'), 1.5))
            painter.drawRoundedRect(track.adjusted(-1, -1, 1, 1), 9, 9)
        painter.setPen(QtGui.QColor(INK if self.isEnabled() else MUTED))
        painter.drawText(self.rect().adjusted(37, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, self.text())
        painter.end()


class _FilterRow(QtWidgets.QFrame):
    """One filter: parameter, operator, and value."""

    changed = QtCore.Signal()
    removed = QtCore.Signal(object)

    def __init__(self, data, columns, column, operator=None, value=''):
        super().__init__()
        self.setObjectName('filter')
        self.data = data
        self.parameter, self.operator = _ParameterBox(), _ComboBox()
        self.value, self.upper = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self.to = QtWidgets.QLabel('to')
        remove = QtWidgets.QPushButton('×')
        remove.setObjectName('remove')
        remove.setFixedSize(24, 24)
        remove.setToolTip('Remove this filter')
        remove.setAccessibleName('Remove this filter')
        self.operator.setFixedWidth(106)

        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        layout.addWidget(self.parameter, 0, 0, 1, 2)
        layout.addWidget(remove, 0, 2)
        layout.addWidget(self.operator, 1, 0)
        values = QtWidgets.QHBoxLayout()
        for widget in (self.value, self.to, self.upper):
            values.addWidget(widget, 0 if widget is self.to else 1)
        layout.addLayout(values, 1, 1, 1, 2)
        layout.setColumnStretch(1, 1)

        self.parameter.fill(columns, column)
        self._set_operators(operator)
        for box, text in zip((self.value, self.upper), value if operator == 'between' else (value, '')):
            box.setText(str(text))
            box.textChanged.connect(lambda _: self.changed.emit())
        self.parameter.changed.connect(self._parameter_changed)
        self.operator.currentIndexChanged.connect(self._operator_changed)
        remove.clicked.connect(lambda: self.removed.emit(self))

    def _set_operators(self, operator=None):
        column = self.parameter.column()
        numeric = is_numeric(self.data, column)
        operators = list(NUMERIC_OPERATORS) if numeric else list(TEXT_OPERATORS)
        if not numeric:
            operator = {'=': 'is', '≠': 'is not'}.get(operator, operator)
        self.operator.blockSignals(True)
        self.operator.clear()
        self.operator.addItems(operators)
        self.operator.setCurrentIndex(max(self.operator.findText(operator or ''), 0))
        self.operator.blockSignals(False)

        values = self.data[column].dropna()
        if numeric:
            self.hint = _number(values.min()) + ' to ' + _number(values.max())
            self.value.setCompleter(None)
        else:
            self.hint = 'e.g. ' + str(values.mode().iat[0])
            completer = QtWidgets.QCompleter(sorted(values.astype(str).unique()), self)
            completer.setFilterMode(Qt.MatchFlag.MatchContains)
            completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            completer.popup().setStyleSheet(STYLE)
            self.value.setCompleter(completer)
        self._show_values()

    def _show_values(self):
        """Show the second value only when a range is selected."""
        between = self.operator.currentText() == 'between'
        self.to.setVisible(between)
        self.upper.setVisible(between)
        self.value.setPlaceholderText('min' if between else self.hint)
        self.upper.setPlaceholderText('max')
        for box in (self.value, self.upper):
            box.setToolTip('Range of the values: ' + self.hint if between else '')

    def _operator_changed(self):
        self._show_values()
        self.changed.emit()

    def _parameter_changed(self):
        for box in (self.value, self.upper):
            box.blockSignals(True)
            box.clear()
            box.blockSignals(False)
        self._set_operators()
        self.changed.emit()

    def set_data(self, data, columns):
        """Use a new version of the table, and keep the filter."""
        self.data = data
        self.parameter.fill(columns, self.parameter.column())

    def filter(self):
        """Return the filter, or ``None`` if it is not complete. Values that are not numbers are highlighted."""
        column, operator = self.parameter.column(), self.operator.currentText()
        self._show_values()
        values = []
        for box in (self.value, self.upper) if operator == 'between' else (self.value,):
            value, invalid = box.text().strip(), False
            if value and is_numeric(self.data, column):
                try:
                    value = float(value)
                    invalid = value != value
                except ValueError:
                    invalid = True
            box.setProperty('invalid', invalid)
            if invalid:
                box.setToolTip('Please enter a number: this filter is not applied')
            box.style().unpolish(box)
            box.style().polish(box)
            values.append(None if invalid or value == '' else value)
        if None in values:
            return None
        return column, operator, tuple(values) if operator == 'between' else values[0]


class _Overlay(QtWidgets.QWidget):
    """Transparent layer on the figure to highlight one point, without drawing the figure again."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.point = None

    def set_point(self, point):
        if point != self.point:
            self.point = point
            self.update()

    def paintEvent(self, event):
        if self.point is None:
            return
        x, y, radius = self.point
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        for color, width in (('white', 5), (INK, 2)):
            painter.setPen(QtGui.QPen(QtGui.QColor(color), width))
            painter.drawEllipse(QtCore.QPointF(x, y), radius + 3, radius + 3)
        painter.end()


class _Tooltip(QtWidgets.QLabel):
    """Window with the properties of a planet. Its links can be used when it is pinned."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName('tooltip')
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setContentsMargins(11, 9, 11, 9)
        shadow = QtWidgets.QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 3)
        shadow.setColor(QtGui.QColor(0, 0, 0, 45))
        self.setGraphicsEffect(shadow)
        self.set_pinned(False)
        self.hide()

    def set_pinned(self, pinned):
        self.pinned = pinned
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not pinned)
        flags = Qt.TextInteractionFlag
        self.setTextInteractionFlags(flags.TextBrowserInteraction if pinned else flags.NoTextInteraction)

    # The mouse events should not reach the figure below the window
    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        event.accept()

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        super().mouseDoubleClickEvent(event)
        event.accept()

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        event.accept()

    def wheelEvent(self, event):
        event.accept()


class _Toolbar(NavigationToolbar2QT):
    toolitems = [item for item in NavigationToolbar2QT.toolitems if item[0] in ('Home', 'Pan', 'Zoom', 'Save')]

    def save_figure(self, *args):
        """Save the figure in high resolution, without changing the matplotlib settings of the user."""
        dpi = matplotlib.rcParams['savefig.dpi']
        matplotlib.rcParams['savefig.dpi'] = SAVE_DPI
        try:
            return super().save_figure(*args)
        finally:
            matplotlib.rcParams['savefig.dpi'] = dpi


class _Loader(QtCore.QObject):
    """Download and read the data in the background, so that the window can still be used."""

    progress = QtCore.Signal(str, int)
    finished = QtCore.Signal(object, list)
    failed = QtCore.Signal(str)

    def __init__(self, cache_dir):
        super().__init__()
        self.cache_dir = cache_dir
        self.cancelled = threading.Event()

    def start(self, download):
        threading.Thread(target=self._run, args=(download,), daemon=True).start()

    def _emit(self, signal, *args):
        if not self.cancelled.is_set():
            signal.emit(*args)

    def _run(self, download):
        errors = []
        try:
            if download:
                errors = update_cache(self.cache_dir, lambda name, size: self._emit(self.progress, name, size // 10**6),
                                      self.cancelled.is_set)
                if not (self.cache_dir / PLANETS_FILE).exists():
                    raise RuntimeError('; '.join(errors))
            self._emit(self.finished, load_population(self.cache_dir), errors)
        except DownloadCancelled:
            pass
        except Exception as err:
            self._emit(self.failed, str(err) or type(err).__name__)


# ----------------------------------------------------
# Main window
# ----------------------------------------------------
class ExoplanetWindow(QtWidgets.QWidget):
    """Window with the controls on the left, and the figure on the right."""

    closed = QtCore.Signal()

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.data, self.loader = None, None
        self.rows = []
        self.points = None
        self.passed = None
        self.shown = None
        self._view = None

        fonts = set(font_manager.get_font_names())
        self.rc = {'font.family': [f for f in ('Helvetica Neue', 'Segoe UI', 'Arial') if f in fonts] + ['DejaVu Sans'],
                   'font.size': 11, 'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': AXIS,
                   'xtick.color': INK2, 'ytick.color': INK2, 'mathtext.default': 'regular',
                   'axes.unicode_minus': False, 'text.usetex': False}

        self.setObjectName('window')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setWindowTitle('krithika – Exoplanet population')
        self.setStyleSheet(STYLE)
        self.resize(1240, 780)
        self.setMinimumSize(900, 560)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)
        layout.addWidget(self._build_sidebar())
        layout.addWidget(self._build_plot(), 1)

        # Wait until the user has stopped typing before drawing the figure
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.draw)
        shortcut = getattr(QtGui, 'QShortcut', None) or QtWidgets.QShortcut    # It is in QtWidgets in Qt5
        shortcut(QtGui.QKeySequence('Escape'), self).activated.connect(self._hide_tooltip)

        self._load(download=not (viewer.cache_dir / PLANETS_FILE).exists())

    # ---- Layout ----
    @staticmethod
    def _label(text, name):
        label = QtWidgets.QLabel(text)
        label.setObjectName(name)
        label.setWordWrap(True)
        return label

    def _build_sidebar(self):
        card = QtWidgets.QFrame()
        card.setObjectName('card')
        card.setFixedWidth(340)
        outer = QtWidgets.QVBoxLayout(card)
        outer.setContentsMargins(0, 16, 0, 14)
        outer.setSpacing(12)

        title = self._label('Exoplanet population', 'title')
        title.setContentsMargins(18, 0, 18, 0)
        outer.addWidget(title)

        area = QtWidgets.QScrollArea()
        area.setObjectName('sidebar')
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.panel = QtWidgets.QWidget()
        area.setWidget(self.panel)
        outer.addWidget(area, 1)
        layout = QtWidgets.QVBoxLayout(self.panel)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(6)

        def parameter(title, none=None, reverse=None):
            box, log = _ParameterBox(none), _Switch('Log')
            box.setAccessibleName(title)
            log.setAccessibleName(title + ', logarithmic scale')
            head = QtWidgets.QHBoxLayout()
            head.addWidget(self._label(title, 'section'), 1)
            if reverse is not None:
                reverse.setAccessibleName(title + ', reversed')
                reverse.setToolTip('Reverse the direction of this axis')
                reverse.toggled.connect(lambda _: self.draw())
                head.addWidget(reverse)
                head.addSpacing(8)
            head.addWidget(log)
            layout.addLayout(head)
            layout.addWidget(box)
            layout.addSpacing(8)
            box.changed.connect(lambda: self._parameter_changed(box, log))
            log.toggled.connect(lambda _: self.draw())
            return box, log

        self.reverse_x, self.reverse_y = _Switch('Reverse'), _Switch('Reverse')
        self.x, self.log_x = parameter('X axis', reverse=self.reverse_x)
        self.y, self.log_y = parameter('Y axis', reverse=self.reverse_y)
        self.color, self.log_color = parameter('Color', 'None')
        self.cmap = _ComboBox(COLORMAPS if self.viewer.cmap in COLORMAPS else [self.viewer.cmap] + COLORMAPS)
        self.cmap.setCurrentText(self.viewer.cmap)
        self.cmap.setAccessibleName('Colormap')
        self.cmap.currentIndexChanged.connect(lambda _: self.draw())
        layout.insertWidget(layout.count() - 1, self.cmap)
        self.size_, self.log_size = parameter('Size', 'None')

        self.jwst = _Switch('Mark planets observed with JWST')
        self.jwst.setChecked(bool(self.viewer.jwst))
        self.jwst.toggled.connect(lambda _: self.draw())
        layout.addWidget(self.jwst)
        layout.addSpacing(10)

        head = QtWidgets.QHBoxLayout()
        head.addWidget(self._label('Filters', 'section'), 1)
        add = QtWidgets.QPushButton('Add filter')
        add.clicked.connect(lambda: self._add_filter())
        head.addWidget(add)
        layout.addLayout(head)
        self.filter_layout = QtWidgets.QVBoxLayout()
        self.filter_layout.setSpacing(8)
        layout.addLayout(self.filter_layout)
        self.filter_note = self._label('', 'note')
        layout.addWidget(self.filter_note)
        layout.addStretch(1)

        footer = QtWidgets.QVBoxLayout()
        footer.setContentsMargins(18, 0, 18, 0)
        footer.setSpacing(8)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.updated = self._label('', 'note')
        self.update_button = QtWidgets.QPushButton('Update data')
        self.update_button.setToolTip('Download the latest tables of planets and JWST observations')
        self.update_button.clicked.connect(lambda: self._load(download=True))
        self.save_button = QtWidgets.QPushButton('Save table…')
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(lambda: self._save_table())
        footer.addWidget(self.progress)
        footer.addWidget(self.updated)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.save_button, 1)
        buttons.addWidget(self.update_button, 1)
        footer.addLayout(buttons)
        outer.addLayout(footer)
        return card

    def _build_plot(self):
        card = QtWidgets.QFrame()
        card.setObjectName('card')
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 14, 12)
        layout.setSpacing(6)

        self.heading, self.count = self._label('', 'heading'), self._label('', 'note')
        with matplotlib.rc_context(self.rc):
            self.fig = Figure(facecolor=SURFACE, layout='constrained')
            self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = _Toolbar(self.canvas, card, coordinates=False)
        self.toolbar.setIconSize(QtCore.QSize(20, 20))
        self.toolbar.setSizePolicy(QtWidgets.QSizePolicy.Policy.Maximum, QtWidgets.QSizePolicy.Policy.Fixed)

        text = QtWidgets.QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(self.heading)
        text.addWidget(self.count)
        head = QtWidgets.QHBoxLayout()
        head.addLayout(text, 1)
        head.addWidget(self.toolbar, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(head)
        layout.addWidget(self.canvas, 1)

        self.overlay = _Overlay(self.canvas)
        self.tooltip = _Tooltip(self.canvas)
        self.tooltip.linkActivated.connect(self._open_link)

        self.canvas.mpl_connect('motion_notify_event', self._on_hover)
        self.canvas.mpl_connect('button_press_event', self._on_click)
        self.canvas.mpl_connect('figure_leave_event', lambda _: None if self.tooltip.pinned else self._hide_tooltip())
        self.canvas.mpl_connect('draw_event', self._on_draw)
        return card

    # ---- Data ----
    def _load(self, download):
        """Read the data in the background, after downloading it if needed."""
        self.panel.setEnabled(self.data is not None)
        self.update_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.progress.show()
        self._set_note('Downloading…' if download else 'Reading the data…')
        if self.data is None:
            self.heading.setText('Downloading the data for the first time' if download else 'Reading the data')
            self.count.setText('This can take a minute: the table is about 85 MB. It will be saved for the next time.'
                               if download else '')
        self.loader = _Loader(self.viewer.cache_dir)
        self.loader.progress.connect(lambda name, size: self._set_note(f'Downloading {name}: {size} MB'))
        self.loader.finished.connect(self._loaded)
        self.loader.failed.connect(self._failed)
        self.loader.start(download)

    def _set_note(self, text, error=False):
        self.updated.setObjectName('error' if error else 'note')
        self.updated.style().unpolish(self.updated)
        self.updated.style().polish(self.updated)
        self.updated.setText(text)

    def _failed(self, message):
        self.progress.hide()
        self.update_button.setEnabled(True)
        self.save_button.setEnabled(self.data is not None)
        self._set_note(message, error=True)
        if self.data is None:
            self.heading.setText('The data could not be loaded')
            self.count.setText('Check your internet connection, and press “Update data” to try again.')

    def _loaded(self, data, errors):
        first = self.data is None
        self.data = data
        self.progress.hide()
        self.update_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.panel.setEnabled(True)

        self.columns = available_parameters(data)
        numeric = [c for c in self.columns if is_numeric(data, c)]
        colors = [c for c in self.columns if c in set(numeric) or data[c].nunique() <= 100]
        wanted = {self.x: self.viewer.x, self.y: self.viewer.y, self.color: self.viewer.color, self.size_: self.viewer.size}
        for box, default, log in ((self.x, 'pl_orbper', self.log_x), (self.y, 'pl_rade', self.log_y),
                                  (self.color, None, self.log_color), (self.size_, None, self.log_size)):
            columns = colors if box is self.color else numeric
            column = wanted[box] if first else box.column()
            if column is not None and column not in columns:
                errors = errors + [f'{column} is not available for this menu']
                column = default
            box.fill(columns, column)
            if first:
                self._set_log(box, log)

        if first:
            for column, operator, value in self.viewer.filters:
                if column in self.columns:
                    self._add_filter(column, operator, value)
                else:
                    errors = errors + [f'{column} is not available, so its filter is not used']
        else:
            for row in list(self.rows):
                if row.parameter.column() in self.columns:
                    row.set_data(data, self.columns)
                else:
                    self._remove_filter(row)

        self.jwst.setEnabled(data.attrs['jwst'])
        unmatched = data.attrs['jwst_unmatched']
        self.jwst.setToolTip('The JWST table is not available: press “Update data” to try again' if not data.attrs['jwst']
                             else 'From TrExoLiSTS; planned observations are not marked.'
                             + (' Not linked to one planet: ' + ', '.join(unmatched) if unmatched else ''))

        note = f'{len(data):,} planets, downloaded on ' + data.attrs['updated'].strftime('%d %b %Y, %H:%M')
        self._set_note(note + ('\n' + '\n'.join(errors) if errors else ''), error=bool(errors))
        self.draw()

    def _save_table(self):
        """Save all properties of the planets that pass the filters."""
        self.draw()    # In case a filter was changed just now
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, f'Save the table of {self.passed.sum():,} planets',
                                                        'exoplanets.csv', 'CSV files (*.csv)')
        if not path:
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            save_table(self.viewer.cache_dir, self.data, self.passed, path)
            self._set_note(f'Saved {self.passed.sum():,} planets in {path}')
        except Exception as err:
            self._set_note(f'The table could not be saved: {err}', error=True)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ---- Controls ----
    def _set_log(self, box, log):
        """Use a log scale if the parameter is positive and covers a large range (except for temperatures)."""
        column, use = box.column(), False
        numeric = column is not None and is_numeric(self.data, column)
        if numeric and not parameter_label(column).endswith('[K]'):
            values = self.data[column].dropna()
            low, high = np.percentile(values, [1, 99])
            use = bool(values.min() >= 0 and low > 0 and high / low > 20)
        log.blockSignals(True)
        log.setChecked(use)
        log.setEnabled(numeric)
        log.blockSignals(False)

    def _parameter_changed(self, box, log):
        self._set_log(box, log)
        self.draw()

    def _add_filter(self, column='pl_orbper', operator=None, value=''):
        if column not in self.columns:
            column = self.columns[0]
        row = _FilterRow(self.data, self.columns, column, operator, value)
        row.changed.connect(self.timer.start)
        row.removed.connect(self._remove_filter)
        self.rows.append(row)
        self.filter_layout.addWidget(row)
        row.value.setFocus()

    def _remove_filter(self, row):
        self.rows.remove(row)
        self.filter_layout.removeWidget(row)
        row.hide()
        row.deleteLater()
        self.timer.start()

    # ---- Figure ----
    def _scaled(self, column, log, selected):
        """Values of a parameter, normalised for the colors or the sizes.

        The range covers 1st to 99th percentiles of the plotted planets, so that a few outliers don't hide
        the variations.
        """
        values = self.data[column].to_numpy(float).copy()
        if log:
            values[~(values > 0)] = np.nan
        known = values[selected & np.isfinite(values)]
        if len(known) == 0:
            return values, None, 'neither'
        low, high = np.percentile(known, [1, 99])
        if low == high:
            low, high = known.min(), known.max()
        if low == high:
            low, high = (low / 1.1, high * 1.1) if log else (low - 0.5, high + 0.5)
        extend = {(False, False): 'neither', (True, False): 'min', (False, True): 'max', (True, True): 'both'}
        norm = LogNorm(low, high, clip=True) if log else Normalize(low, high, clip=True)
        return values, norm, extend[(bool(known.min() < low), bool(known.max() > high))]

    def draw(self):
        """Draw the figure with the current selection."""
        self.timer.stop()
        if self.data is None:
            return
        with matplotlib.rc_context(self.rc):
            self._draw()

    def _draw(self):
        data, x, y = self.data, self.x.column(), self.y.column()
        log_x, log_y = self.log_x.isChecked(), self.log_y.isChecked()
        self._hide_tooltip()

        # If the user has zoomed in, and the axes are not changed, the zoom is kept
        view, zoom = (x, y, log_x, log_y), None
        if self._view is not None and self._view[0] == view:
            # Limits are compared in the increasing order, so that the zoom is also kept when an axis is reversed
            limits = tuple(sorted(self.ax.get_xlim())), tuple(sorted(self.ax.get_ylim()))
            zoom = limits if limits != self._view[1] else None

        # ---- Selection ----
        filters = [f for f in (row.filter() for row in self.rows) if f is not None]
        self.passed = passed = filter_mask(data, filters)
        self.save_button.setToolTip(f'Save all properties of the {passed.sum():,} planets that pass the filters')
        xs, ys = data[x].to_numpy(float), data[y].to_numpy(float)
        plotted = passed & np.isfinite(xs) & np.isfinite(ys)
        if log_x:
            plotted &= xs > 0
        if log_y:
            plotted &= ys > 0

        self.fig.clear()
        self.ax = ax = self.fig.add_subplot()
        ax.set_facecolor(SURFACE)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(which='both', length=0, pad=6)
        for log, axis, name in ((log_x, ax.xaxis, 'x'), (log_y, ax.yaxis, 'y')):
            if log:
                getattr(ax, 'set_' + name + 'scale')('log')
                axis.set_major_formatter(_LogFormatter())
                axis.set_minor_formatter(_LogFormatter(labelOnlyBase=False, minor_thresholds=(2.2, 0.4)))
        ax.set_xlabel(parameter_label(x), labelpad=8)
        ax.set_ylabel(parameter_label(y), labelpad=8)

        # ---- Colors ----
        color, handles = self.color.column(), []
        colors, no_color = np.full(len(data), CATEGORIES[0], dtype=object), np.zeros(len(data), dtype=bool)
        self.cmap.setVisible(color is not None and is_numeric(data, color))
        jwst = np.zeros(len(data), dtype=bool)
        if self.jwst.isChecked() and data.attrs['jwst']:
            jwst = (data['jwst_status'] == 'Observed').to_numpy()

        def key(label, face, marker='o', size=7, edge='none'):
            return Line2D([], [], ls='none', marker=marker, ms=size, mfc=face, mec=edge, mew=0.9, label=label)

        if color is None:
            colors[jwst] = JWST_COLOR
        elif is_numeric(data, color):
            values, norm, extend = self._scaled(color, self.log_color.isChecked(), plotted)
            no_color = ~np.isfinite(values)
            if norm is not None:
                mappable = matplotlib.cm.ScalarMappable(norm, matplotlib.colormaps[self.cmap.currentText()])
                colors[~no_color] = [matplotlib.colors.to_hex(c) for c in mappable.to_rgba(values[~no_color])]
                bar = self.fig.colorbar(mappable, ax=ax, pad=0.02, aspect=38, fraction=0.05, extend=extend)
                bar.outline.set_visible(False)
                bar.ax.tick_params(which='both', length=0, pad=5)
                if self.log_color.isChecked():
                    bar.ax.yaxis.set_major_formatter(_LogFormatter())
                    bar.ax.yaxis.set_minor_formatter(_LogFormatter(labelOnlyBase=False, minor_thresholds=(2.2, 0.4)))
                bar.set_label(parameter_label(color), labelpad=8)
        else:
            # Colors are given according to the whole table, so that they don't change with the filters
            names = data[color]
            no_color = names.isna().to_numpy()
            common = list(names.value_counts().index[:len(CATEGORIES)])
            colors[:] = OTHER
            for name, c in zip(common, CATEGORIES):
                members = (names == name).to_numpy()
                colors[members] = c
                if (members & plotted).any():
                    handles.append(key(str(name), c))
            if (plotted & ~no_color & ~names.isin(common).to_numpy()).any():
                handles.append(key('Other', OTHER))
        colors[no_color] = MISSING
        if (no_color & plotted).any():
            handles.append(key('No value for color', SURFACE, edge=INK2, size=6))
        if (jwst & plotted).any():
            handles.append(key(f'Observed with JWST ({(jwst & plotted).sum():,})',
                               JWST_COLOR if color is None else SURFACE, 'h', 10, INK))

        # ---- Sizes ----
        size, areas, size_handles = self.size_.column(), np.full(len(data), AREA), []
        if size is not None:
            values, norm, _ = self._scaled(size, self.log_size.isChecked(), plotted)
            areas[:] = MIN_AREA
            if norm is not None:
                def area(v):
                    return MIN_AREA + (MAX_AREA - MIN_AREA) * np.asarray(norm(v), dtype=float)
                known = np.isfinite(values)
                areas[known] = area(values[known])
                for v in norm.inverse(np.array([0., 0.5, 1.])):
                    size_handles.append(key(f'{float(f"{v:.2g}"):g}', '#a9b0bd', size=np.sqrt(area(v))))
            if (~np.isfinite(values) & plotted).any():
                size_handles.append(key('No value (smallest)', '#a9b0bd', size=np.sqrt(MIN_AREA)))
        areas[jwst] = areas[jwst] * 1.3 + (45. if size is None else 25.)

        # ---- Points ----
        # Large points are drawn first, so that they don't cover the small ones
        groups = [(plotted & ~jwst & no_color, 'o', 0.9, INK2, 0.5, 2), (plotted & ~jwst & ~no_color, 'o', 0.75, 'white', 0.4, 3),
                  (plotted & jwst, 'h', 0.95, INK, 0.9, 4)]
        for group, marker, alpha, edge, width, order in groups:
            i = np.flatnonzero(group)
            i = i[np.argsort(-areas[i], kind='stable')]
            if len(i):
                face = [SURFACE if n and marker == 'o' else c for c, n in zip(colors[i], no_color[i])]
                ax.scatter(xs[i], ys[i], s=areas[i], c=face, marker=marker, alpha=alpha, edgecolors=edge, linewidths=width,
                           zorder=order)

        legend = {'frameon': False, 'handletextpad': 0.3, 'columnspacing': 1.4, 'fontsize': 10.5, 'labelcolor': INK2,
                  'borderaxespad': 0.3}
        # The legend for colors can be wide, so it uses the full width of the figure
        if handles:
            self.fig.legend(handles=handles, loc='outside upper left', ncols=len(handles), **legend)
        if size_handles:
            ax.legend(handles=size_handles, loc='lower left', bbox_to_anchor=(0, 1.01), ncols=len(size_handles),
                      title='Size: ' + parameter_label(size), alignment='left', **legend)

        # ---- Text ----
        self.heading.setText(parameter_label(y, unit=False) + ' vs ' + parameter_label(x, unit=False))
        text = [f'{plotted.sum():,} of {len(data):,} planets plotted']
        if (~passed).any():
            text.append(f'{(~passed).sum():,} removed by filters')
        if (passed & ~plotted).any():
            reason = 'no value on these axes' if not (log_x or log_y) else 'no (positive) value for these axes'
            text.append(f'{(passed & ~plotted).sum():,} with {reason}')
        self.count.setText('  ·  '.join(text))
        self.filter_note.setText('' if self.rows else 'Showing all planets. Add filters to select some of them.')
        if self.rows:
            self.filter_note.setText('Planets must pass all filters. Those without a value are removed.')

        index = np.flatnonzero(plotted)
        self.points = index, np.column_stack([xs[index], ys[index]]), np.sqrt(areas[index]) / 2
        if len(index) == 0:
            ax.text(0.5, 0.5, 'No planets match this selection', transform=ax.transAxes, ha='center', color=INK2)

        # Home button goes back to the full range, even if the zoom is kept
        self._view = view, (ax.get_xlim(), ax.get_ylim())
        for limits in (self._view[1], zoom):
            if limits is not None:
                ax.set_xlim(limits[0][::-1] if self.reverse_x.isChecked() else limits[0])
                ax.set_ylim(limits[1][::-1] if self.reverse_y.isChecked() else limits[1])
                if limits is self._view[1]:
                    self.toolbar.update()
                self.toolbar.push_current()
        self.canvas.draw_idle()

    # ---- Hover ----
    def _hide_tooltip(self):
        self.shown = None
        self.tooltip.hide()
        self.tooltip.set_pinned(False)
        self.overlay.set_point(None)

    def _positions(self):
        """Position (in the coordinates of the widget) and radius of the points."""
        _, positions, radii = self.points
        ratio = self.canvas.device_pixel_ratio
        pixels = self.ax.transData.transform(positions) / ratio
        return pixels[:, 0], self.canvas.height() - pixels[:, 1], radii * self.fig.dpi / 72 / ratio

    def _closest(self, event):
        """The planet under the mouse (index in the plotted planets), or ``None``."""
        if self.points is None or event.inaxes is not self.ax or len(self.points[0]) == 0:
            return None
        x, y, radii = self._positions()
        ratio = self.canvas.device_pixel_ratio
        distance = np.hypot(x - event.x / ratio, y - self.canvas.height() + event.y / ratio)
        near = np.flatnonzero(distance <= np.maximum(radii, 10))
        return near[np.argmin(distance[near])] if len(near) else None

    def _on_hover(self, event):
        """Show the properties of the closest planet to the mouse, unless the window of another planet is pinned."""
        if self.tooltip.pinned:
            return
        i = self._closest(event) if event.button is None else None
        if i is None:
            self._hide_tooltip()
        elif i != self.shown:
            self._show_tooltip(i)

    def _on_click(self, event):
        """Keep the window open for the planet that is clicked on; a click anywhere else closes it."""
        if self.toolbar.mode:    # The mouse is used to zoom or to move the figure
            if not self.tooltip.pinned:
                self._hide_tooltip()
            return
        i = self._closest(event) if event.button == 1 else None
        self._hide_tooltip()
        if i is not None:
            self.tooltip.set_pinned(True)
            self._show_tooltip(i)

    def _on_draw(self, event):
        """Move the window with the planet when the figure is zoomed or resized."""
        if self.shown is not None and not self.canvas.is_saving():
            if self.tooltip.pinned:
                self._place_tooltip()
            else:
                self._hide_tooltip()

    def _show_tooltip(self, i):
        self.shown = i
        self.tooltip.setText(self._describe(self.points[0][i]))
        self.tooltip.adjustSize()
        self._place_tooltip()

    def _place_tooltip(self):
        x, y, radius = (float(v[self.shown]) for v in self._positions())
        box = self.ax.bbox
        ratio = self.canvas.device_pixel_ratio
        if not (box.x0 <= x * ratio <= box.x1 and box.y0 <= (self.canvas.height() - y) * ratio <= box.y1):
            self._hide_tooltip()    # The planet is not in the figure anymore
            return
        self.overlay.setGeometry(self.canvas.rect())
        self.overlay.set_point((x, y, radius))
        width, height = self.tooltip.width(), self.tooltip.height()
        left = x + 18 if x + 18 + width < self.canvas.width() else x - 18 - width
        top = min(max(y - height / 2, 4), self.canvas.height() - height - 4)
        self.tooltip.move(int(max(left, 4)), int(max(top, 4)))
        self.tooltip.raise_()
        self.tooltip.show()

    def _open_link(self, link):
        if link == 'close':
            self._hide_tooltip()
        else:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromEncoded(link.encode()))

    def _describe(self, row):
        """Text of the hover window: first the plotted parameters, then general properties and links."""
        data = self.data
        plotted = [c for c in (self.x.column(), self.y.column(), self.color.column(), self.size_.column()) if c is not None]
        plotted = list(dict.fromkeys(plotted))
        others = [c for c, same in TOOLTIP_COLUMNS.items()
                  if c in data and not {c, *same} & set(plotted) and data[c].notna().iat[row]]

        def link(url, text):
            return f'<a href="{escape(url)}" style="color:{ACCENT}; text-decoration:none">{escape(text)}</a>'

        def line(name, value, weight=400):
            return (f'<tr><td style="color:{INK2}; padding-right:14px">{escape(name)}</td>'
                    f'<td style="font-weight:{weight}">{value}</td></tr>')

        def properties(columns, weight):
            return ''.join(line(parameter_label(c, unit=False), escape(format_value(data, row, c)), weight) for c in columns)

        gap = '<tr><td colspan="2" style="font-size:4px">&nbsp;</td></tr>'
        name = str(data['pl_name'].iat[row])
        close = f'<a href="close" style="color:{INK2}; text-decoration:none">✕</a>' if self.tooltip.pinned else ''
        text = (f'<table width="100%" cellspacing="0" cellpadding="0"><tr><td style="font-size:15px; font-weight:600">'
                f'{escape(name)}</td><td align="right">{close}</td></tr></table>')
        text += '<table cellspacing="0" cellpadding="1" style="margin-top:4px; white-space:nowrap">'
        text += properties(plotted, 600) + gap + properties(others, 400)
        if data.attrs['jwst'] and data['jwst_status'].notna().iat[row]:
            text += gap
            if data['jwst_status'].iat[row] == 'Planned':
                text += line('JWST', 'Planned')
            else:
                for mode in data['jwst_modes'].iat[row].split('; '):
                    mode, programs = mode.split(': ')
                    links = ', '.join(link(PROGRAM_PAGE + quote(p), p) for p in programs.split(', '))
                    text += line('JWST ' + mode, 'Program ' + links)
        text += gap + '<tr><td colspan="2">' + link(PLANET_PAGE + quote(name), 'NASA Exoplanet Archive page') + '</td></tr>'
        if not self.tooltip.pinned:
            text += f'<tr><td colspan="2" style="color:{MUTED}; font-size:11px">Click on the planet to keep this open</td></tr>'
        return text + '</table>'

    def closeEvent(self, event):
        if self.loader is not None:
            self.loader.cancelled.set()
        self.timer.stop()
        super().closeEvent(event)
        self.closed.emit()


def _running_in_ipython():
    """Whether IPython is already running the Qt event loop (``%gui qt``)."""
    if 'IPython' not in sys.modules:
        return False
    shell = sys.modules['IPython'].get_ipython()
    return str(getattr(shell, 'active_eventloop', None) or '').startswith('qt')


def open_window(viewer):
    """Open the window for an ExoplanetViewer, and wait until it is closed."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        if hasattr(Qt, 'AA_EnableHighDpiScaling'):    # Qt5 only: this is always on in Qt6
            QtWidgets.QApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling)
        app = QtWidgets.QApplication(['krithika'])
    viewer._app = app
    viewer.window = ExoplanetWindow(viewer)
    viewer.window.show()
    viewer.window.raise_()
    viewer.window.activateWindow()
    if not _running_in_ipython():
        loop = QtCore.QEventLoop()
        viewer.window.closed.connect(loop.quit)
        getattr(loop, 'exec', getattr(loop, 'exec_', None))()
