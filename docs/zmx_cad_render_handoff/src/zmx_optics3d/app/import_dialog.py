"""'부품 가져오기' 창 (v0.18 AC-3·AC-11a): 부품 하나의 ZMX·STEP·PDF 칸을 고르고 확인한다.

- 칸마다 경로 칸, "찾아보기…", "비우기". 폴더에 하나뿐인 파일로 채운 칸(`PartFiles.guessed`)은 "(추정)"을 붙인다
- 파일을 고르면 **빈 칸만** 같은 폴더에서 채운다(사용자가 "비우기"로 비운 칸은 다시 채우지 않는다)(`placement.suggest_files` — ZMX↔STEP은 같은 이름, 없으면 하나뿐인 파일,
  PDF는 같은 이름일 때만). 끌어 놓기·메뉴가 같은 창을 쓴다
- 확인은 ZMX나 STEP이 있을 때만 켜진다. PDF만 있으면 "PDF는 ZMX 또는 STEP과 함께만 가져올 수 있습니다". `.sldprt`·없는 파일·
  칸에 맞지 않는 형식은 오류 문구를 보이고 확인을 막는다
- PDF는 경로만 넘긴다(읽지 않는다 — v0.19 LLM 양식이 쓴다)
"""

from __future__ import annotations

from pathlib import Path

from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from zmx_optics3d.app.placement import PDF_SUFFIXES, ZMX_SUFFIXES, PartFiles, PlacementError, suggest_files
from zmx_optics3d.io.step_reader import is_step_file, unsupported_reason

SLOTS = (("zmx", "ZMX"), ("step", "STEP"), ("pdf", "PDF"))
FILTERS = {
    "zmx": "Zemax 처방 (*.zmx *.ZMX);;모든 파일 (*)",
    "step": "STEP (*.step *.stp *.STEP *.STP);;모든 파일 (*)",
    "pdf": "PDF (*.pdf *.PDF);;모든 파일 (*)",
}
PDF_ONLY_MESSAGE = "PDF는 ZMX 또는 STEP과 함께만 가져올 수 있습니다"
GUESSED_LABEL = "(추정)"


def slot_of(path) -> str | None:
    """파일 확장자 → 칸 이름("zmx"·"step"·"pdf"), 모르면 None."""
    suffix = Path(path).suffix.lower()
    if suffix in ZMX_SUFFIXES:
        return "zmx"
    if is_step_file(path):
        return "step"
    return "pdf" if suffix in PDF_SUFFIXES else None


class PartImportDialog(QDialog):
    def __init__(self, seed: PartFiles | None = None, parent=None, start_dir: str = ""):
        super().__init__(parent)
        self.setWindowTitle("부품 가져오기")
        self.start_dir = start_dir
        self.fields: dict[str, QLineEdit] = {}
        self.guess_labels: dict[str, QLabel] = {}
        self._guessed: set[str] = set()
        self._cleared: set[str] = set()  # "비우기"로 비운 칸 — 다른 칸을 골라도 다시 제안하지 않는다
        grid = QGridLayout()
        for row, (key, title) in enumerate(SLOTS):
            field = QLineEdit()
            field.textEdited.connect(lambda _text, key=key: self._edited(key))
            browse = QPushButton("찾아보기…")
            browse.clicked.connect(lambda _checked=False, key=key: self.browse(key))
            clear = QPushButton("비우기")
            clear.clicked.connect(lambda _checked=False, key=key: self.clear_slot(key))
            guess = QLabel("")
            grid.addWidget(QLabel(title), row, 0)
            grid.addWidget(field, row, 1)
            grid.addWidget(guess, row, 2)
            grid.addWidget(browse, row, 3)
            grid.addWidget(clear, row, 4)
            self.fields[key], self.guess_labels[key] = field, guess
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(grid)
        layout.addWidget(self.message)
        layout.addWidget(self.buttons)
        seed = seed or PartFiles()
        for key, _ in SLOTS:
            self.set_slot(key, getattr(seed, key), guessed=key in seed.guessed)

    @property
    def ok_button(self) -> QPushButton:
        return self.buttons.button(QDialogButtonBox.Ok)

    def set_slot(self, key: str, path, guessed: bool = False) -> None:
        """칸 하나를 채우거나(path) 비운다(None)."""
        self.fields[key].setText("" if path is None else str(path))
        self._guessed.discard(key)
        if guessed and path is not None:
            self._guessed.add(key)
        self.guess_labels[key].setText(GUESSED_LABEL if key in self._guessed else "")
        self._validate()

    def clear_slot(self, key: str) -> None:
        """"비우기": 칸을 비우고 다시 제안하지 않는다."""
        self.set_slot(key, None)
        self._cleared.add(key)

    def _edited(self, key: str) -> None:
        self._guessed.discard(key)  # 손으로 고친 칸은 추정이 아니다
        self.guess_labels[key].setText("")
        self._validate()

    def _path(self, key: str) -> Path | None:
        text = self.fields[key].text().strip()
        return Path(text) if text else None

    def files(self) -> PartFiles:
        return PartFiles(self._path("zmx"), self._path("step"), self._path("pdf"), frozenset(self._guessed))

    def choose(self, key: str, path) -> None:
        """칸에 파일을 넣고, 같은 폴더에서 빈 칸을 채운다(찾아보기와 같은 길)."""
        path = Path(path)
        self.set_slot(key, path)
        self._cleared.discard(key)
        try:
            suggested = suggest_files(path, self.files())
        except PlacementError:
            return  # 형식 오류는 `_validate`가 칸 문구로 알린다
        for other, _ in SLOTS:
            if self._path(other) is None and other not in self._cleared and getattr(suggested, other) is not None:
                self.set_slot(other, getattr(suggested, other), guessed=other in suggested.guessed)

    def browse(self, key: str) -> None:
        start = str(self._path(key).parent) if self._path(key) is not None else self.start_dir
        path, _ = QFileDialog.getOpenFileName(self, f"{dict(SLOTS)[key]} 고르기", start, FILTERS[key])
        if path:
            self.choose(key, path)

    def problems(self) -> list[str]:
        """확인을 막는 문제(없으면 빈 목록)."""
        files = self.files()
        problems = []
        for key, title in SLOTS:
            path = getattr(files, key)
            if path is None:
                continue
            reason = unsupported_reason(path)
            if reason:
                problems.append(f"{title}: {reason} — {path.name}")
            elif slot_of(path) != key:
                problems.append(f"{title} 칸에 맞지 않는 파일: {path.name}")
            elif not path.is_file():
                problems.append(f"{title}: 파일이 없습니다 — {path}")
        if files.zmx is None and files.step is None:
            problems.append(PDF_ONLY_MESSAGE if files.pdf is not None else "ZMX 또는 STEP을 고르세요")
        return problems

    def _validate(self) -> None:
        if not hasattr(self, "buttons"):
            return
        problems = self.problems()
        self.message.setText("\n".join(problems))
        self.ok_button.setEnabled(not problems)
