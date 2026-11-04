import socket

import pytest

from zmx_optics3d.tools.manual_import import (
    CONFLICT,
    EXISTING,
    IMPORTED,
    REJECTED,
    REPLACED,
    ImportItem,
    import_files,
    infer_part,
    main,
    manifest_path,
    read_manifest,
)

STEP_BYTES = b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('synthetic'),'2;1');\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"
ZMX_TEXT = "VERS 190000 1 0\nMODE SEQ\nNAME synthetic\nUNIT MM X W X CM MR CPMM\n"
CATEGORY = "Optomechanics/Lens_Tubes"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """가져오기 도구는 네트워크를 쓰지 않는다 — 소켓 연결을 모두 막는다."""

    def refuse(*args, **kwargs):
        raise AssertionError("manual_import가 네트워크 연결을 시도했다")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def dirs(tmp_path):
    src = tmp_path / "downloads"
    src.mkdir()
    return src, tmp_path / "library", tmp_path / "cache" / "pages"


def _write(path, data):
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


@pytest.mark.analytic
def test_infer_part_strips_download_suffixes():
    assert infer_part("SM1L10-Step.step") == "SM1L10"
    assert infer_part("AC254-100-A-Zemax(ZMX).zmx") == "AC254-100-A"
    assert infer_part("LA1509-A_ZMX.zmx") == "LA1509-A"
    assert infer_part("CP33_M.stp") == "CP33_M"
    assert infer_part("step.step") == "step"  # 전부 잘라내지는 않는다


@pytest.mark.analytic
def test_valid_files_land_in_library_layout_with_manifest(dirs):
    src, library, pages = dirs
    items = [
        ImportItem(_write(src / "SM1L10-Step.stp", STEP_BYTES), CATEGORY),
        ImportItem(_write(src / "AC254-100-A-Zemax(ZMX).zmx", ZMX_TEXT.encode("utf-16")), "Optics/Achromatic_Doublets"),
        ImportItem(_write(src / "SM1L10 page.html", "<!DOCTYPE html><html><body>SM1L10</body></html>"), "", "SM1L10"),
        ImportItem(_write(src / "SM1L10.pdf", b"%PDF-1.7\n%synthetic\n"), CATEGORY, "SM1L10"),
    ]
    results = import_files(library, "thorlabs", items, pages_root=pages)
    assert [r.status for r in results] == [IMPORTED] * 4, [r.message for r in results]

    step = library / "thorlabs" / "Optomechanics" / "Lens_Tubes" / "SM1L10" / "SM1L10.step"
    zmx = library / "thorlabs" / "Optics" / "Achromatic_Doublets" / "AC254-100-A" / "AC254-100-A.zmx"
    assert step.read_bytes() == STEP_BYTES
    assert zmx.read_bytes() == ZMX_TEXT.encode("utf-16")
    assert (pages / "thorlabs" / "SM1L10" / "SM1L10 page.html").is_file()
    assert (pages / "thorlabs" / "SM1L10" / "SM1L10.pdf").is_file()
    assert not list(library.rglob("*.partial"))

    rows = read_manifest(manifest_path(library, "thorlabs"))
    assert len(rows) == 4
    by_source = {r["SourceName"]: r for r in rows}
    assert by_source["SM1L10-Step.stp"]["TargetPath"] == "thorlabs/Optomechanics/Lens_Tubes/SM1L10/SM1L10.step"
    assert by_source["SM1L10 page.html"]["TargetPath"] == "pages/thorlabs/SM1L10/SM1L10 page.html"
    assert all(r["Status"] == IMPORTED and len(r["Sha256"]) == 64 for r in rows)
    assert not any(":" in r["TargetPath"] for r in rows)  # 절대 경로 없음


@pytest.mark.analytic
@pytest.mark.parametrize(
    "name, data, reason",
    [
        ("FAKE.step", "solid synthetic\nendsolid\n" * 3, "ISO-10303-21"),
        ("LOGIN.step", "<!DOCTYPE html><html>sign in to download</html>", "HTML"),
        ("FAKE.zmx", "this is not a lens file at all, no header\n", "VERS"),
        ("TINY.zmx", "VERS 1\n", "작다"),
        ("NOTPDF.pdf", "<html></html>", "%PDF-"),
        ("PART.sldprt", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 40, "확장자"),
    ],
)
def test_signature_failures_are_rejected_and_not_copied(dirs, name, data, reason):
    src, library, pages = dirs
    (result,) = import_files(library, "thorlabs", [ImportItem(_write(src / name, data), CATEGORY)], pages_root=pages)
    assert result.status == REJECTED and reason in result.message
    assert result.target == ""
    copied = [p for p in library.rglob("*") if p.is_file() and p.name != "manual_import_manifest.csv"]
    assert copied == [] and not pages.exists()
    (row,) = read_manifest(manifest_path(library, "thorlabs"))
    assert row["Status"] == REJECTED and row["SourceName"] == name


@pytest.mark.analytic
def test_reimport_is_idempotent_and_conflicts_are_not_overwritten(dirs):
    src, library, pages = dirs
    source = _write(src / "SM1L10.step", STEP_BYTES)
    item = ImportItem(source, CATEGORY)
    assert import_files(library, "thorlabs", [item], pages_root=pages)[0].status == IMPORTED
    assert import_files(library, "thorlabs", [item], pages_root=pages)[0].status == EXISTING

    changed = _write(src / "SM1L10-STEP.step", STEP_BYTES + b"/* revised */\n")
    target = library / "thorlabs" / "Optomechanics" / "Lens_Tubes" / "SM1L10" / "SM1L10.step"
    conflict = import_files(library, "thorlabs", [ImportItem(changed, CATEGORY)], pages_root=pages)[0]
    assert conflict.status == CONFLICT and target.read_bytes() == STEP_BYTES
    replaced = import_files(library, "thorlabs", [ImportItem(changed, CATEGORY)], pages_root=pages, overwrite=True)[0]
    assert replaced.status == REPLACED and target.read_bytes() == changed.read_bytes()

    rows = read_manifest(manifest_path(library, "thorlabs"))
    assert sorted(r["Status"] for r in rows) == [EXISTING, REPLACED]  # 원본 이름별로 최신 판정 한 줄


@pytest.mark.analytic
def test_bad_category_and_part_names_are_rejected(dirs):
    src, library, pages = dirs
    step = _write(src / "A.step", STEP_BYTES)
    for category in ("", "../outside", "C:/abs", "a/../../b"):
        (res,) = import_files(library, "coherent", [ImportItem(step, category)], pages_root=pages)
        assert res.status == REJECTED, category
    (res,) = import_files(library, "coherent", [ImportItem(step, "Lasers", " .. ")], pages_root=pages)
    assert res.status == REJECTED
    with pytest.raises(ValueError, match="제조사"):
        import_files(library, "newport", [ImportItem(step, "Lasers")], pages_root=pages)
    assert not (library.parent / "outside").exists()


@pytest.mark.analytic
def test_cli_batch_list_dry_run_and_exit_code(dirs, capsys):
    src, library, pages = dirs
    _write(src / "SM1L10-Step.step", STEP_BYTES)
    _write(src / "FAKE.step", "not a step file, plain text only\n")
    batch = src / "batch.csv"
    batch.write_text("path,category,part\nSM1L10-Step.step,Optomechanics/Lens_Tubes,\nFAKE.step,Optomechanics/Lens_Tubes,FAKE\n",
                     encoding="utf-8")
    common = ["--vendor", "thorlabs", "--library", str(library), "--pages-root", str(pages), "--list", str(batch)]

    assert main(common + ["--dry-run"]) == 1  # 거부가 하나 있으면 1
    assert not library.exists()  # dry run은 아무것도 쓰지 않는다
    assert "(dry run)" in capsys.readouterr().out

    assert main(common) == 1
    assert (library / "thorlabs" / "Optomechanics" / "Lens_Tubes" / "SM1L10" / "SM1L10.step").is_file()
    statuses = {r["PartNumber"]: r["Status"] for r in read_manifest(manifest_path(library, "thorlabs"))}
    assert statuses == {"SM1L10": IMPORTED, "FAKE": REJECTED}

    batch.write_text("path,category\nSM1L10-Step.step,Optomechanics/Lens_Tubes\n", encoding="utf-8")
    assert main(common) == 0
