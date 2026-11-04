# MANIFEST — zmx_optics3d STEP·배치·3D 렌더링 참조 묶음

- 원본 저장소: https://github.com/Myungsam/zmx_optics3d (로컬 `C:\dev\zmx_optics3d`)
- 커밋: 07097b8 (태그 v1.2.0, 2026-10-15). 모든 복사본은 `git show 07097b8:<원본 경로>` 출력과 바이트 단위로 같다(수정·헤더 삽입 없음).
- 대조: `sha256sum <묶음 내 경로>` 가 아래 sha256과 같아야 한다.
- 역할: core = STEP·메시·씬·배치·뷰포트의 주 모듈 / dep = core가 import하는 보조 모듈·설정 / test = 관련 시험 / fixture-gen = 합성 STEP·메시를 만드는 시험 헬퍼와 conftest / pointer-only = 복사하지 않고 함수·행 범위만 안내(§2)

## 1. 복사본 (46개, 묶음 내 경로 = 원본 경로)

| 역할 | 경로 | sha256 | 행 |
|---|---|---|---|
| core | `src/zmx_optics3d/app/background_import.py` | `7448d0ed584e902bd22e52d369a4c534709503358b1bb7e3848a5861cf38530e` | 536 |
| core | `src/zmx_optics3d/app/import_dialog.py` | `6d08cbc60905093d07ce233758a2beb7b010cbdb2ed7c6f4545eccf777a0c2d7` | 159 |
| core | `src/zmx_optics3d/app/mesh_child.py` | `96520722ddea60999990c4e0a2f12039497131652721e05e5092c6457aeb3205` | 166 |
| core | `src/zmx_optics3d/app/placement.py` | `46cce910efa7b3a5207e7529865aa9d0f24bac5549e3dee6806440b889531d2d` | 945 |
| core | `src/zmx_optics3d/geometry/collision.py` | `30a09d7bf736bc2ee7e1dac5e693174425d10aed82fb5dc720810c4ecd2691b9` | 944 |
| core | `src/zmx_optics3d/geometry/mesh_body.py` | `440a3fb49f5235a6661e53629061db921e57c61dbed327f5d5a45bf33527ff66` | 134 |
| core | `src/zmx_optics3d/geometry/mesh_bvh.py` | `657acade2e71a792cf1298c8950de621bbe228ead7f57ae07fcbafe1d2c32754` | 311 |
| core | `src/zmx_optics3d/geometry/pose.py` | `7ea4dce4cc4c4b583b5cb05bd590a6489863d6acc73063110df4a2f5a8c69baa` | 113 |
| core | `src/zmx_optics3d/geometry/solids.py` | `c9204d9f014632d6871cc12a9d744ffa40d502dee67aca2e6d612cde93dd6551` | 280 |
| core | `src/zmx_optics3d/io/step_reader.py` | `7f4e462d9e586323199711ec5473d84e5ad8f1cb147f3878ac7e74d530d4b0c2` | 765 |
| core | `src/zmx_optics3d/scene/assembly.py` | `cf86c6c74f66f1a07778c8324a4a86dda5ac835e7f8a3fac586160da5cf6191b` | 171 |
| core | `src/zmx_optics3d/scene/component.py` | `c4c1dd8ed90ad800c4a612bc46493b781de4a5874d5e454a9bc352d35fab00ef` | 169 |
| core | `src/zmx_optics3d/scene/mechanical.py` | `9fabc3985bc60ae1b6d866e25cb0face0f0083d4b5086409f851e24152525d52` | 565 |
| core | `src/zmx_optics3d/scene/scene.py` | `eb96351f38b2b70e1d0a4e92106a7b97c537b51b9208180e2e9404085e9b62c1` | 317 |
| core | `src/zmx_optics3d/viz/gizmo.py` | `91ff5d430fac1b59b4f890418965714d5059a6511b9f45dd28b58b3e84564469` | 204 |
| core | `src/zmx_optics3d/viz/viewport3d.py` | `c2497067ac4a48bf43b30caa408b32b8f3833f8ef2f0000ceae1d2aaa2f9c682` | 568 |
| dep | `pyproject.toml` | `4ac1c4b4a443f30fac7f21156a5139d357ea3380a5f9861fc6161fdd5f84074c` | 45 |
| dep | `src/zmx_optics3d/geometry/apertures.py` | `5e1a98538e1d04720c1c4a9db8efe3e7c15d636acf03ab5f2a0a5d2d022fa970` | 34 |
| dep | `src/zmx_optics3d/geometry/asphere_fit.py` | `8edbf75fab72f4c43ba33e29097fbcbf70a3a790b0dab11bd8fef8670447ac53` | 159 |
| dep | `src/zmx_optics3d/geometry/faces.py` | `505ecaf5912f87f5d46a5563dba2172cc1db4d91b184ac50b6692856c06fc5cf` | 1187 |
| dep | `src/zmx_optics3d/io/settings.py` | `5b58fb7272dcd8b2d13e85f6b17a739205d7f1dd08ae50f58ebfcd168d55f00d` | 435 |
| dep | `src/zmx_optics3d/jitcache.py` | `4d85cef730cc43a5660aa366fa57b40be37b5291b6adceb483be1033c3ddc673` | 173 |
| dep | `src/zmx_optics3d/jitconfig.py` | `d3b9fb3ee96052e56e2e282b0de52095631180c80e6e52f999f768e6dba6aed3` | 48 |
| dep | `src/zmx_optics3d/scene/observation.py` | `1f41b2117d7442b7550bafd4e29ec0776a4cd24815cb92d6528187508bf99a48` | 43 |
| dep | `src/zmx_optics3d/scene/prescription.py` | `9a595f0d16b5e4bb1b15d2a201ecb1e690365819f0839799d2c430de75a3f28d` | 88 |
| dep | `src/zmx_optics3d/scene/step_align.py` | `adf4a82143b3ddb55a050b3efddd3efbfc7f4eaee95665233ec41fb23dc15399` | 594 |
| fixture-gen | `tests/conftest.py` | `f34e6cdfad56f2d7c625df29918c8e6c1b5b09ac6e35ebc719497cba25beae32` | 255 |
| fixture-gen | `tests/lens_steps.py` | `4a0036ca65784d8e281fb4cfff20b26de44b167d17b4fb99e46484a8d8d02d61` | 181 |
| fixture-gen | `tests/mesh_child_double.py` | `b03a5cb76adb4d76fdf7801e158811aa3f3653ba8129ee49e4b734ac67c31450` | 71 |
| fixture-gen | `tests/mesh_shapes.py` | `1180805229e3a71e1da9efcdf91d4c9684b577a707dfddcc5332e6e707ae3ffc` | 38 |
| test | `tests/test_assembly.py` | `9a6714c2400f5b07406746fb4dd68414c9fe0216020cc0e0bd23f2466e6c9b29` | 187 |
| test | `tests/test_background_import.py` | `c714f5a5ca2fadb3c2fdd07e7519287b05f925977d4d82380793ea38b54cf38b` | 377 |
| test | `tests/test_coarse_import.py` | `b4f84bcbbe7ba0cda0d697440069727ce2b0558f77047862e4cb14eee10d4016` | 537 |
| test | `tests/test_collision.py` | `bc95bcb66ccdb17ee752bd3c5fa66fd0b7cc4d71a12437ab10a0dce3fbb6eab1` | 564 |
| test | `tests/test_collision_perf.py` | `4eb58cdbd3fa5442679c172111237dbd2b91da15a1b7cf2d8d92b9470ce3684e` | 85 |
| test | `tests/test_gizmo.py` | `e3476e3a0e442ac0b1f73fdaddf7f018accc7f0366497c54efcc5e6b82f03c29` | 89 |
| test | `tests/test_import_dialog.py` | `c8bd5e6786e654e86a675a0f6fba6513058857abb394e68d9dff56e2156bab49` | 332 |
| test | `tests/test_layering.py` | `42e40ea509de305ee7b8adf7e21d77c1a7280d735e2c878e72b04aed667e6618` | 161 |
| test | `tests/test_manual_import.py` | `00c938394f61755ce665844d47952fbb465515391aa751627f48d40247d94e47` | 161 |
| test | `tests/test_mesh_bvh.py` | `f0bd67e0e18d844be1e497ed904dd3abc99cdc8604dac0c92c1897d655c30623` | 197 |
| test | `tests/test_mesh_face.py` | `341d3905318314ad24e5790ea7a5c53d48122032d3ec20833f406b08482c73f3` | 464 |
| test | `tests/test_step_align.py` | `e8811b00db0ddff6ed0724b32d16cd4eda481bf579efcd86c3736cdb6f4a12b9` | 342 |
| test | `tests/test_step_reader.py` | `fffe2ba6148bc82aa4c072d3782a19e8fb48f06313f8f2980a362a9f7d82afcb` | 368 |
| test | `tests/test_step_recovery.py` | `dfb74a591e37ab0f243bae46e140ec253c01a0b4b236b50752e4a290f119be13` | 202 |
| test | `tests/test_view_scene.py` | `da79e82e48cfd46d1c0db6d980926a1a4d7782dd4b76b983d131f061e691fd46` | 99 |
| test | `tests/test_viz.py` | `923a440ac54ed4898918365662a3f272887bf200a57e1ad15fc0a03df5d61d47` | 259 |

## 2. pointer-only (복사하지 않음 — FEATURE-GUIDE-ko.md가 함수·행 범위로 안내)

| 역할 | 원본 경로 | 행 | 이유 | 관련 함수·행 (@07097b8) |
|---|---|---|---|---|
| pointer-only | `src/zmx_optics3d/app/main_window.py` | 3416 | 뷰포트·배치·드래그 연결이 추적·빔·공차·관측면·LLM·카탈로그 UI와 한 클래스에 섞여 있다 | `_build_viewport` 501–511, `_new_placement` 1605–1612, `select_item` 1700(`gizmo.attach` 1738), `refresh_preview` 1782, `import_parts_in_background` 1841, `_import_finished` 1882, `_place_loaded` 1965, `_gizmo_drag` 2499, `_gizmo_release` 2502, `_refresh_overlap_marks` 2578, `compile_scene` 2613, `body_entries` 2707 |
| pointer-only | `src/zmx_optics3d/app/panels.py` | 155 | 경고·결과 도크가 `analysis.vignetting`·`trace.eventlog`를 import한다 | `WARN_COLLISION` 26, `WARN_COARSE` 29, `collect_warnings` 60, `WarningPanel` 81 |
| pointer-only | `src/zmx_optics3d/io/scene_io.py` | 874 | 씬 JSON이 ZMX 파서·광원·코팅·광학 사양 직렬화와 섞여 있다 | 형식 설명 1–41(v3 `"enabled"` 2–7), `SEAT_REF` 123, `_item_to_dict` 615, `_item_from_dict` 664, `attach_body` 709–717, `scene_from_dict` 823 |
| pointer-only | `src/zmx_optics3d/scene/compile.py` | 514 | 추적 엔진 입력 패킹(재질·코팅·격자 표)이다 | `P_APERTURE` 67, `PackedGeometry` 85, `PackedScene` 121, `compile_scene` 464 |
| pointer-only | `src/zmx_optics3d/io/import_report.py` | 194 | ZMX·도면·PDF 가져오기 리포트다(재질 카탈로그·처방 변환 import) | `ImportProblem` 42, `ImportReport` 48, `import_zmx` 105, `cross_check_problems` 185 |
| pointer-only | `src/zmx_optics3d/io/zmx_parser.py` | 210 | ZMX 처방 파서다(렌즈 외경 MEMA용, 이 기능의 핵심 아님) | `ZmxParseError` 39, `parse_zmx_text` 82, `parse_zmx` 208 |
| pointer-only | `src/zmx_optics3d/__init__.py` | 16 | 패키지 초기화 파일이라 목록에서 빠졌다. import 시 `jitcache.configure()`로 `NUMBA_CACHE_DIR`를 정한다 | `__version__` 9, `_jitcache.configure()` 14–16 |
| pointer-only | `src/zmx_optics3d/app/workers.py` | 259 | `QObject`와 `trace.executor`·`scene.compile`을 import한다 | `JobCancelled` 81, `JobContext` 103, `JobRunner` 121, `JobWorker` 224 |
