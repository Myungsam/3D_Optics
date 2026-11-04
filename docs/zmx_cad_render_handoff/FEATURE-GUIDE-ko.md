# STEP 불러오기 → 부품 배치 → 3D 표시: 기능 안내 (zmx_optics3d v1.2.0 @07097b8)

읽기 전용 참조 문서다. 인용 `경로:행`은 이 묶음 안의 경로이고 원본 저장소 경로와 같다(`src/...`, `tests/...`).
"(원본)"이 붙은 인용은 복사하지 않은 파일이라 `git show 07097b8:<경로>`로만 볼 수 있다(§7).

---

## §0 한눈에

- 사용자가 STEP(`.step`/`.stp`) 파일을 고르면 OCP(OpenCascade 파이썬 바인딩)로 읽어 **OCC 객체가 없는 삼각형 메시 묶음 `StepBody`**를 만든다.
- 삼각화는 **거친 메시(드래그 간섭용) + 정밀 메시(표시·놓을 때 재검사용)** 두 수준이다. 결과는 `%LOCALAPPDATA%\zmx_optics3d\mesh_cache`에 `.npz`로 캐시한다.
- 무거운 첫 삼각화는 **자식 프로세스**가 한다. 부모는 거친 캐시가 생기는 즉시 부품을 씬에 넣고, 정밀 메시는 나중에 바꿔 끼운다.
- 씬은 이름 → (부품 `Component`, 자세 `Pose`, 켬/끔)이고 이벤트(기하 변경·자세 변경)를 낸다.
- 배치 컨트롤러가 씬 이벤트를 듣고 간섭 가드(`CollisionGuard`: BVH 대 BVH 겹침 + 부분 스텝 + 프레임 예산)와 스냅 조립(`Assembly`)을 유지한다.
- 뷰포트는 몸체 메시를 **STEP 파일 좌표로 한 번** PolyData로 만들고, 자세가 바뀌면 액터 4×4 행렬만 바꾼다.
- 기즈모는 pyvista `AffineWidget3D`가 손잡이 액터에 쓰는 행렬을 가로채, 간섭 가드가 허용한 자세만 받아들인다.

**Qt도 광선 추적도 없는 프로젝트가 가져갈 것.** 알고리즘 핵심은 Qt·VTK와 무관하다.
핵심은 `geometry/mesh_body.py`·`geometry/solids.py`(TriangleMesh)·`geometry/pose.py`·`geometry/mesh_bvh.py`·`geometry/collision.py`(numba만 필요), `io/step_reader.py`(OCP만 필요), `scene/scene.py`·`scene/assembly.py`, `app/placement.py`의 배치 함수들(Qt·VTK 없음, `src/zmx_optics3d/app/placement.py:3`)이다.
`viz/viewport3d.py`는 몸체 부분(`body_polydata`·`SceneView.set_bodies`·`set_overlap_marks`·`pick_body`)만 남기고 광선·빔·face 그리기를 지운다(§4).
`app/import_dialog.py`(qtpy)와 pointer-only 파일(main_window·panels·workers)은 그쪽 UI 스택으로 새로 쓴다.

---

## §1 호출 사슬 (STEP 파일 선택 → 뷰포트에 보임)

### 1-1. 파일 선택 — `app/import_dialog.py` (qtpy)
| 단계 | 인용 | 내용 |
|---|---|---|
| 창 | `src/zmx_optics3d/app/import_dialog.py:49` | `PartImportDialog(QDialog)`: ZMX·STEP·PDF 세 칸(`SLOTS` `:29`) |
| 찾아보기 | `src/zmx_optics3d/app/import_dialog.py:129` | `QFileDialog.getOpenFileName` → `choose` |
| 칸 채우기 | `src/zmx_optics3d/app/import_dialog.py:116` | `choose`: 칸에 넣고 `suggest_files(path, self.files())`로 **빈 칸만** 채운다 |
| 확장자 판정 | `src/zmx_optics3d/app/import_dialog.py:39` | `slot_of` → `is_step_file` |
| 검증 | `src/zmx_optics3d/app/import_dialog.py:135` | `problems`: `unsupported_reason`(.sldprt 거부), 없는 파일, ZMX·STEP 둘 다 없음 |
| 결과 | `src/zmx_optics3d/app/import_dialog.py:113` | `files()` → `PartFiles` |
| STEP 판정 | `src/zmx_optics3d/io/step_reader.py:116` | `is_step_file`: 소문자 확장자 ∈ `STEP_SUFFIXES`(`:59`, `.step`·`.stp`) |
| 미지원 CAD | `src/zmx_optics3d/io/step_reader.py:120` | `unsupported_reason`: `UNSUPPORTED_CAD_SUFFIXES`(`:60`, `.sldprt`) |
| 창 열기(원본) | `src/zmx_optics3d/app/main_window.py:1801`, `:1830` | `on_parts_dropped`(끌어 놓기) → `open_import_dialog` |
| 메뉴(원본) | `src/zmx_optics3d/app/main_window.py:593` | "파일 → 부품 가져오기…" → `open_import_dialog()` |
| 확인 → 가져오기(원본) | `src/zmx_optics3d/app/main_window.py:1835` | `dialog.accepted.connect(lambda: self.import_parts_in_background([dialog.files()], point, segments))` → 1-3의 `import_parts_in_background`(`:1841`) |

### 1-2. 부품 파일 짝 찾기와 배치 컨트롤러 — `app/placement.py` (Qt 없음)
| 단계 | 인용 | 내용 |
|---|---|---|
| 파일 칸 | `src/zmx_optics3d/app/placement.py:118` | `PartFiles(zmx, step, pdf, guessed)` |
| 짝 제안 | `src/zmx_optics3d/app/placement.py:137` | `suggest_files`: 같은 stem 우선, 없으면 폴더에 하나뿐인 파일(추정, `_pick` `:128`) |
| 부품 만들기 | `src/zmx_optics3d/app/placement.py:304` | `load_part`: `body`가 없으면 `read_step(step, mesh, cache_dir=...)`(`:335`) |
| 광학 부품 | `src/zmx_optics3d/app/placement.py:340`–`:367` | ZMX가 있으면 `import_zmx`로 면을 만든다. STEP은 **렌더 전용** `Component.body` + `spec["step_transform"]`(정렬 `optical_step_transform` `:246`) |
| 기구물 | `src/zmx_optics3d/app/placement.py:368`–`:370` | STEP만 있으면 `spec["kind"]="mechanical"` + `attach_body`(원본 `io/scene_io.py:709`) → 몸체 전체가 흡수 face 하나 |
| 부품 로컬 메시 | `src/zmx_optics3d/app/placement.py:263` | `body_meshes`: 몸체 메시들을 합치고 `step_transform` 적용 |
| 간섭 몸체 | `src/zmx_optics3d/app/placement.py:274` | `collision_body` → `CollisionBody.from_meshes(거친, 정밀)`. 거친 몸체(`lod="coarse"`)는 거친 BVH만 |
| 컨트롤러 | `src/zmx_optics3d/app/placement.py:510` | `PlacementController`: `Assembly(scene)` `:533`, `CollisionGuard(... exempt_pairs=self.assembly.is_exempt)` `:534`, 씬 구독 `:555`, 첫 `sync()` `:556` |
| 동기화 | `src/zmx_optics3d/app/placement.py:568` | `sync`: 씬 활성 항목 ↔ 가드 몸체. 꺼진 부품의 몸체는 `_parked`(`:549`)에 보관했다가 다시 켤 때 재사용 |
| 미리 만든 BVH | `src/zmx_optics3d/app/placement.py:618`, `:622` | `provide_body`/`discard_body`: 백그라운드가 만든 `CollisionBody`를 id + `is` 확인으로 넘겨받음 |
| 이벤트 | `src/zmx_optics3d/app/placement.py:628` | `PlacementController._on_scene_event`(조립의 `Assembly._on_event` `assembly.py:163`과 다른 함수): `GEOMETRY_CHANGED` → `sync`, `POSE_CHANGED`(드래그 중 항목 제외) → `guard.set_pose` |
| 생성(원본) | `src/zmx_optics3d/app/main_window.py:1605`–`:1612` | `_new_placement` → `PlacementController(scene, meta_dir, windows=settings.snap, collision=settings.collision, notify)`. 호출 `:352`, 씬 교체 때 `:1656` |

### 1-3. 백그라운드 가져오기 — `app/background_import.py` (Qt 없음, 단 `app.workers` import)
| 단계 | 인용 | 내용 |
|---|---|---|
| 작업 함수 | `src/zmx_optics3d/app/background_import.py:460` | `prepare_parts(context, paths, **options)` → 부품마다 `prepare_part` `:420` |
| 캐시 확인 | `src/zmx_optics3d/app/background_import.py:434` | 전체 캐시가 없고(`mesh_cached`) 장부가 있으면 거친 메시 먼저 |
| 키 | `src/zmx_optics3d/app/background_import.py:170` | `MeshChildRegistry.key` = (`lazy_sha256(step)`, `MeshSettings.key()`) |
| 거친 대기 | `src/zmx_optics3d/app/background_import.py:397` | `wait_coarse`: 자식이 없으면 `start(..., STAGED)`. `POLL_S`=0.05 s(`:63`)마다 거친 캐시 파일 존재 확인 |
| 자식 띄우기 | `src/zmx_optics3d/app/background_import.py:184`, `:194`–`:196` | `[sys.executable, "-m", CHILD_MODULE, mode, step, cache_dir, mesh_json]`, `CREATE_NO_WINDOW` |
| 자식 환경 | `src/zmx_optics3d/app/background_import.py:81` | `_child_env`: `PYTHONPATH`, `PYTHONIOENCODING=utf-8`, `ZMX_MESH_PARENT_PID`, `ZMX_MESH_TOKEN` |
| 정밀 차례 | `src/zmx_optics3d/app/background_import.py:373` | `_pump`: 정밀 단계는 한 번에 자식 하나. 다음 자식의 `<token>.go`를 만든다 |
| 거친 몸체 | `src/zmx_optics3d/app/background_import.py:236` | `coarse_body` → `read_step_coarse`. 키마다 한 객체(공유) |
| 부품·BVH | `src/zmx_optics3d/app/background_import.py:445`, `:449` | `load_part(body=거친, coarse=True)`, `collision_body` |
| 결과 | `src/zmx_optics3d/app/background_import.py:456` | `PreparedPart(lod="coarse", key=...)` |
| 정밀 작업 | `src/zmx_optics3d/app/background_import.py:509` | `refine_part`: 자식을 기다리거나 `--fine-only`로 띄운다. 전체 캐시를 `read_step`(`:529`)로 읽어 `refine_variant`(`:498`) → `RefinedLod` |
| 정리 | `src/zmx_optics3d/app/background_import.py:213`, `:250`, `:275` | `release`(소유자 없는 자식은 죽임), `kill`, `kill_all`(세대 증가) |
| 작업 제출(원본) | `src/zmx_optics3d/app/main_window.py:1841`, `:1848` | `import_parts_in_background`가 `prepare_parts`를 작업 실행기에 넘긴다 |
| 결과 받기(원본) | `src/zmx_optics3d/app/main_window.py:1876`, `:1882`, `:1899` | `on_import_finished` → `_import_finished` → `placement.provide_body` → `_place_loaded` |
| 바꿔 끼우기(원본) | `src/zmx_optics3d/app/main_window.py:2192`, `:2208`, `:2233`, `:2286`, `:2308`–`:2310` | `queue_refine`(`refine_part` 제출 `:2208`) → `on_refine_finished` → `_swap_item`: `provide_body` + `scene.replace_component` |
| 씬 다시 열기(원본) | `src/zmx_optics3d/app/main_window.py:1555`, `:1574`, `:1580` | `open_scene`: 씬 JSON에는 STEP 참조만 있으므로 항목마다 `read_step(..., cache_dir=settings.mesh_cache_dir)`로 다시 읽고 `attach_body`로 붙인다(백그라운드 없이 동기) |

### 1-4. 자식 프로세스 진입점 — `app/mesh_child.py`
| 단계 | 인용 | 내용 |
|---|---|---|
| 사용법·종료 코드 | `src/zmx_optics3d/app/mesh_child.py:6`, `:19` | `python -m zmx_optics3d.app.mesh_child --staged|--fine-only <step> <cache_dir> <mesh_json>`. 0 성공, 2 STEP 실패, 3 인자 오류, 4 부모 사라짐 |
| main | `src/zmx_optics3d/app/mesh_child.py:145` | `<token>.pid` 기록 후 `read_step_staged(..., between=wait_for_go)` |
| 차례 대기 | `src/zmx_optics3d/app/mesh_child.py:135` | `wait_for_go`: 우선순위를 낮추고(`lower_priority` `:91`) `<token>.go`를 0.1 s(`GO_POLL_S` `:34`)마다 확인. 부모가 죽으면 `ParentGone` |
| 파일 이름 | `src/zmx_optics3d/app/mesh_child.py:56`, `:60` | `go_file` = `<cache_dir>/<token>.go`, `pid_file` = `<cache_dir>/<token>.pid` |
| 설정 직렬화 | `src/zmx_optics3d/app/mesh_child.py:47`, `:52` | `mesh_from_json` / `mesh_json` (`MeshSettings.as_dict`) |
| Windows 전용 | `src/zmx_optics3d/app/mesh_child.py:67`, `:102` | `ctypes` kernel32(`SetPriorityClass`, `OpenProcess`)로 우선순위·생존 확인 |

### 1-5. STEP 읽기·삼각화 — `io/step_reader.py` (OCP를 import하는 유일한 모듈)
| 단계 | 인용 | 내용 |
|---|---|---|
| 동기 진입점 | `src/zmx_optics3d/io/step_reader.py:626` | `read_step(path, mesh=None, *, cache_dir=None, check_walls=True)`: 캐시 적중이면 npz만 읽음 |
| 자식용 두 단계 | `src/zmx_optics3d/io/step_reader.py:663` | `read_step_staged`: 거친 단계 → 거친 캐시(`:672`) → `between()`(`:674`) → 정밀 단계 → 전체 캐시(`:676`) |
| 거친 몸체 | `src/zmx_optics3d/io/step_reader.py:679` | `read_step_coarse`: 거친 캐시 → `StepBody(lod="coarse")`. 정밀 칸에도 거친 메시가 들어간다 |
| 파일 읽기 | `src/zmx_optics3d/io/step_reader.py:205` | `_load_shape`: `STEPControl_Reader`(`:206`) `ReadFile`·`TransferRoots`·`FileUnits`(`:212`)·`OneShape` |
| 거친 단계 | `src/zmx_optics3d/io/step_reader.py:461` | `coarse_pass`: 몸체(`TopAbs_SOLID`)마다 예산 삼각화 + 면 기록 |
| 정밀 단계 | `src/zmx_optics3d/io/step_reader.py:473` | `fine_pass`: 정밀 삼각화 + 얇은 벽(`_slivers` `:416`) → `StepSolid` |
| 예산 삼각화 | `src/zmx_optics3d/io/step_reader.py:258` | `_mesh_within_budget` (§5) |
| OCC 삼각화 호출 | `src/zmx_optics3d/io/step_reader.py:252`–`:255` | `BRepTools.Clean_s` + `BRepMesh_IncrementalMesh(solid, δ_lin, False, δ_ang, True)` |
| 메시 모으기 | `src/zmx_optics3d/io/step_reader.py:285` | `_collect_mesh`: 면별 삼각형을 모은다. `TopAbs_REVERSED` 면은 감김을 뒤집는다(`:304`). 정점 병합은 `_merge_vertices` `:321`(scipy `cKDTree`, `MERGE_TOL_MM`=1e-7) |
| 면 분류 | `src/zmx_optics3d/io/step_reader.py:368`, `:76` | `_face_record`: `BRepAdaptor_Surface` 형식 → `_KIND`(plane·cylinder·sphere·cone·torus·bspline, 나머지 other) + 해석 파라미터 |
| 단위 | `src/zmx_optics3d/io/step_reader.py:217`, `:229` | `_unit_scale`·`_unit_ambiguous` (§5) |
| 문제 줄 | `src/zmx_optics3d/io/step_reader.py:723` | `import_problems`: 단위·예산 초과·얇은 조각. `io.import_report`를 **함수 안에서** import(`:726`) |

### 1-6. OCC 없는 메시 자료 — `geometry/mesh_body.py`
`MeshLevel` `:37`, `MeshSettings` `:46`(기본값 `:50`–`:51`, 캐시 키 `key()` `:63`), `StepFace` `:69`, `StepSolid` `:83`, `StepBody` `:108`. 필드는 §2.

### 1-7. 씬 부품과 기구물 — `scene/component.py`, `scene/mechanical.py`
| 단계 | 인용 | 내용 |
|---|---|---|
| 부품 | `src/zmx_optics3d/scene/component.py:144` | `Component(name, faces, solids, ..., spec, body)`. `body`는 비교·패킹 대상이 아니다(`:153`) |
| 몸체 붙이기(원본) | `src/zmx_optics3d/io/scene_io.py:709`–`:717` | `attach_body`: 기구물이면 `faces=absorber_faces(body, spec["step_transform"])`, 아니면 `body`만 |
| 흡수 face | `src/zmx_optics3d/scene/mechanical.py:552` | `absorber_faces`: 몸체 전체를 face `"body"` 하나(`INTERACT_ABSORB`)로. 변환은 메시를 옮기지 않고 face 오프셋으로 싣는다 |
| 흡수 메시 캐시 | `src/zmx_optics3d/scene/mechanical.py:531`, `:540` | `absorber_mesh_face`: 몸체별 `WeakKeyDictionary` + 잠금. ε = 실제 정밀 δ_lin |
| 장착부 검출 | `src/zmx_optics3d/scene/mechanical.py:345`, `:370` | `find_seat_candidates`, `seat_from_face_click`(면 클릭 보정) |

### 1-8. 씬과 스냅 조립 — `scene/scene.py`, `scene/assembly.py`
| 단계 | 인용 | 내용 |
|---|---|---|
| 이벤트 종류 | `src/zmx_optics3d/scene/scene.py:39`–`:42` | `GEOMETRY_CHANGED`·`POSE_CHANGED`·`SOURCE_CHANGED`·`OBSERVATION_CHANGED` |
| 구독 | `src/zmx_optics3d/scene/scene.py:96` | `subscribe(callback)` → 해지 함수 |
| 추가 | `src/zmx_optics3d/scene/scene.py:105` | `add(name, component, pose=None, *, enabled=True)` → 기하 리비전 +1, `GEOMETRY_CHANGED` |
| 부품 교체 | `src/zmx_optics3d/scene/scene.py:117` | `replace_component`: 거친 → 정밀 바꿔 끼우기(자세 유지) |
| 자세 | `src/zmx_optics3d/scene/scene.py:123` | `set_pose` → 자세 리비전 +1, `POSE_CHANGED` |
| 활성(v1.2) | `src/zmx_optics3d/scene/scene.py:131`, `:139`, `:247` | `items()`는 켜진 것만, `all_items()`는 전부, `set_enabled`는 일괄 적용 + 종류별 이벤트 한 번 |
| 스냅 구속 | `src/zmx_optics3d/scene/assembly.py:36` | `SnapConstraint(child, parent, seat_ref, flip, clearance_mm)`. 씬의 `constraints` 목록에 평범한 기록으로 둔다 |
| 조립 | `src/zmx_optics3d/scene/assembly.py:79`, `:106`, `:126` | `Assembly`: `snap`, `child_pose` = 부모 자세 ∘ 장착부 좌표계 ∘ (flip) ∘ 안착 오프셋 |
| 따라 움직이기 | `src/zmx_optics3d/scene/assembly.py:163` | `_on_event`: 부모 `POSE_CHANGED` → 자식 `set_pose`(재귀로 손자까지) |
| 간섭 면제 | `src/zmx_optics3d/scene/assembly.py:135` | `is_exempt(a, b)`: 스냅된 쌍. `CollisionGuard`에 호출 가능 객체로 들어간다 |

### 1-9. 간섭 검사 — `geometry/collision.py`, `geometry/mesh_bvh.py` (numba)
| 단계 | 인용 | 내용 |
|---|---|---|
| 상수 | `src/zmx_optics3d/geometry/collision.py:47`–`:50` | `STEP_MM`=0.05, `N_BISECT`=4, `FRAME_BUDGET_S`=0.020, `CATCH_UP_S`=0.25 |
| BVH 만들기 | `src/zmx_optics3d/geometry/mesh_bvh.py:157`, `:72` | `build_bvh` → `_build_nodes`(numba). 전위 순서 + escape 링크, 중앙값 분할, `LEAF_SIZE`=4(`:35`) |
| 몸체 | `src/zmx_optics3d/geometry/collision.py:491`, `:515` | `CollisionBody.from_meshes(coarse, fine)` |
| 가드 | `src/zmx_optics3d/geometry/collision.py:559` | `CollisionGuard(step, n_bisect, budget_s, catch_up_s, clock, exempt_pairs)` |
| 몸체 등록 | `src/zmx_optics3d/geometry/collision.py:611` | `add_body(key, body, pose)` |
| 순간 검사 | `src/zmx_optics3d/geometry/collision.py:643` | `overlapping(key, pose, fine, containment)`: 놓기·수치 입력·스냅용 |
| 드래그 한 프레임 | `src/zmx_optics3d/geometry/collision.py:654` | `propose(key, target, pivot, group)` → `MoveResult` |
| 놓기 | `src/zmx_optics3d/geometry/collision.py:711` | `release(key)`: 정밀 메시로 경로 재검사 |
| 보간 | `src/zmx_optics3d/geometry/collision.py:446`, `:481` | `Motion`(피벗 직선 + slerp), `substep_count` = ⌈D/step⌉ |
| 겹침 | `src/zmx_optics3d/geometry/collision.py:243`, `:190`, `:75` | `bvh_overlap` → `bvh_overlap_arrays`(numba 동시 하강) → `tri_tri_overlap`(분리축) |
| 포함 | `src/zmx_optics3d/geometry/collision.py:380`, `:322` | `contains` → `point_in_mesh`(광선 홀짝, 닫힌 메시만) |
| 쓸기 | `src/zmx_optics3d/geometry/collision.py:900` | `_sweep`: 부분 스텝 전진, 첫 충돌 직전에서 멈춤, 예산 초과 시 이월 |
| 배치 연결 | `src/zmx_optics3d/app/placement.py:914`, `:928`, `:936` | `drag`(스냅된 자식이면 unsnap, 자손은 강체 무리), `carry`(이월), `release` |
| 놓은 직후 | `src/zmx_optics3d/app/placement.py:674` | `drop`: 광선 정렬 → 스냅 제안 → 겹치면 그 자리에 두고 `DropOutcome.overlapping` |

### 1-10. 3D 표시 — `viz/viewport3d.py` (pyvista)
| 단계 | 인용 | 내용 |
|---|---|---|
| 캐시 키 | `src/zmx_optics3d/viz/viewport3d.py:280` | `body_mesh_key` = (sha256, 메시 설정 JSON, lod) |
| 메시 → PolyData | `src/zmx_optics3d/viz/viewport3d.py:286` | `body_polydata`: 모든 몸체의 `mesh_fine`을 한 `PolyData.from_regular_faces`로. 셀 데이터 `"solid"`·`"triangle"` |
| 뷰 객체 | `src/zmx_optics3d/viz/viewport3d.py:302` | `SceneView(plotter, max_rays, escape_length)` |
| 몸체 액터 | `src/zmx_optics3d/viz/viewport3d.py:455` | `set_bodies({이름: (StepBody, 4×4 STEP→전역, "mechanical"|"optical")})`: 몸체 객체가 같으면 액터를 유지하고 `user_matrix`만 갱신 |
| 행렬만 | `src/zmx_optics3d/viz/viewport3d.py:472` | `set_body_matrix` |
| 겹침 윤곽 | `src/zmx_optics3d/viz/viewport3d.py:477` | `set_overlap_marks(names)`: 몸체 경계 상자 빨간 윤곽(`OVERLAP_COLOR` `:71`) |
| 피킹 | `src/zmx_optics3d/viz/viewport3d.py:525` | `pick_body(x, y)` → (항목, 몸체 번호, 정밀 삼각형 번호). `vtk.vtkCellPicker`를 함수 안에서 import(`:527`, `:529`) |
| 스타일 | `src/zmx_optics3d/viz/viewport3d.py:76` | `BODY_STYLE`(기구물 불투명 회색, 광학 반투명 하늘색) |
| 뷰포트 생성(원본) | `src/zmx_optics3d/app/main_window.py:501`–`:511` | `_build_viewport`: `QtInteractor`(`:504`) → `SceneView`(`:507`) → `PoseGizmo`(`:508`) |
| 항목 목록(원본) | `src/zmx_optics3d/app/main_window.py:2707` | `body_entries`: 활성 항목마다 `(body, pose.matrix() @ step_transform_of(component), kind)`(`:2714`) |
| 갱신(원본) | `src/zmx_optics3d/app/main_window.py:2613`, `:2618`, `:2619` | `compile_scene` → `view.set_scene` → `view.set_bodies(body_entries())` → `view.set_overlap_marks` |
| 미리보기(원본) | `src/zmx_optics3d/app/main_window.py:1782` | `refresh_preview`: 컴파일이 실패해도 `set_bodies`는 부른다(`:1790`). 켬/끔 변경 때도 같다(`:1397`) |
| 겹침 재검사(원본) | `src/zmx_optics3d/app/main_window.py:2578` | `_refresh_overlap_marks`: `guard.overlapping(fine=True)`로 다시 재고 `set_overlap_marks` |
| 넣고 놓기(원본) | `src/zmx_optics3d/app/main_window.py:1965`, `:1980`, `:1995` | `_place_loaded` → `scene.add` → `placement.drop` |

### 1-11. 드래그 — `viz/gizmo.py` (pyvista 내부 의존)
| 단계 | 인용 | 내용 |
|---|---|---|
| 손잡이 | `src/zmx_optics3d/viz/gizmo.py:33` | `_Handle(pv.Actor)`: `user_matrix` setter를 덮어 훅 결과만 실제로 쓴다 |
| 기즈모 | `src/zmx_optics3d/viz/gizmo.py:50` | `PoseGizmo(plotter, on_drag(name, 4×4)→4×4, on_release(name)→4×4, scale)` |
| 붙이기 | `src/zmx_optics3d/viz/gizmo.py:83` | `attach(name, bounds, matrix)`: 항목 로컬 경계 상자 윤곽을 손잡이로 |
| 위젯 | `src/zmx_optics3d/viz/gizmo.py:186`, `:191` | `_make_widget` → `plotter.add_affine_transform_widget(handle, origin, scale, release_callback)` |
| 가로채기 | `src/zmx_optics3d/viz/gizmo.py:146` | `_hook`: 목표 행렬 → `on_drag` → 허용 행렬 |
| 자가 점검 | `src/zmx_optics3d/viz/gizmo.py:158` | `_self_test`: 위젯 이동 콜백을 한 번 돌려 훅이 불리는지 본다. 실패면 놓을 때 사후 검증 |
| 놓기 | `src/zmx_optics3d/viz/gizmo.py:135`, `:126` | `_widget_released` → `release` → `on_release` 최종 자세로 위젯 재생성 |
| 마우스 없는 API | `src/zmx_optics3d/viz/gizmo.py:119` | `drag_to(matrix)`(시험·스크립트) |
| 연결(원본) | `src/zmx_optics3d/app/main_window.py:2499`, `:2502` | `_gizmo_drag` → `drag_item`(`:2505`) → `placement.drag`. `_gizmo_release` → `release_item`(`:2523`) |
| 이월 타이머(원본) | `src/zmx_optics3d/app/main_window.py:487`–`:489`, `:2511` | `_carry_timer` → `carry_drag` → `placement.carry` + `gizmo.follow` |
| 선택 시 부착(원본) | `src/zmx_optics3d/app/main_window.py:1700`, `:1738` | `select_item` → `gizmo.attach(name, local_bounds(component), pose.matrix())`. 꺼진 부품은 기즈모 없음 |
| 면 클릭(원본) | `src/zmx_optics3d/app/main_window.py:2124`, `:2128`, `:2103` | `_on_left_press` → `view.pick_body` → `on_body_clicked` → `placement.face_click` |

---

## §2 자료 구조 표

dataclass 인용 행은 `@dataclass` 장식자 줄이다(클래스 이름은 그다음 줄).

| 형 | 정의 | 필드 (형) | 메모 |
|---|---|---|---|
| `TriangleMesh` | `src/zmx_optics3d/geometry/solids.py:39` | `vertices` (V,3) float64, `triangles` (T,3) int64 | 바깥 방향 감김. `is_watertight` `:53`, `signed_volume` `:56` |
| `MeshLevel` | `src/zmx_optics3d/geometry/mesh_body.py:37` | `linear_deflection_mm`, `angular_deflection_rad`, `triangle_budget` | frozen |
| `MeshSettings` | `src/zmx_optics3d/geometry/mesh_body.py:46` | `fine`=`MeshLevel(0.002, 0.05, 300_000)`, `coarse`=`MeshLevel(0.2, 0.5, 20_000)` | `as_dict` `:53`, `key()` `:63` = sha256(정렬 JSON)[:16] |
| `StepFace` | `src/zmx_optics3d/geometry/mesh_body.py:69` | `kind` ∈ `FACE_KINDS`(`:25`), `params` dict(`FACE_PARAM_KEYS` `:26`), `area`, `samples` (K,3) | 원통·원뿔·원환 `sense` +1 = 보스, −1 = 보어(`:9`) |
| `StepSolid` | `src/zmx_optics3d/geometry/mesh_body.py:83` | `mesh_fine`, `mesh_coarse`, `faces` tuple, `tri_face` (T_fine,) int32, `tri_face_coarse` | `face_of_triangle` `:99`, `bounds` `:102` |
| `StepBody` | `src/zmx_optics3d/geometry/mesh_body.py:108` | `solids`, `source_path`, `sha256`, `unit_scale`, `mesh_meta` dict, `lod` "fine"/"coarse" | STEP 파일 좌표, mm. `fine_linear_deflection_mm` `:127` |
| `Pose` | `src/zmx_optics3d/geometry/pose.py:30` | `rotation` 3×3, `translation` 3 (읽기 전용 배열) | `matrix()` `:63` 로컬→전역 4×4, `compose` `:78` |
| `Component` | `src/zmx_optics3d/scene/component.py:144` | `name`, `faces`, `solids`, `solid_z_offsets`, `description`, `glass_models`, `spec` dict, `body: StepBody|None` | STEP 관련 `spec` 키: `"kind"`("mechanical"), `"step"`{path, sha256}, `"step_transform"` 4×4, `"mesh_settings"`, `"pdf"` |
| `SceneItem` | `src/zmx_optics3d/scene/scene.py:58` | `name`, `component`, `pose`, `enabled` | v1.2 켬/끔 |
| `SceneEvent` | `src/zmx_optics3d/scene/scene.py:50` | `kind`, `item`, `geometry_revision`, `pose_revision` | |
| `MeshBVH` | `src/zmx_optics3d/geometry/mesh_bvh.py:42` | `tri` (T,9), `tri_index` (T,), `node_bounds` (N,6), `node_meta` (N,3) int32 [escape, first_tri, tri_count] | 배열 설명 `:13`–`:19` |
| `CollisionBody` | `src/zmx_optics3d/geometry/collision.py:491` | `coarse` BVH, `coarse_points`, `fine` BVH 또는 None, `fine_points` 또는 None. 계산됨: `center`, `radius`, `closed` | `from_meshes` `:515`, `level(fine)` `:523` |
| `MoveResult` | `src/zmx_optics3d/geometry/collision.py:529` | `pose`, `reached`, `blocked_by`, `carried`, `speed_limited`, `queries`, `elapsed_s`, `still_overlapping`, `restored` | |
| `SnapConstraint` | `src/zmx_optics3d/scene/assembly.py:36` | `child`, `parent`, `seat_ref`("<sha256>#<번호>"), `flip`, `clearance_mm` | 자기 자신 스냅 금지 `:44` |
| `MountSeat` | `src/zmx_optics3d/scene/mechanical.py:88` | `axis_origin`, `axis_dir`, `seat_normal`, `bore_diameter`, `source`, `step_sha256`, `solid`, `bore_faces`, `seat_face`, `seat_kind`, `confirmed_for_od_mm` | STEP 파일 좌표 |
| `PartFiles` | `src/zmx_optics3d/app/placement.py:118` | `zmx`, `step`, `pdf`, `guessed` frozenset | |
| `LoadedPart` | `src/zmx_optics3d/app/placement.py:291` | `component`, `zmx`, `step`, `report`, `lens_diameter`, `diameter_source`, `notes`, `cross_check`, `alignment_pending` | |
| `DropOutcome` | `src/zmx_optics3d/app/placement.py:499` | `name`, `pose`, `aligned`, `snapped`, `offer`, `overlapping`, `messages` | |
| `PreparedPart` | `src/zmx_optics3d/app/background_import.py:67` | `path`, `part`, `collision`, `error`, `lod`, `key`(sha256, 설정 키), `step` | |

---

## §3 외부 라이브러리 종속 표

pyproject(`pyproject.toml:11`–`:27`)의 기본 의존성은 `numpy>=2.0,<2.6`·`scipy>=1.13`·`numba>=0.67`·`pyyaml`·`pypdf`다(`:12`–`:16`).
extra는 다음과 같다.

| extra | 내용 | 행 |
|---|---|---|
| `viz` | `pyvista>=0.49,<0.50`, `matplotlib>=3.8` | `pyproject.toml:20` |
| `app` | `pyvistaqt>=0.11`, `qtpy>=2.4`, `PyQt5>=5.15` | `pyproject.toml:21` |
| `dev` | `pytest>=8`, `pytest-qt>=4.4`, `python-fcl==0.7.0.11` (주석 `:22`: 테스트 oracle 전용, 런타임 미사용) | `pyproject.toml:23` |
| `cad` | `cadquery-ocp==8.0.1.0.0` | `pyproject.toml:25` |

| 모듈 | 외부 라이브러리 (인용) | 비고 |
|---|---|---|
| `io/step_reader.py` | OCP.* `:37`–`:53`, scipy `cKDTree` `:54`, numpy | OCP는 **여기서만** import |
| `geometry/mesh_body.py` | numpy | 렌더·OCC 없음 |
| `geometry/solids.py` | numpy | `geometry.faces`(numba)를 import(`:32`) |
| `geometry/pose.py` | numpy | |
| `geometry/mesh_bvh.py` | numba via `jitconfig.kernel` `:33` | 커널 `_build_nodes` `:72`, `intersect_mesh` `:286` 등 |
| `geometry/collision.py` | numba via `jitconfig.kernel` `:43` | **python-fcl을 import하지 않는다.** fcl은 `tests/test_collision.py:71`–`:83` oracle과 `tests/conftest.py:132` 픽스처에만 있다 |
| `geometry/faces.py`, `geometry/apertures.py` | numba via `jitconfig.kernel` (`faces.py:25`, `apertures.py:5`) | 광학면 sag. 뷰포트 face 그리기와 Component가 쓴다 |
| `geometry/asphere_fit.py` | scipy `least_squares` `:27` | ZMX 교차검증(step_align)만 |
| `jitconfig.py` | numba `:10` | `kernel` `:20`: `fastmath=False`, `nogil`, `error_model="python"`, `cache=True` |
| `jitcache.py` | 표준 라이브러리만 | `NUMBA_CACHE_DIR`를 정한다(`configure` `:150`) |
| `scene/*.py` (복사본 전부) | numpy | 렌더·Qt 없음 |
| `viz/viewport3d.py` | pyvista `:28`, vtk(함수 안 `:527`) | trace·compile import는 §4 |
| `viz/gizmo.py` | pyvista `:25` | pyvista 0.49 내부 속성에 기댐(§9) |
| `app/placement.py` | numpy | Qt·VTK 없음 |
| `app/background_import.py` | `subprocess`·`threading`·numpy | `app.workers`(Qt 모듈) import `:53`. 패키지 루트 `import zmx_optics3d` `:41`을 자식 `PYTHONPATH` 계산(`:83`)에 쓴다. 이 import가 패키지 `__init__`의 `jitcache.configure()`도 부른다 |
| `app/mesh_child.py` | `ctypes`(Windows kernel32, `:67`–`:127`) | 비Windows는 `os.getppid` 비교로 대체(`:129`) |
| `app/import_dialog.py` | qtpy `QtWidgets` `:15` | Qt 의존 전부 |
| `io/settings.py` | 표준 라이브러리만 | 내부 import는 §4 |
| `app/main_window.py`(원본) | qtpy `:99` 외, pyvistaqt(함수 안 `:502`) | pointer-only |
| `app/panels.py`·`app/workers.py`(원본) | qtpy | pointer-only |

---

## §4 떼어낼 의존성 표

### (a) `viz/viewport3d.py` — 광선·빔·face 그리기
| import (행) | 쓰는 곳 | 추적 없는 프로젝트 |
|---|---|---|
| `trace.eventlog` `:53` | `blocked_ray_ids` `:164`–`:171`, `ray_polylines` `:179`–`:208`, `SceneView.set_rays` `:350`–`:382` | 지운다 |
| `trace.gaussian` `:54` | `beam_centreline` `:211`–`:232`, `beam_tube` `:235`–`:247`, `set_beam_groups` `:403`–`:415` | 지운다 |
| `scene.compile` `:44` (`P_APERTURE`, `PackedScene`) | `_circle_grid` `:90`, `_box_grid` `:99`, `local_face_mesh` `:107`–`:161`, `set_scene` `:325`–`:348` | ZMX 광학면을 그리지 않으면 지운다 |
| `geometry.faces` `:31`–`:42`, `geometry.apertures` `:30` | `local_face_mesh`만 | 위와 같이 |
| `scene.component` INTERACT_* `:45`–`:52` | `FACE_STYLE` `:56`만 | 위와 같이 |
| (import 없음) 광선 관련 속성 | `blocked_ray_actor` `:385`, `ray_actors` `:389`, `branch_actors` `:444`, `palette_color` `:174`, 색 상수 `:64`–`:70` | 지운다 |
| `clear()` `:545` | `set_rays(None)` `:546`, `set_beam_groups([])` `:547` | 두 줄 삭제 |
| 범위 밖 기능 | 축 화살표 `axis_meshes` `:250`·`set_axis_arrow` `:492`, 초점 `set_focus` `:393`, 시트 `set_line_sheets` `:417`, 관측면 `set_observations` `:431` | 필요 없으면 지운다 |

남길 것: `mesh_body` import `:43`, `BODY_STYLE` `:76`, `OVERLAP_*` `:71`–`:72`, `body_mesh_key` `:280`, `body_polydata` `:286`, `SceneView.__init__`의 몸체 사전, `set_bodies` `:455`, `set_body_matrix` `:472`, `set_overlap_marks` `:477`, `overlap_actor` `:513`, `body_actor` `:517`, `body_names` `:522`, `pick_body` `:525`, `_replace` `:565`.

### (b) `io/settings.py`
| import (행) | 쓰는 곳 | 메모 |
|---|---|---|
| `scene.step_align.CrossCheckTolerances` `:24` | `cross_check_tolerances` `:415` | ZMX 교차검증 전용 |
| `scene.tolerance_model.PLAY_MODELS` `:25` | 검증 `:370`–`:371` | 공차 기능(복사 안 함) |
| `sources.virtual.LED_CHUNK` `:26` | 검증 `:373`–`:374` | 광원 기능(복사 안 함) |

남길 것은 설정 파일 쪽 `MeshLevel` `:78`·`MeshSettings` `:87`, `SnapSettings` `:93`, `CollisionSettings` `:109`, `Settings.cache_path` `:206`, `Settings.mesh_cache_dir` `:218`(= `cache_path / "mesh_cache"`), `meta_dir` `:214`(`library_root/_meta`, 장착부 저장), `user_settings_path` `:267`, `load_settings` `:397`이다.
설정 형 → 메시 형 변환은 `src/zmx_optics3d/io/step_reader.py:125` `mesh_settings_from`이다.
기본값 파일 `src/zmx_optics3d/io/default_settings.json`(원본, 복사 안 함 — 개인 `library_root` 경로가 들어 있다)의 `cache_root`는 `"%LOCALAPPDATA%\\zmx_optics3d"`(4행)이고 메시 기본값은 15–26행이다.

### (c) `app/placement.py` — ZMX 교차검증·광선 정렬
| import (행) | 쓰는 곳 | ZMX·추적 없는 프로젝트 |
|---|---|---|
| `io.import_report` `:60` | `load_part` ZMX 갈래 `:340`–`:367`(`import_zmx` `:341`, `cross_check_problems` `:361`) | ZMX 갈래 삭제 |
| `io.zmx_parser` `:63` | `mema_diameter` `:175`–`:183` | 삭제(외경은 STEP 림 `step_rim_diameter` `:193`) |
| `scene.prescription` `:82`, `scene.step_align` `:83` | `optical_step_transform` `:246`–`:255` | 삭제 |
| `io.scene_io` `:61` (`SEAT_REF`, `attach_body`) | `register_seats_for_constraints` `:657`, `load_part` `:369` | `attach_body` 9행(원본 `io/scene_io.py:709`–`:717`)과 `SEAT_REF` 정규식(원본 `:123`)을 옮겨 쓴다 |
| `trace.eventlog` `:85` | `central_ray_segments` `:386`–`:405` | 삭제. 놓기의 "광선 구간에 광축 맞춤"(`drop` `:683`–`:690`)은 `segments`를 비워 주면 일어나지 않는다 |
| `scene.scene`의 광원 | `source_axis_segments` `:376` | 광원 개념이 없으면 삭제 |

### (d) `app/background_import.py`
| import (행) | 쓰는 곳 | 메모 |
|---|---|---|
| `app.workers.JobCancelled` `:53` | `RegistryClosed` `:96`, `prepare_part`의 except | `workers.py`는 Qt(`QObject`)와 `trace.executor`를 import해서 pointer-only다. `JobCancelled`는 빈 `Exception` 하위형이다(원본 `app/workers.py:81`). 직접 정의하면 된다 |
| `context` 인자 | `wait_coarse` `:397`, `prepare_part` `:420`, `refine_part` `:509` | 덕 타이핑: `context.check()`(취소면 예외), `context.progress(done, total, text)`, `context.job_id`(원본 `app/workers.py:103` `JobContext`) |
| `io.import_report.import_zmx` `:56` | `refine_variant` `:498`–`:506` | ZMX가 없으면 기구물 갈래만 남긴다 |
| `import zmx_optics3d` `:41` | `_child_env` `:83`: `Path(zmx_optics3d.__file__).resolve().parents[1]`을 자식 `PYTHONPATH` 앞에 붙인다 | 패키지 이름이 다르면 이 줄과 `CHILD_MODULE` `:61`을 바꾼다. 이 import는 패키지 `__init__`(원본 14–16행)을 거쳐 `NUMBA_CACHE_DIR`도 정한다 |

### (e) 그 밖
| 위치 | 내용 |
|---|---|
| `src/zmx_optics3d/scene/scene.py:37` | `ObservationPlane` import. 관측면(`add_observation` `:186` 등)과 광원(`add_source` `:143` 등)은 추적용이다. 부품 항목만 남기면 된다 |
| `src/zmx_optics3d/scene/component.py:23`–`:39` | `geometry.faces`·`MeshFace`·`LensSolid`는 ZMX 광학면용이다. 기구물만 다루면 `Component`를 (name, body, spec)으로 줄일 수 있다 |
| `src/zmx_optics3d/scene/mechanical.py:531`–`:565` | 흡수 face(`MeshFace`, ε)는 광선 차단용이다. 추적이 없으면 `attach_body`는 `body`만 붙이면 된다. 장착부 검출(`:345`)은 추적과 무관하다 |
| `src/zmx_optics3d/io/step_reader.py:723`–`:726` | `import_problems`는 `io.import_report.ImportProblem`을 지연 import한다. 가져가면 (심각도, 문구) 튜플로 바꾼다 |
| 패키지 루트 `src/zmx_optics3d/__init__.py`(원본 16행, 복사 안 함) | import 시 `jitcache.configure()`로 `NUMBA_CACHE_DIR`를 정한다(원본 14–16행) |

**Qt 없는 프로젝트가 떼어낼 것.** `app/import_dialog.py` 통째(qtpy `:15`), `app.workers` import(`src/zmx_optics3d/app/background_import.py:53`), pointer-only `main_window.py`·`panels.py`·`workers.py`다.
`pyvistaqt`는 원본 `main_window.py:502`에서만 쓴다. `placement.py`·`background_import.py`·`mesh_child.py`·`viewport3d.py`·`gizmo.py`는 Qt를 import하지 않는다. 뷰포트와 기즈모는 pyvista 플로터만 있으면 된다.

**추적 없는 프로젝트가 떼어낼 것.** 위 (a)·(b)·(c)의 trace·compile·sources·tolerance import와 그 함수들, 그리고 (d)의 workers(그 자체가 trace를 import)다.

---

## §5 메시 캐시·삼각화 규약

**설정 기본값** (`src/zmx_optics3d/geometry/mesh_body.py:50`–`:51`, 원본 `default_settings.json` 15–26행과 같음)

| 수준 | δ_lin (mm) | δ_ang (rad) | 몸체별 삼각형 예산 | 용도 |
|---|---|---|---|---|
| 정밀 | 0.002 | 0.05 | 300,000 | 표시, 놓을 때 재검사, 흡수 메시 |
| 거친 | 0.2 | 0.5 | 20,000 | 드래그 간섭 |

**예산 초과 사다리** (`src/zmx_optics3d/io/step_reader.py:236`–`:282`)
- 단계 k의 값은 (δ_lin × 4^k, min(δ_ang × 2^k, max(0.5, δ_ang)))이다. 상수는 `LADDER_LIN`=4 `:63`, `LADDER_ANG`=2 `:64`, `ANG_CAP`=0.5 `:65`, `MAX_STEP`=12 `:67`이다. 두 값을 **함께** 키운다(이유는 모듈 설명 `:8`–`:10`).
- 시작 단계는 값싼 탐침 두 단계(`PROBE_STEP`=3 `:66`과 2)의 삼각형 수 비 r ∈ [1, 8]로 외삽해 고른다(`:264`–`:269`).
- 예산 이하가 되거나 k = 12가 되면 멈추고 `{"linear_deflection_mm", "angular_deflection_rad", "step", "triangles"}`를 돌려준다(`:273`–`:281`).

**`mesh_meta` 모양** (`full_meta` `src/zmx_optics3d/io/step_reader.py:650`)
```
{"settings": MeshSettings.as_dict(),
 "solids": [{"fine": {δ_lin, δ_ang, step, triangles}, "coarse": {...}, "faces": n, "min_wall_mm": float|None}, ...],
 "slivers": [{"solid", "face", "hit_face", "t_mm", "point"}, ...],
 "walls_checked": bool, "unit_names": [...], "unit_scale": float, "unit_ambiguous": bool,
 "cache": "hit"|"miss"|"off"|"coarse"}     # "cache"는 반환 때만 붙고 캐시 파일에는 없다
```

**캐시 파일** (캐시 폴더 = `Settings.mesh_cache_dir` `src/zmx_optics3d/io/settings.py:218` = `%LOCALAPPDATA%\zmx_optics3d\mesh_cache`)

| 파일 | 이름 규칙 (인용) | 내용 |
|---|---|---|
| 전체 캐시 | `<sha256>-<MeshSettings.key()>.npz` (`_cache_file` `src/zmx_optics3d/io/step_reader.py:496`) | 압축(`savez_compressed`). 배열 `s{i}_fine_v/_fine_t/_coarse_v/_coarse_t/_tri_face/_tri_face_coarse/_sample_counts/_samples` + `header` JSON {version, meta, faces} (`_save_cache` `:543`) |
| 거친 캐시 | `<sha256>-c<sha256(거친 수준 JSON)[:16]>-v1.coarse.npz` (`coarse_cache_file` `:500`) | 압축 없음. `s{i}_v/_t/_tri_face/_sample_counts/_samples` + `header` {version, solids, faces, unit_names} (`save_coarse_cache` `:527`). 거친 수준에만 매여 정밀 설정을 바꿔도 재사용 |
| sha256 색인 | `index.json` (`_read_index` `:149`) | `{"version": 1, "files": {normcase(절대경로): {"mtime_ns", "size", "sha256"}}}` |
| 임시 파일 | `<stem>.<pid>-<uuid>.tmp.npz` (`_write_npz` `:510`), `index.json.<pid>-<uuid>.tmp` (`_write_json_atomic` `:157`) | 쓴 뒤 `os.replace`로 원자적 교체 |
| 자식 신호 | `<token>.go`, `<token>.pid` (`src/zmx_optics3d/app/mesh_child.py:56`, `:60`) | 정밀 차례·실제 pid |

- `CACHE_VERSION`=1(`:61`)이다. 읽을 때 `allow_pickle=False`이고 버전이 다르면 미스다(`_load_cache` `:573`).
- 캐시가 깨졌으면 경고(`StepCacheWarning` `:112`) 후 파일을 지우고 다시 만든다. 쓰기 실패도 경고만 하고 가져오기는 계속한다(`:510`–`:524`, `:573`–`:611`).
- 지연 sha256(`lazy_sha256` `:164`)은 색인의 (정규화 경로, mtime_ns, size)가 같으면 해시를 생략한다. 색인 쓰기 실패는 경고만 한다.
- `read_step`은 캐시가 있어도 `walls_checked`가 거짓이고 `check_walls=True`면 다시 삼각화한다(`:638`).
- 전체 캐시 존재만 보는 빠른 판정은 `mesh_cached` `:709`다. 백그라운드가 자식을 띄울지 정할 때 쓴다.

**단위** (`src/zmx_optics3d/io/step_reader.py:6`–`:7`, `:85`, `:205`–`:233`)
- 좌표는 OCC 기본 변환(세션 단위 mm)으로 이미 mm다. `StepBody.unit_scale`은 파일 단위 기록일 뿐 좌표에 곱하지 않는다.
- `reader.FileUnits`(`:212`)로 읽은 길이 단위 이름을 `_UNIT_MM` 표로 바꾼다(mm 1.0, inch 25.4, m 1000 등).
- 이름이 없으면 1.0이다. 이름이 있는데 모르거나 섞였으면 NaN 대신 1.0으로 두고 `unit_ambiguous=True`를 기록한다. `import_problems`가 WARNING을 낸다(`:733`–`:738`).
- 코드에 `xstep.cascade.unit` 같은 OCC 세션 단위 설정 호출은 없다. 기본 세션 단위에 기댄다.

**얇은 조각(sliver)**: 면마다 UV 4×4 표본에서 재료 안쪽으로 B-rep 광선(`IntCurvesFace_ShapeIntersector` `:431`)을 쏜다. 마주 보는 면까지가 `SLIVER_MM`=0.05 mm(`:71`) 미만이면 INFO로 기록한다. 몸체마다 최대 3개(`SLIVER_LISTED` `:73`)다.

---

## §6 계층 규칙

`tests/test_layering.py:15`–`:26`의 `LAYERS`는 geometry·materials 0, sources 1, scene 2, io·trace 3, analysis 4, viz 5, tools·app 6이다.
하위 계층만 import할 수 있고 같은 계층끼리는 금지다(`:99`). 추가 금지 쌍은 `EXTRA_FORBIDDEN` `:27`(trace→sources, analysis→io, viz→io)이다.
`PURE_LAYERS`(geometry·materials, `:28`)는 `RENDER_LIBS`(pyvista·pyvistaqt·vtk·qtpy·PyQt5·matplotlib, `:29`)를 import할 수 없다.
패키지 루트 모듈(jitconfig·jitcache)은 어디서나 쓸 수 있지만 서브패키지를 import하지 못한다(`:91`–`:93`). 검사기는 `check_package` `:61`이다.

| 계층 | 복사된 모듈 |
|---|---|
| 루트 공통 | `jitconfig.py`, `jitcache.py` |
| L0 geometry | `mesh_body`, `solids`, `pose`, `mesh_bvh`, `collision`, `faces`, `apertures`, `asphere_fit` |
| L2 scene | `scene`, `component`, `mechanical`, `assembly`, `observation`, `prescription`, `step_align` |
| L3 io | `step_reader`, `settings` |
| L5 viz | `viewport3d`, `gizmo` |
| L6 app | `placement`, `background_import`, `mesh_child`, `import_dialog` |

이 규칙에서 나오는 설계는 다음과 같다.
- L2 scene은 io를 import하지 못한다. 그래서 설정 값(스냅 창, 메타 폴더)은 인자로 받는다(`src/zmx_optics3d/scene/mechanical.py:3`–`:4`).
- viz는 io를 import하지 못한다. 그래서 뷰포트는 `StepBody`만 받고 파일·캐시를 모른다.
- `CollisionGuard`(L0)는 scene을 모른다. 그래서 스냅 면제는 호출 가능 객체로 들어온다(`src/zmx_optics3d/geometry/collision.py:565`–`:567`).

---

## §7 pointer-only 파일 안내

모두 `git show 07097b8:src/zmx_optics3d/<경로>`로 본다. 행 수와 이유는 `MANIFEST.md` §2에도 있다.

| 파일 (행) | 이 기능과 관련된 함수·행 | 복사하지 않은 이유 |
|---|---|---|
| `app/main_window.py` (3416) | `_build_viewport` 501–511, `_build_tree` 523, `refresh_tree` 1302, `set_enabled` 1370, `_mesh_settings_of` 1598, `_new_placement` 1605–1612, `_set_scene` 1614, `select_item` 1700(기즈모 부착 1738), `refresh_preview` 1782, `on_parts_dropped` 1801, `open_import_dialog` 1830, `import_parts_in_background` 1841, `on_import_finished` 1876, `_import_finished` 1882, `add_part` 1944, `_place_loaded` 1965, `start_face_click` 2020, `on_body_clicked` 2103, `_on_left_press` 2124, `queue_refine` 2192, `on_refine_finished` 2233, `_swap_item` 2286, `_gizmo_drag` 2499, `_gizmo_release` 2502, `drag_item` 2505, `carry_drag` 2511, `release_item` 2523, `_refresh_overlap_marks` 2578, `compile_scene` 2613, `body_entries` 2707 | 추적·빔·공차·관측면·LLM·카탈로그 UI와 한 클래스에 섞여 있다 |
| `app/panels.py` (155) | `WARN_COLLISION` 26, `WARN_COARSE` 29, `collect_warnings` 60, `WarningPanel` 81, `ResultsPanel.set_coarse` 128 | 경고·결과 도크다. `analysis.vignetting`(18)·`trace.eventlog`(22)를 import한다. 씬 트리는 이 파일이 아니라 main_window에 있다 |
| `io/scene_io.py` (874) | 형식 설명 1–41(v3 `"enabled"` 5–7, `"step"`·`"step_transform"`·`"mesh_settings"` 20–24), `VERSION=3` 80, `KIND_MECHANICAL` 92, `_ITEM_KEYS` 100–106, `SEAT_REF` 123, `_check_mesh_settings` 257, `_check_enabled` 318, `_item_to_dict` 615(enabled 659–660), `_item_from_dict` 664, `attach_body` 709–717, `scene_from_dict` 823, `save_scene` 865, `load_scene` 871 | ZMX 파서·광원·코팅·광학 사양 직렬화와 섞여 있다 |
| `scene/compile.py` (514) | `N_FACE_PARAMS` 66, `P_APERTURE` 67, `PackedGeometry` 85(흡수 메시 BVH 배열 `mesh_tri` 등), `PackedScene` 121, `face_count` 140, `compile_scene` 464 | 추적 엔진 입력 패킹이다. 뷰포트 `set_scene`·`local_face_mesh`만 쓴다 |
| `io/import_report.py` (194) | `ImportProblem` 42, `ImportReport` 48, `import_zmx` 105, `cross_check_problems` 185 | ZMX·도면·PDF 가져오기 리포트다 |
| `io/zmx_parser.py` (210) | `ZmxParseError` 39, `parse_zmx_text` 82, `parse_zmx` 208 | ZMX 처방 파서다(렌즈 외경 MEMA용) |
| `app/workers.py` (259) | `JobCancelled` 81, `JobContext` 103(`check` 113, `progress` 117), `JobRunner` 121, `JobWorker` 224 | `QObject`와 `trace.executor`·`scene.compile`(24–26)을 import한다 |
| `src/zmx_optics3d/__init__.py` (16) | `jitcache.configure()` 14–16 | 목록에 없는 패키지 초기화 파일이다(§4 (e)) |

---

## §8 시험·픽스처

**복사한 시험은 이 묶음만으로는 돌지 않는다.** 읽기 전용 명세로만 쓴다.
- 패키지 `__init__.py`가 하나도 복사되지 않았다(루트·서브패키지 모두). 그래서 모든 시험의 `zmx_optics3d` import가 이 폴더만으로는 풀리지 않는다.
- 아래 표의 셋째 열은 각 시험이 import하는 모듈 중 이 묶음에 **없는** 것이다. 함수 안 import까지 모두 grep해 MANIFEST §1과 대조했다. 행 번호는 첫 import 위치다.

| 시험 | 덮는 단계 | 복사 안 된 import (첫 행) |
|---|---|---|
| `tests/test_step_reader.py` | 1-5: 면 파라미터 `:73`, 수밀·바깥 감김 `:97`, `tri_face` `:107`, 인치 `:135`, 예산 사다리 `:149`, 캐시 적중·지연 해시 `:171`, 손상 캐시 `:218`, 쓰기 실패 `:242`, 미지원 형식 `:276`, sliver `:291`, 단위 NaN 금지 `:321`, 설정 변환 `:362` | `io.import_report` `:323` |
| `tests/test_step_recovery.py` | ZMX 없는 렌즈 STEP → 처방 복원 | `scene.seq_to_3d` `:54`. 헬퍼 `lens_steps.prescription`이 `io.zmx_parser`를 부른다 |
| `tests/test_step_align.py` | STEP ↔ ZMX 정렬·교차검증 | `io.import_report` `:121`, `io.cross_check_csv` `:217`, `tools.cross_check_catalog` `:218` |
| `tests/test_coarse_import.py` | 1-3: 거친 먼저 → 정밀 바꿔 끼우기(GUI) | `test_app` `:15`, `test_mount_seat` `:17`, `materials.coatings` `:111`, `scene.compile` `:112`, `sources.laser_cw` `:114`, `trace.rays` `:115`, `trace.traverse` `:116`, `app.main_window` `:183`, `app.panels` `:344`, `tools.benchmarks` `:425`. `test_background_import`(`:16`)는 복사돼 있다 |
| `tests/test_background_import.py` | 1-3·1-4: 자식 장부, 실패·취소·정리, 단계형 = 단일 `read_step` 배열 동일 `:239` | `app.workers` `:17`, `test_catalog_index` `:21`, `test_app` `:170`, `test_mount_seat` `:243` |
| `tests/test_import_dialog.py` | 1-1·1-2: `suggest_files` `:131`, `load_part` `:165`, 창 `:197`, 끌어 놓기 `:238` | `test_app` `:10`, `test_catalog_index` `:11`, `test_mount_seat` `:166`, `io.pdf_text` `:249`, `io.import_report` `:299` |
| `tests/test_mesh_bvh.py` | BVH 구조·광선 질의 | 없음 |
| `tests/test_collision.py` | 1-9: fcl oracle 대조 `:113`, `:131`, 부분 스텝·터널링·스냅 면제·예산 | 없음(fcl 필요) |
| `tests/test_collision_perf.py` | 60프레임 p95 ≤ 20 ms | 없음(`test_collision` `:8`은 복사돼 있다) |
| `tests/test_assembly.py` | 1-8: 스냅 `:67`, 따라 움직임 `:100`, 면제 `:143`, 순환 `:161` | `io.scene_io` `:15`, `io.zmx_parser` `:16`, `scene.seq_to_3d` `:20` |
| `tests/test_mesh_face.py` | 흡수 face와 추적 | `scene.compile` `:14`, `scene.detector` `:16`, `scene.elements` `:17`, `trace.eventlog` `:20`, `trace.kernels.intersect` `:21`, `trace.rays` `:22`, `trace.scene_args` `:23`, `trace.traverse` `:24` |
| `tests/test_gizmo.py` | 1-11: 가로채기 `:28`, 사후 검증 `:60` (GUI) | `test_app` `:8` |
| `tests/test_viz.py` | 1-10: 자세만 바뀌면 메시 유지 `:33`. 나머지는 광선·빔 | `v110_fixtures` `:5`, `analysis.spot` `:7`, `analysis.wavefront` `:8`, `scene.compile` `:11`, `scene.detector` `:13`, `tools.benchmarks` `:15`, `trace.gaussian` `:16`, `trace.rays` `:17`, `trace.traverse` `:18`, `viz.panels` `:19`, `analysis.beam_display` `:123`, `analysis.beam_paths` `:162` |
| `tests/test_view_scene.py` | 오프스크린 렌더 CLI | `tools.benchmarks` `:4`, `tools.view_scene` `:5`, `v110_fixtures` `:26`, `io.scene_io` `:28`, `analysis.beam_display` `:76`, `analysis.beam_paths` `:77` |
| `tests/test_manual_import.py` | 벤더 파일을 라이브러리로 들이는 도구 | `tools.manual_import` `:5` (이 기능과 거리가 멀다) |
| `tests/test_layering.py` | §6 | 없음. 단 서브패키지를 `__init__.py`로 찾으므로(`:66`) 이 묶음에서는 아무것도 검사하지 못하고 빈 통과가 된다 |

헬퍼도 같다. `tests/lens_steps.py:179`(`prescription` 함수 안)가 `io.zmx_parser`를 import하고, `tests/conftest.py:12`가 패키지 루트 `zmx_optics3d`를 import한다.

**합성 STEP·메시 생성 (저장소에 `.step` 파일이 없다)**
- `tests/lens_steps.py`는 OCP 불리언(림 원통 ∩ 앞면 쪽 ∩ 뒷면 쪽)으로 렌즈 몸체를 만든다(설명 `:1`–`:7`). `write_step` `:18`(`STEPControl_Writer`), `element` `:61`, `lens` `:76`, `posed` `:93`, `asphere_lens` `:121`, `zmx_text` `:162`, `prescription` `:178`이 있다. OCP는 함수 안에서만 import한다. `prescription`은 `zmx_text`로 만든 글을 복사되지 않은 `io.zmx_parser.parse_zmx_text`로 읽는다(`:179`).
- `tests/test_step_reader.py:21`–`:40`에 자체 `write_step`과 `plano_convex`(원통 ∩ 구)가 있다. 인치 파일은 `as_inch_file` `:48`로 만든다.
- `tests/mesh_shapes.py`는 OCP 없이 numpy로 만든다. `plate` `:12`, `tube` `:18`, `chord_sagitta` `:32`, `segments_for` `:36`.
- `tests/mesh_child_double.py`는 진짜 `mesh_child`를 감싼 대역이다. 환경변수 `ZMX_DOUBLE_SENTINEL`·`_LOG`·`_FAIL`·`_HOLD_WRITE`로 정밀 단계를 붙잡거나 실패시킨다(`:1`–`:9`). 시험이 `background_import.CHILD_MODULE`을 이것으로 바꾼다(`tests/test_background_import.py:75`).

**conftest 픽스처** (`tests/conftest.py`)
- `ocp` `:126`, `fcl` `:132`: 없으면 skip이 아니라 **fail**이다(`_require` `:117`).
- `hermetic_settings` `:159`: tmp `settings.json`을 만들고 `zmx_optics3d.io.settings.user_settings_path`를 몽키패치한다.
- `_hermetic_by_default` `:246`: library·real_settings 표시가 없는 모든 시험에 위 픽스처를 자동 적용한다.
- `_no_network` `:85`: 소켓 연결을 막는다.
- 패키지를 먼저 import해 `NUMBA_CACHE_DIR` 기본값을 정한다(`:12`).

**규칙**: GUI 시험은 실제 `%APPDATA%\zmx_optics3d\settings.json`에 절대 쓰지 않는다. `hermetic_settings`가 경로를 tmp로 돌린다. 창을 닫을 때 설정을 저장하는 코드가 있으면, 시험 전후로 실제 파일의 크기·수정 시각이 바뀌지 않았는지 확인한다.

---

## §9 옮겨 쓸 때 주의

- **벤더 자료 재배포 금지.** 벤더 STEP·ZMX·PDF와 거기서 뽑은 텍스트를 저장소·문서·스크린샷에 넣지 않는다. 시험은 `lens_steps`처럼 OCP로 합성한다.
- **복사본 안의 벤더 흔적.** 복사본은 바이트 그대로라 손대지 않았지만 두 곳이 벤더 자료를 가리킨다. `tests/lens_steps.py:15` `EDMUND_32299`는 벤더 처방 값 다섯 가지(반경·두께·유리·림·지름)를 담는다. `tests/test_coarse_import.py:422`–`:432`(`_coarse_ring_and_lens`)는 벤더 부품 경로(`:429`, `:432`)와 이 묶음에 없는 벤더 ZMX 파일(`tests/data/zmx/AC254-100-A-Zemax(ZMX).zmx`, `:432`)을 쓴다. 새 프로젝트는 이것을 벤더 데이터로 풀어 넣거나 해당 파일을 구해 오지 말고, 합성 값으로 바꾼다.
- **메시 캐시는 저장소·OneDrive 밖에 둔다.** `%LOCALAPPDATA%\zmx_optics3d\mesh_cache`(§5)처럼 동기화되지 않는 곳이다. 장착부 확정 기록 `_meta/seats`는 반대로 라이브러리(`library_root/_meta`) 쪽이다(`src/zmx_optics3d/scene/mechanical.py:425` `seats_path`).
- **`NUMBA_CACHE_DIR`를 직접 설정하지 않는다.** 패키지가 import 시 `<LOCALAPPDATA>\zmx_optics3d\numba_cache\<커널 소스 해시 16자>`로 정한다(`src/zmx_optics3d/jitcache.py:35`–`:37`, `:150`). 이미 설정된 값이 있으면 그 아래에 키 폴더를 만든다(`:157`). 메시 캐시에는 환경변수가 없고 `settings.mesh_cache_dir`만 쓴다. numba `cache=True`는 정의 파일 하나만 보고 무효화하므로, 다른 모듈 커널을 인라인하면 옛 논리가 남는다(`src/zmx_optics3d/jitcache.py:3`–`:6`).
- **pyvista 0.49 `AffineWidget3D` 특이점.** `interact_callback`은 이전 프레임 행렬을 넘기므로 쓰지 않는다. 대신 손잡이 액터의 `user_matrix` 쓰기를 가로챈다. 이 가로채기는 pyvista 내부(`_move_callback`, `_pressing_down`, `_selected_actor`, `_init_position`, `_arrows`)에 기대므로 부 버전을 고정하고 첫 위젯에서 자가 점검한다(`src/zmx_optics3d/viz/gizmo.py:8`–`:16`, `:158`–`:184`). 다른 렌더 스택이면 "목표 자세 → 가드 → 허용 자세" 계약만 옮긴다.
- **OCP는 GIL을 수 초 쥔다.** 54 MB STEP에서 6.6 s를 쟀다(`src/zmx_optics3d/app/mesh_child.py:3`). 그래서 스레드가 아닌 자식 프로세스를 쓴다. Windows venv의 `python.exe`는 실제 인터프리터를 또 띄우므로 `Popen.pid`가 진짜 pid가 아니다. 그래서 `<token>.pid`를 쓴다(`:11`–`:13`).
- **좌표계.** `StepBody`는 STEP 파일 좌표다. 부품 로컬은 `spec["step_transform"]`을 곱하고, 전역은 `pose.matrix() @ step_transform`이다(원본 `main_window.py:2714`). 몸체 메시는 다시 만들지 않고 행렬만 바꾼다.
- **Qt 5.15 `toggleViewAction` 특이점은 이 기능 범위 밖이다.** 도크 보임 상태 저장 문제이며 존재만 알아 둔다.
- **OCP import 경로.** `src/zmx_optics3d/io/step_reader.py:48`의 `from OCP.OCP.collections import Sequence_TCollection_AsciiString`은 cadquery-ocp 8.0.1에서 정상 동작하는 경로다. 오타가 아니다. 다른 OCP 판으로 옮기면 이 줄부터 확인한다.
- **원본 설계 문서(복사 안 함).** 원본 `docs/architecture-ko.md`의 §2 계층(58행), §3 모듈 트리(92행), §5.5 GUI 부품 가져오기(500행), §7 GUI·스레딩(596행), §8 저장 형식(623행), §9 시험(637행)이 더 긴 설명이다. 원본 `README.md:36`은 OCP·fcl이 없으면 해당 시험이 skip이 아니라 실패한다고 적는다.
- 범위 밖: 광선 추적, 가우시안 빔, 관측면, 공차, 카탈로그, LLM 사양 추출.
