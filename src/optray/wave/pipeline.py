"""Surface-by-surface wave pipeline and its field cache (plan §2.3(a)-(c), M4; ``ENTRYPOINTS["wave_pipeline"]``).

:class:`WavePipeline` implements ``WavePipelineFactory`` / ``WavePipeline``; :meth:`WavePipeline.build_cache`
returns a :class:`PipelineCache` (``FieldCache``).

Flow
----
1. Source field and pilot on the source plane (below), chief ray traced from the source with the
   apertures removed (D20: apertures clip the field, not the reference path; a chief blocked by an
   aperture warns ``energy_loss``), parabasal 4×4 per surface around it (M3b).
2. The surfaces are grouped into operators by ``surface_model``:

   - ``ray`` / ``hybrid``: one call per glass element (the run of surfaces from air into glass back to air,
     cemented groups and Mangin mirrors included) in ELEMENT mode (``end_surface_index``), a mirror in air
     as one surface; ``surface_op.ray`` (a2) or ``surface_op.hybrid`` (a3). Single-surface a2 on strong
     surfaces aliases (I3 R2 M1), element mode does not (a3 delegates an element to a2).
   - ``thin``: ``surface_op.thin`` (a1) per refracting or reflecting surface, glass gaps by pop4.
   - every model: a PARAXIAL surface uses ``paraxial_element.operator``; an air-to-air surface that is not
     a mirror is skipped, or applied as a1 when it carries apertures (an iris: a pure aperture, no power, so
     the incoming pop4 binding below is kept across it, I4 R1 H2). An iris that the unclipped beam support
     (window section) passes whole is skipped too: it changes nothing, and an extra station would add a
     segment to it. Its plane is then reached by the affine walk of the enclosing gap, so on a stretched
     (tilted) gap ``at(S_iris)`` sits sub-µm off the iris hit (1° tilt), which no field quantity sees.
     COORDBRK and the image surface have no operator.

   Before a1, PARAXIAL and a single-surface a3 call (which may pick a1) the field is re-referenced to
   ``sphere_quad`` about the pilot Q, so the element phase folds into ``ref_Q`` instead of aliasing on the grid.
3. Every free gap (air or glass) is one :data:`propagator.pop4` segment; pop4 is the authoritative segment
   executor (route, legs, waist). After an a2/a3 element it is bound to the a2 ``theta_max_rad``; after a
   PARAXIAL surface it is bound to the Fresnel route (θ_max = 0, Debye criterion 0): a PARAXIAL lens is the
   ideal parabolic phase, and its focus is the Fresnel (paraxial) one by definition (AC-9(3)). For a laser
   the gap from the source to the first operator is analytic instead (free-space TEM00, exact; I4 R1 H1).
4. The cache keeps, per free segment, the start field (just after the previous operator), the end field,
   and the pilot-waist field when the waist lies in the segment; per element the input field and the
   operator factory for interior planes (below, "In-glass sections").

s labels (D19, the one rule for off-vertex hits)
------------------------------------------------
Every plane through the chief-ray hit of surface k (its input and output tangent planes, the a1 plane)
is labelled ``S_k = vertex_s_mm[k] + z_k``, with ``z_k`` the local z of the hit in surface k's frame. This
is the side-view display rule (``side_view_real``: ``vs[k] + loc[:, 2]``) and equals the unfolded chief
path whenever the chief meets the vertex (on-axis systems) or the vertex plane offsets cancel (MPD124:
76.2 − 7.44 = 68.76 mm, the path from the SURF 1 vertex). The source plane keeps its own label (below).
Between two consecutive stations (the source plane and the hits) s is affine in the chief path length,
so a gap of path L between labels S_a < S_b is walked as ``ds = (s − S_a)·L/(S_b − S_a)``; the field
always lands on the hit itself and the labels never jump (when L ≠ S_b − S_a, e.g. a tilted element,
the label is stretched over the gap). Operator outputs, pop4 results and the pilots are relabelled to
the requested s (``Field.s_mm`` is the label; the frame origin sits on the chief path). A hit whose label
falls below the previous one (a strongly curved off-vertex hit) is held at the previous label and warns
``s_clamped`` (the gap then has zero label width); that warning and a chief ray blocked at surface k apply to
the planes from surface k on (``warnings_at``), not to the planes before it. a2 labels its
own hits ``field.s_mm + Σ`` chief segments (I3 CCR fix-i3-surfaceop 3); interior planes are passed to
it in that labelling and relabelled back.

``FieldCache.at(s)`` at exactly a surface label is the field just after that surface (contract v1.2);
for an element's first surface that is the plane in the glass after it.

Source plane (contract ``SideViewData``, F-gui-7)
-------------------------------------------------
- Laser: ``s0 = min(waist_s_mm, −10)``; TEM00 with the source w0 and waist (pilot ``pilot_from_waist``),
  ``plane`` inside the Rayleigh range, else ``sphere_quad`` about the pilot. Every plane before the first
  operator is built analytically on its own beam (window ±``GAUSS_WINDOW_W``·w(s)), so a fiber-like waist
  far before the lens is sampled at the waist and still fits at the lens. M² is not modelled in the
  coherent cache (GSM modes are an intensity sum, ``sources/laser``; session/W5 work).
- Plane wave: ``s0 = min(−0.2·vertex_s_mm[-1], −10)``; anti-aliased uniform disc of the source diameter,
  pilot waist on that plane with w = a (D4σ/2 of a disc), R = ∞ (§2.3(b) "균일 구경").
- Point source: s range starts at ``−distance_mm``; the field starts on the input tangent plane of the
  first operator as an exact sphere about the point, filling ``na`` (uniform disc, pilot: that sphere,
  w = a); planes between the point and that surface are the same sphere scaled concentrically, and a plane
  behind the point raises ``ValueError``. The chief is aimed at the stop aperture centre (as the side view).
- LED: rejected (``ValueError``); LED sections are ``sources/led_section``.

Input field (contract v1.9 C1)
------------------------------
``input_field=(field, pilot)`` replaces the source-built field on its own plane; ``source`` still fixes λ,
the chief ray, the frame and the s range. :meth:`WavePipeline.input_plane` (per tier) returns that plane
(``s_mm``, ``frame``, ``n``, pitch and shape): the laser or plane-wave source plane s0, or a point source's
first-operator input tangent plane. The build checks the field against it (shape, pitch, s, frame, n, λ, and
the pilot's s, n, λ and frame) and raises ``ValueError`` when it is off. The rest of the build is unchanged and reads
only the field and its pilot (envelope rays, window, routes), so the source-built field passed back gives the
same cache bit for bit. Two differences: a laser's gap to the first operator is a pop4 segment (the analytic
TEM00 leg holds for TEM00 only), and for a point source the s range starts on the input plane (there is no
field behind it, ``ValueError`` as behind the point).

Routing pilot (W5 P3, ``wave/pilot_m2``)
----------------------------------------
After an a2/a3 element (``ray``/``hybrid``) a fan of ``ROUTE_RAYS``² rays from the unclipped input support (as the
envelope, so it never sees apertures, AC-10), weighted by the paraxial pilot's intensity, gives the element's output
beam: the minimax reference sphere and the embedded-M² pilot (:func:`~optray.wave.pilot_m2.fit_route`). When its
M² exceeds ``M2_ROUTE_MIN`` (or the beam already carries one from an earlier element) it replaces the paraxial pilot
for everything that walks the field:

- the element input is refined once, band-limited, to the pitch at which the residual against the fitted sphere
  meets Nyquist (up to the tier cap; ``nyquist`` when the cap stops it), the element runs once, and its output is put
  on that sphere (a2's own ratio refers to its paraxial sphere: LA1131 at w = 5 mm needed 2048² and stayed aliased,
  1.95; it now runs at 1036² with ratio ≤ 1);
- the free segments after it take the embedded pilot for the pop4 route, windows and anchors, the Fresnel-focus
  padding takes the beam's waist (√M² times the pilot's), and the Debye route is off (a Debye pupil of an aberrated
  beam needs a focal window of its ray spread, 2× the 1036² grid for LA1131 at w = 5 mm; the concentric route keeps
  the power);
- an iris passes the routing pilot on; a PARAXIAL or a1 surface goes back to the paraxial pilot.

``ideal_at`` and ``pilot_at`` stay paraxial (``_Segment.ideal``; AC-11). Effect (LA1131, 0.6328 µm, full tier): the
2.5 µm fiber at s = −46.3 kept 37 % from just after the lens on (a2 aliased at the 2048 cap, then fresnel2 through
the paraxial pilot's 34 µm virtual waist at s = −625 mm); w = 5 mm lost 1.3 % past the focus and took 15 s to build.
Both now keep the power within 1e-4 from the lens to 20 mm past the BFL.

Replay (contract v1.9 C2, ``ReplayableFieldCache``)
---------------------------------------------------
:meth:`PipelineCache.replay` runs another input on the same input plane (:attr:`PipelineCache.plane`) through
the frozen build (isoplanatic reuse, plan l.195): every free segment with the build's start window, pilot and
route (θ_max as bound, the Debye criterion the build's own anchor field gives), every operator with the build's
input pilot, re-reference, envelope window and Nyquist refinements, and the plane at ``out_s_mm`` from the
same anchor as :meth:`~PipelineCache.at`. pop4 runs the build call's recorded leg plan (``Pop4.plan``: leg kinds,
Fresnel pads, ASM windows, fresnel2 waist/output grids, caustic Debye grids). Nothing re-adapts (no reroutes, no
window fitting), so the build's own input gives ``at(s)`` bit for bit. Another input lands on ``at(s)``'s grid OR
warns ``nyquist`` and returns its own pitch (consumers resample, contract C3): a fresnel2 leg keeps the build's
grids only while the input's own band fits them (fresnel2's band rule); a wider band (a narrower beam, a tilt)
runs on its own grids, since the frozen waist window would truncate its focus (a TEM00 of half the build's width
read 2.7 % wide past the focus, silently; R3c F1). Other legs that land on another grid are put back on the build's
grid where the pitch matches (power-checked) and reported where it does not.
``replay_warnings()`` (per calling thread: the warnings of that thread's last replay) holds the calls' own warnings
plus ``nyquist`` when the input's mean tilt steps the phase
by more than ``NYQUIST_GRADIENT_LIMIT`` per pixel, when a free segment keeps less power than the build's own
call (the tilted beam left a frozen window, e.g. the fresnel2 focus grid that follows the on-axis spot), or
when putting a field back on the build's grid or cropping it to an operator's input window drops power; and
``energy_loss`` when the whole replay keeps less power than the build's own path to that plane by more than
``ENERGY_LOSS_WARN_REL`` (per-step losses below it add up: an HG60 replay on a TEM00 build kept 0.973 silently).
A laser cache whose source leg is the analytic TEM00 has no pop4 call to replay (``ValueError``: build it with
``input_field``); a point source has no field before its input plane.

Window and grid
---------------
- N = ``grid.n`` (full) or ``grid.preview_n`` (preview); pitch ``grid.dx_mm``/``dy_mm`` when given,
  else from the source's own beam: ``GAUSS_WINDOW_W``·w(s) for a laser plane, ``DISC_WINDOW_MARGIN``·a
  for a disc. Never from apertures (AC-10).
- Before an a2/a3 element the window is checked against the a2 ray envelope. The support it starts from
  is the unclipped one (I4 R1 M2): the larger of (i) the source envelope rays (from the source support,
  |u| > ``SUPPORT_REL_AMPLITUDE``·max, at ``ENVELOPE_FRACTIONS`` of it and ``ENVELOPE_DIRECTIONS`` azimuths,
  along the wavefront normals of the source reference or pilot), traced once through the whole system
  without apertures, on the element's input plane, and (ii) the source support/w ratio times the pilot w
  there (diffraction near a focus). Rays from that support are traced through the element to the output
  tangent plane, also without apertures; every ray is kept only while it meets each surface within its
  semi-diameter (where the glass is; the drawing radius sizes, it never clips, D20). The window is
  zero-padded (same pitch) to ``ENVELOPE_MARGIN`` × their largest landing radius, up to the tier cap. The
  Nyquist and energy reroutes below follow the computed field (a2's ratio over its lit, post-aperture
  pixels; pop4's power ratio), so a clipped beam may refine differently from an unclipped one.
- Fresnel focus: before a segment whose pop4 route is Fresnel into the pilot waist (``out_in`` /
  ``out_out``), the start window is zero-padded so the Fresnel waist pitch ``λ_m·d/(pad·L)`` is at most
  ``w0/FOCUS_PX_PER_W0`` (pilot waist radius per axis), up to the tier cap; when the cap stops it, the
  segment warns ``nyquist`` ("초점 표본 부족", I4 R1 L2).
- Nyquist reroute: an a2/a3 result with ``nyquist_ratio > 1`` is recomputed on a 2× finer input grid
  (band-limited Fourier interpolation, same window) while N stays within the tier cap (I3 R2 M1: element
  mode already beats a split, so the reroute refines the grid); the last result keeps its ``nyquist``
  warning when the cap is reached. Off with ``grid.auto_promote`` (AC-18). Example: LA1131 S1..S2
  filled to r = 11 mm is aliased by the singlet's own spherical aberration (nyquist 14.7 at 512²), so
  it ends at the cap with the warning.
- Energy reroute: a free segment whose pop4 power ratio is off by more than ``ENERGY_LOSS_WARN_REL``
  (a beam-following Fresnel grid too small for an aberrated focus, e.g. LA1131 a1 in glass through a
  virtual waist, 2.2 % at 512²) is recomputed with the start window doubled (zero padding) within the cap.
- Tier cap: ``grid.n_max`` (full); ``grid.n`` (preview), so a preview stays quick.
- Concentric → ASM hand-off (W5 P3b D3, ``Pop4.handoff``): pop4 cuts an inbound concentric leg where its scaled
  window stops holding the residual's spread (padding the input when needed). The build segment's plan is bound
  into the segment's prop, so ``at`` queries, waist anchors and replays use the build's cut and grid.
- One side of a focus: pop4 runs a call that it would route ``out_out`` through a waist outside the call's span as
  one concentric leg (``Pop4._legs``, W5 P3), for the build, ``at`` queries, waist anchors and replays alike.

Field cache
-----------
``at(s)`` is one pop4 call from the nearer anchor of the segment along the chief path (the pilot-waist
field, else the segment start), bound like the build (a2 θ_max, or the PARAXIAL Fresnel route), or, inside an
element, the hop from its glass gap's entry plane (below). Outside ``s_range()`` the first and last free
segments are extrapolated along the chief ray (free space continues; the session clamps per F-gui-14).
``ideal_at(s)`` is the pilot Gaussian intensity
``exp(k0·rᵀ Im(Q⁻¹) r)`` of the same plane (parabasal Q through the surfaces, ABCD in the gaps) on the
same grid, normalised to the source power; ``medium_mask(s)`` marks the pixels between the two sag
surfaces of a glass gap (inside their semi-diameters). A small LRU keeps the last queries, so
``at``/``ideal_at``/``medium_mask`` of one s cost one evaluation. ``warnings`` holds all build warnings;
:meth:`PipelineCache.warnings_at` (CCR engine-session 1, contract v1.8) returns, as a list, the warnings that
apply to the section at s: those of the source, of every operator and segment passed before the plane, the
grid adaptations of its piece, and the call that produces the section (the element operator to the interior
plane's entry and hop, or the pop4 call from the anchor, plus the call that made the waist anchor when it is used). A
warning from a later part of the same segment (e.g. a Debye leg past the plane) is not included.
``at(s)`` always returns a spatial field (never ``pupil_dc``).

Range end (``s_end_mm``, W7, contract v1.14 ``set_s_end``)
--------------------------------------------------------
``WavePipeline(..., s_end_mm=...)`` (keyword extension) past the image-surface label appends one free segment for the
planes image label → s_end; ``s_range()`` then ends at s_end. It starts where the last free segment starts (the last
surface's output, ``_Segment.branch``) and is planned over its whole span like any free gap (route, windows, Fresnel
focus padding, energy reroute, pilot, warnings), so a beam that keeps focusing or growing past the image surface is not
held to the image plane's frozen window: its planes equal a build whose image surface sits at s_end, bit for bit. The
last segment and every plane of the old range are untouched, the image-label plane included (still that segment's end
field). None, or an end not past the image label, builds today's cache.

In-glass sections (W6 perf-cache)
--------------------------------
A plane inside an a2/a3 element lies in the glass gap after one of its surfaces. Its field is the element operator to
that gap's entry plane (the plane through the surface's chief hit, ``out_s_mm`` = its label; one operator call per gap
and tier; the operator and its map are dropped once the entry is made, I6 R1 M4), then one pop4 call in the gap's medium
over the chief path to the plane, θ_max bound to the entry's a2 value as after any a2 element. The free gap is
homogeneous, so the hop is the scalar wave solution (exact-sphere concentric transfer plus residual BL-ASM for these
converging beams): it keeps the power exactly and adds the diffraction that the geometric a2 map to each plane left out
(user decision 2026-10-23, on the lead's W6 proposal: a wave hop in the glass is the spec's
"면별 파동 전파, 렌즈 내부 포함"). Against that former a2-to-the-plane section (AC-18 beam):

- LA1131 ≤ 4.2e-4 complex / 6.6e-6 intensity rel L2 and AL100200G ≤ 1.6e-3 / 3.1e-5, the same at 512² and 1024²,
  while each path changes by only 1e-5 between those grids: converged, so physics (diffraction).
- 45-089 (its r = 1.25 mm apertures clip 4.5 % of the 1 mm beam) ≤ 2.7e-2 / 6.8e-3. The difference sits in the
  diffraction of that hard clip edge, which neither path resolves: each changes by 1.2e-2 from 512² to 1024², all of
  it in that edge's region (the beam core within r = 1 mm agrees to 1e-4 at s = 0.985). That is edge sampling, shared
  with any field behind a clipping aperture; a2 did not converge there either, so it is no fallback. Such sections
  warn (user decision 2026-10-23): ``nyquist`` "[유리 내부 a→b mm] 구경 가장자리 회절 표본 부족: 구경에서 잘린 전력 X %,
  격자 의존 오차 가능", once per section (and per replay) of a gap whose entry operator's apertures clip at least
  ``EDGE_CLIP_WARN_REL`` (= ``ENERGY_LOSS_WARN_REL``, 1 %) of its input: the clip is ``1 − energy_ratio /
  map_energy_ratio`` (v1.12, the map's numeric share left out). On the AC-18 beam 45-089 clips 4.5 % (warns), LA1131
  and AL100200G 0 (their apertures are far outside the beam); LA1131 at w0 = 8 mm (AC-10's clipped case) clips 0.66 %
  and stays silent, as its power checks do.
- Steep residuals warn as on every free segment: the concentric leg's lit-pixel watch (N15) runs on the hop output.
- Exit surface: the chain keeps the element operator (a single-surface a2 on a strong exit surface aliases, I3 R2 M1).
  The hop to the exit plane carried through that surface alone matches the chain's field after it to the same bound
  (LA1131 4.1e-4, AL100200G 1.6e-3), so sections do not jump at the exit beyond the in-glass deviation.

A section costs the hop (~0.06 s at 512²) instead of a fresh a2 trace (0.35-0.72 s). An entry plane is made on
first use (0.3-0.55 s at 512², 55-120 ms on the 256² preview), or ahead of it by :meth:`PipelineCache.warm_interiors`,
which the session calls in the background after ``ready`` (not in the build: it would add an a2 call per gap to the
AC-18 rebuild clock); a query waits only for its own gap's entry. The preview tier takes the same path. Surface
planes (path 0) are the entry itself, as before. pop4's route note ``fresnel_invalid`` is left out of a hop's warnings
(a section of the a2 path had none); a replay to an interior plane runs the entry operator (made again on the
first replay of the gap, which traces the build's map once and keeps it) and the hop on
the plan of the ``at()`` call for that plane.

Power ledger (I5 R3c F4, build side): every free segment and every operator whose span has no explicit aperture
multiplies its unwarned power ratio into a numeric-loss ledger (a step that warned ``energy_loss`` already reported
its loss and counts as 1). A segment section whose ledger × the loss within its segment falls below
``1 − ENERGY_LOSS_WARN_REL`` with no ``energy_loss`` among its warnings gets ``energy_loss`` "누적 전력 손실":
sub-threshold losses (0.65 % per 100 mm of a disc's edge diffraction past its window) add up instead of staying
silent. Physical clipping (D20 apertures) never enters it: an operator WITH apertures in its span enters with its
numeric share alone, ``map_energy_ratio`` (contract v1.12: the map's power ratio with the apertures excluded; 1 when
the operator reports none, e.g. PARAXIAL), unless it warned ``energy_loss`` itself (I5 R3d N9). Element interior
sections are not checked (the in-glass hop keeps the power; its entry plane is the element operator's).

Cancel: :meth:`WavePipeline.build_cache` checks the token between operators and segments and raises
``concurrent.futures.CancelledError``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace

import numpy as np
import scipy.fft as sfft
from numpy.typing import NDArray

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import Frame, RayBundle, RayFailure, TraceResult
from optray.contracts.source_imaging_types import LaserSource, LedSource, PointSource, Source
from optray.contracts.wave_types import (
    APERTURE_SUPERSAMPLE,
    ENERGY_LOSS_WARN_REL,
    FIELD_DTYPE,
    NYQUIST_GRADIENT_LIMIT,
    CancelToken,
    Field,
    GridSpec,
    InputPlane,
    Medium,
    PilotState,
    PropResult,
    Representation,
    SurfaceModel,
    WaveWarning,
    pilot_from_waist,
    sphere_exact_phase,
)
from optray.contracts.zmx_types import LensSystem, Surface
from optray.geometry.apertures import aperture_pass
from optray.geometry.basis import initial_basis, transport_basis
from optray.geometry.frames import surface_frames, vertex_s_mm
from optray.paraxial.parabasal import parabasal_matrices, tangent_bases
from optray.trace.aiming import aim_chief_ray
from optray.trace.tracer import trace
from optray.wave import cancel as wcancel
from optray.wave import fft as wfft
from optray.wave.pilot import is_in, near_caustic_warning, segment_route, waist_plane_s_mm
from optray.wave.pilot import propagate as propagate_pilot
from optray.wave.pilot_m2 import M2_ROUTE_MIN, RouteFit, fit_route, nyquist_ratio, sphere_cosines
from optray.wave.propagators.fresnel2 import band_half_width_px
from optray.wave.propagators.pop4 import (
    BAND_TAIL_REL,
    MEASURED_STEP_LIMIT,
    SUPPORT_REL_AMPLITUDE,
    PowerLoss,
    debye_estimate_rad,
    lit_phase_step,
    theta_max_rad,
)

__all__ = ["PipelineCache", "WavePipeline"]

F64 = NDArray[np.float64]

LEAD_MM = 10.0  # SideViewData: a laser or plane-wave source starts at least this far before SURF 1
LEAD_FRACTION = 0.2  # SideViewData: plane wave starts at −0.2·vertex_s_mm[-1]
GAUSS_WINDOW_W = 3.0  # laser window half-width in beam radii (tail power exp(−18))
DISC_WINDOW_MARGIN = 1.25  # disc window half-width over its radius (the a2 oracle's margin, I3)
ENVELOPE_MARGIN = 1.02  # window half-width over the landing radius of the support-edge rays
ENVELOPE_FRACTIONS = (0.5, 1.0)  # envelope rays at these fractions of the support half-widths
ENVELOPE_DIRECTIONS = 8  # azimuths per fraction
FOCUS_PX_PER_W0 = 4.5  # Fresnel waist pitch ≤ w0/4.5; a disc's Airy r1 ≈ 1.92·w0 then has ≥ 8.6 px (AC-9(1))
POINT_MAX_NA = 0.999999  # a point source's cone is capped just below 90 degrees
POINT_MIN_R_REL = 1e-6  # planes closer to a point source than this fraction of its first-surface distance are clamped
CLIP_RADII = 9  # an iris is tested on this many rings (centre included) of the unclipped support ...
CLIP_AZIMUTHS = 32  # ... times this many azimuths
S_TOL_MM = 1e-9  # labels this close are the same plane
LRU_QUERIES = 8  # at/ideal_at/medium_mask of the last planes
QUERY_WAIT_POLL_S = 0.02  # a query waiting for another thread's evaluation of its plane polls its token
FROZEN_QUERIES = 64  # frozen at()/replay calls and waist-anchor decisions kept per segment
MASK_SLAB_RADII = 65  # medium_mask: sag samples per radius and ...
MASK_SLAB_AZIMUTHS = 64  # ... azimuths over each face's disc for the glass's bounding cylinder
MASK_CLEAR_MM = 0.1  # a plane farther than this from that cylinder skips the sag evaluation
EDGE_CLIP_WARN_REL = ENERGY_LOSS_WARN_REL  # in-glass sections: an element aperture clipping this much warns
TILT_SCREEN_RAD = 1e-3  # _tilt_note: a complex64 step this far below the limit is clean (its error is ~1e-5 rad)
FRAME_MATCH_TOL = 1e-9  # field axes vs tangent_bases before the parabasal seed is passed
ROUTE_RAYS = 41  # routing ray fan per axis over the unclipped element input support (pilot_m2)


# --- small field helpers ----------------------------------------------------------------------------


def _resolve(key: str) -> Callable[..., object]:
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _coords(shape: tuple[int, ...], dx: float, dy: float) -> tuple[F64, F64]:
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


_POWERS: weakref.WeakKeyDictionary[Field, float] = weakref.WeakKeyDictionary()  # a Field is frozen: P never changes


def _power(field: Field) -> float:
    """Σ|u|²·dx·dy, kept per Field object (a replay asks again for the build's own fields and its input)."""
    p = _POWERS.get(field) if isinstance(field, Field) else None
    if p is None:
        p = float(np.sum(np.abs(field.u) ** 2, dtype=np.float64)) * field.dx * field.dy
        if isinstance(field, Field):
            _POWERS[field] = p
    return p


def _ref_phase(field: Field, x: F64, y: F64) -> F64:
    rep = field.representation
    if rep == "plane":
        return np.zeros(np.broadcast_shapes(x.shape, y.shape))
    if rep == "sphere_quad":
        c = np.linalg.inv(np.asarray(field.ref_Q)).real
        return -0.5 * field.k0_per_mm * (c[0, 0] * x * x + (c[0, 1] + c[1, 0]) * x * y + c[1, 1] * y * y)
    return sphere_exact_phase(x, y, field.ref_R, field.k0_per_mm, field.n)


def _sphere_quad_factor(field: Field, ref_q: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """``exp(i(φ_ref − φ_new))`` that re-references ``field`` to ``sphere_quad`` about ``ref_q`` (phases in float64)."""
    if field.representation == "pupil_dc":
        raise ValueError("pipeline: a pupil_dc field cannot be re-referenced")
    x, y = _coords(field.u.shape, field.dx, field.dy)
    c = np.linalg.inv(np.asarray(ref_q, np.complex128)).real
    new_ref = -0.5 * field.k0_per_mm * (c[0, 0] * x * x + (c[0, 1] + c[1, 0]) * x * y + c[1, 1] * y * y)
    return np.exp(1j * (_ref_phase(field, x, y) - new_ref))


def _as_sphere_quad(field: Field, ref_q: NDArray[np.complex128], factor: NDArray[np.complex128] | None = None) -> Field:
    """The same full field against ``sphere_quad`` about ``ref_q``; ``factor`` is that field's
    :func:`_sphere_quad_factor` when the caller keeps it."""
    factor = _sphere_quad_factor(field, ref_q) if factor is None else factor
    u = (field.u * factor).astype(FIELD_DTYPE)
    return replace(field, u=u, representation="sphere_quad", ref_Q=ref_q, ref_R=None)


def _centred_resize(u: NDArray, shape: tuple[int, int]) -> NDArray:
    """Zero-pad or crop to ``shape`` keeping the centre pixel ``n // 2`` on each axis."""
    out = np.zeros(shape, dtype=u.dtype)
    src, dst = [], []
    for n, m in zip(u.shape, shape, strict=True):
        k = min(n, m)
        src.append(slice(n // 2 - k // 2, n // 2 - k // 2 + k))
        dst.append(slice(m // 2 - k // 2, m // 2 - k // 2 + k))
    out[tuple(dst)] = u[tuple(src)]
    return out


def _pad_to(field: Field, shape: tuple[int, int]) -> Field:
    if shape == field.u.shape:
        return field
    return replace(field, u=_centred_resize(np.asarray(field.u), shape))


def _upsample2(field: Field) -> Field:
    """Band-limited 2× refinement (same window, half the pitch) by zero-padding the centred spectrum."""
    ny, nx = field.u.shape
    spec = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(np.asarray(field.u, np.complex128))))
    big = _centred_resize(spec, (2 * ny, 2 * nx))
    u = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(big))) * 4.0
    return replace(field, u=u.astype(FIELD_DTYPE), dx=0.5 * field.dx, dy=0.5 * field.dy)


def _refine(field: Field, shape: tuple[int, int]) -> Field:
    """Band-limited refinement to ``shape`` (same window, pitch × n/n′) by zero-padding the centred spectrum."""
    ny, nx = field.u.shape
    spec = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(np.asarray(field.u, np.complex128))))
    u = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(_centred_resize(spec, shape)))) * (
        shape[0] * shape[1] / (ny * nx)
    )
    return replace(field, u=u.astype(FIELD_DTYPE), dx=field.dx * nx / shape[1], dy=field.dy * ny / shape[0])


def _fitted_reference(fit: RouteFit) -> tuple[Representation, tuple[float, float] | None]:
    """The reference sphere of a routing fit: ``sphere_exact`` with R = 1/c per axis, ``plane`` when both are flat."""
    cx, cy = fit.curvature
    if cx == 0.0 and cy == 0.0:
        return "plane", None
    return "sphere_exact", (1.0 / cx if cx else math.inf, 1.0 / cy if cy else math.inf)


def _rereference(field: Field, ref: tuple[Representation, tuple[float, float] | None]) -> Field:
    """The same full field against the reference ``ref`` (``plane`` or ``sphere_exact``), phases in float64."""
    rep, radii = ref
    x, y = _coords(field.u.shape, field.dx, field.dy)
    new = (
        np.zeros(np.broadcast_shapes(x.shape, y.shape))
        if radii is None
        else sphere_exact_phase(x, y, radii, field.k0_per_mm, field.n)
    )
    u = (field.u * np.exp(1j * (_ref_phase(field, x, y) - new))).astype(FIELD_DTYPE)
    return replace(field, u=u, representation=rep, ref_Q=None, ref_R=radii)


def _support_half_widths(field: Field) -> tuple[float, float]:
    amp = np.abs(field.u)
    sup = amp > SUPPORT_REL_AMPLITUDE * float(amp.max(initial=0.0))
    if not sup.any():
        return 0.0, 0.0
    ny, nx = field.u.shape
    iy, ix = np.nonzero(sup)
    return float(np.abs(ix - nx // 2).max()) * field.dx, float(np.abs(iy - ny // 2).max()) * field.dy


def _even_cells(half_mm: float, d: float, n_now: int, cap: int) -> int:
    """Even sample count ≥ ``n_now`` holding ``±half_mm`` at pitch ``d``, at most ``max(cap, n_now)``."""
    want = 2 * math.ceil(half_mm / d) + 2
    return max(n_now, min(max(cap, n_now), want + want % 2))


def _hop_warnings(res: PropResult) -> tuple[WaveWarning, ...]:
    """An in-glass hop's warnings without pop4's route note ``fresnel_invalid`` (ε_F too large, "concentric 경로
    사용"): it names the route taken, not a defect of the section, and the a2 section the hop replaces had none."""
    return tuple(w for w in res.warnings if w[0] != "fresnel_invalid")


def _recording(prop: Callable[..., PropResult]) -> tuple[Callable[..., PropResult], list | None]:
    """``prop`` set to record its leg plan (``Pop4.record``) and the list it records into; ``prop`` itself and None
    when it cannot (not a pop4, or a plan bound already)."""
    if getattr(prop, "record", 0) is not None or getattr(prop, "plan", 0) is not None:
        return prop, None
    record: list = []
    return replace(prop, record=record), record  # type: ignore[type-var]


def _keep(lru: OrderedDict, key: object, value: object, lock: threading.Lock) -> None:
    """``lru[key] = value``, the oldest entries dropped beyond ``FROZEN_QUERIES``."""
    with lock:
        lru[key] = value
        lru.move_to_end(key)
        while len(lru) > FROZEN_QUERIES:
            lru.popitem(last=False)


def _relabel(field: Field, pilot: PilotState, s_mm: float) -> tuple[Field, PilotState]:
    if field.s_mm == s_mm and pilot.s_mm == s_mm:
        return field, pilot
    return replace(field, s_mm=s_mm), replace(pilot, s_mm=s_mm)


def _frame(ex: F64, ey: F64, ez: F64, origin: F64) -> Frame:
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = ex, ey, ez, origin
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


def _axes(frame: Frame) -> tuple[F64, F64, F64, F64]:
    m = np.asarray(frame.matrix, dtype=np.float64)
    return m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3]


def _ray_cosines(field: Field, pilot: PilotState, x: F64, y: F64) -> tuple[F64, F64]:
    """Direction cosines along the frame x/y of the wavefront normals at plane points (x, y): the exact (anamorphic)
    sphere of a ``sphere_exact`` field, else ``Re(Q⁻¹)·r/n`` of ``ref_Q`` or the pilot."""
    if field.representation == "sphere_exact":  # the exact anamorphic normals (R3b LOW 11)
        curv = tuple(0.0 if math.isinf(r) else 1.0 / r for r in field.ref_R)
        a, b = sphere_cosines(np.asarray(x, np.float64), np.asarray(y, np.float64), curv)  # type: ignore[arg-type]
        return a, b
    q = field.ref_Q if field.representation == "sphere_quad" else pilot.Q
    c = np.linalg.inv(np.asarray(q)).real / field.n
    return c[0, 0] * x + c[0, 1] * y, c[1, 0] * x + c[1, 1] * y


# --- cache pieces -----------------------------------------------------------------------------------


@dataclass(eq=False)
class _Segment:
    """Free gap ``[lo, hi]`` (labels) of chief path ``length`` in ``medium``, walked by ``prop`` (pop4)."""

    lo: float
    hi: float
    length: float
    medium: Medium
    prop: Callable[..., PropResult]
    start: tuple[Field, PilotState]
    end: tuple[Field, PilotState]
    origin_d: float = 0.0  # path offset of ``start`` (the segment length for a backward segment)
    waist: tuple[Field, PilotState] | None = None  # field on the pilot waist plane (path offset waist_d)
    waist_d: float = math.nan
    prior: tuple[WaveWarning, ...] = ()  # warnings from the source up to ``start`` (warnings_at)
    notes: tuple[WaveWarning, ...] = ()  # grid adaptations of this segment (apply to every plane in it)
    end_warnings: tuple[WaveWarning, ...] = ()  # the build call over the whole segment (its end plane)
    waist_warnings: tuple[WaveWarning, ...] = ()  # the call that produced the waist anchor
    analytic: bool = False  # the TEM00 source leg (no pop4 call to replay)
    ideal: PilotState | None = None  # paraxial pilot at ``start`` when a routing pilot walks the field (ideal_at)
    waist_call_d: float | None = None  # the waist anchor came from its own call over this path (None: segment extras)
    plans: dict = dataclasses.field(default_factory=dict)  # replay: frozen props of the build's calls per (anchor, ds)
    kept_before: float = 1.0  # build: the numeric power ledger at ``start`` (R3c F4, ``_unwarned_ratio``)
    branch: bool = False  # s_end_mm: starts where the segment before it starts, serves only the planes past its end
    queried: OrderedDict = dataclasses.field(default_factory=OrderedDict)  # the same for at() calls (bounded)
    anchors: OrderedDict = dataclasses.field(default_factory=OrderedDict)  # waist_anchor(d) per d (bounded)
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def path(self, s: float) -> float:
        return 0.0 if self.hi <= self.lo else (s - self.lo) * self.length / (self.hi - self.lo)

    def waist_anchor(self, d: float) -> bool:
        """Whether the plane at path offset ``d`` comes from the pilot-waist anchor: the nearer anchor, except that a
        plane the start anchor reaches with ONE concentric leg comes from the start (W5 P3, arch-caustic D6: the
        backward concentric from a caustic-Debye waist read +2 % at s = 30 for LA1131 at w = 5 mm). Kept per ``d``:
        the build is frozen, and the leg check costs an FFT (I5 R3d). A span from the start across its pilot's waist
        plane skips the check: it never routes as one concentric leg (Drain #6: most appended-segment planes)."""
        with self.lock:
            hit = self.anchors.get(d)
        if hit is not None:
            return hit
        out = self._waist_anchor(d)
        _keep(self.anchors, d, out, self.lock)
        return out

    def _waist_anchor(self, d: float) -> bool:
        if self.waist is None or not abs(d - self.waist_d) < abs(d - self.origin_d):
            return False
        prop, (f0, p0) = self.prop, self.start
        if not hasattr(prop, "_legs") or not hasattr(prop, "_route"):
            return True
        ds = d - self.origin_d
        s1 = p0.s_mm + ds
        if min(p0.s_mm, s1) < waist_plane_s_mm(p0) < max(p0.s_mm, s1):
            return True  # across the waist plane: an ASM, Debye or two-sided leg (waist_anchor)
        _, _, route, cur = prop._route(f0, p0, ds)
        legs = prop._legs(route, cur, p0)
        if [kind for kind, _, _ in legs] != ["concentric"]:
            return True
        cut = prop.handoff[0] if getattr(prop, "handoff", None) else None
        return cut is not None and min(legs[0][1], legs[0][2]) < cut < max(legs[0][1], legs[0][2])  # a D3 cut: 2 legs

    def keep(self, anchor: Field, ds: float, res: PropResult, record: list | None, build: bool) -> None:
        """Freeze the segment prop's call of ``ds`` from ``anchor`` as it just ran (``res``, ``record``) for
        :meth:`frozen`: the Debye criterion that call estimated (``debye_criterion_rad``; 0 when it gave none) and
        its recorded plan. A build call is kept for the cache's life, an ``at()`` call in a bounded LRU."""
        if record is None:
            return
        prop = self.prop
        if getattr(prop, "debye_rad", 0.0) is None:
            est = res.diagnostics.get("debye_criterion_rad")
            prop = replace(prop, debye_rad=0.0 if est is None else est)  # type: ignore[type-var]
        prop = replace(prop, plan=tuple(record))  # type: ignore[type-var]
        if build:
            with self.lock:
                self.plans[(id(anchor), ds)] = prop
        else:
            _keep(self.queried, (id(anchor), ds), prop, self.lock)

    def ideal_at(self, d: float, s: float, frame: Frame) -> PilotState | None:
        """The paraxial pilot at path offset ``d`` (label ``s``, on ``frame``), None without a routing pilot."""
        if self.ideal is None:
            return None
        return replace(propagate_pilot(self.ideal, d - self.origin_d), s_mm=s, frame=frame)

    def ideal_end(self) -> PilotState:
        """The pilot an operator after this segment takes: the paraxial one (the routing pilot without one)."""
        end = self.ideal_at(self.length, self.hi, self.end[1].frame)
        return self.end[1] if end is None else end

    def frozen(self, anchor: tuple[Field, PilotState], ds: float) -> Callable[..., PropResult]:
        """``prop`` with the route frozen to the build's field for a call of ``ds`` from ``anchor``: θ_max is bound
        already, the Debye criterion is the one pop4 estimates from the build's anchor field (0 when it gives none,
        the same route), and the leg plan (kinds, cuts, Fresnel pads: ``Pop4.plan``) is the one the call on the
        build's anchor field makes (recorded once per anchor and ``ds``), so another input on the same plane takes
        the same legs and grids (rca-mask C2). The build's own calls and recent ``at()`` calls froze themselves as
        they ran (:meth:`keep`); any other call is re-run once on the anchor to record it (prof-mask: −1.6 s per
        mask job)."""
        key = (id(anchor[0]), ds)
        with self.lock:
            prop = self.plans.get(key) or self.queried.get(key)
        if prop is not None:
            return prop
        prop = self.prop
        if getattr(prop, "debye_rad", 0.0) is None:
            est = debye_estimate_rad(anchor[0], anchor[1], ds)
            prop = replace(prop, debye_rad=0.0 if est is None else est)  # type: ignore[type-var]
        if getattr(prop, "plan", 0) is None:
            record: list = []
            replace(prop, record=record)(anchor[0], anchor[1], ds, self.medium)  # type: ignore[type-var]
            prop = replace(prop, plan=tuple(record))  # type: ignore[type-var]
        _keep(self.queried, key, prop, self.lock)
        return prop


@dataclass(eq=False)
class _Interior:
    """Element ``[lo, hi]`` (labels of its first and last hit). An interior plane lies in the glass gap after one of
    its surfaces: the element operator to that gap's entry plane (``out_s_mm`` = the surface's hit, a2 labelling
    ``a2_s``; computed once per gap and kept), then a same-medium ``hop`` (pop4, θ_max bound to the entry's a2 value
    as after any a2 element) over the path to the plane (module docstring, "In-glass sections")."""

    lo: float
    hi: float
    start: tuple[Field, PilotState]
    build: Callable[[float], Callable[[Field, PilotState], PropResult]]
    a2_s: Callable[[float], float]
    prior: tuple[WaveWarning, ...] = ()  # warnings up to the element input, its grid adaptations included
    gaps: tuple[tuple[float, Medium], ...] = ()  # per glass gap: entry plane (a2 labelling) and medium
    hop: Callable[..., PropResult] | None = None
    entries: dict = dataclasses.field(default_factory=dict)  # gap -> (entry-plane result, bound hop)
    replay_ops: dict = dataclasses.field(default_factory=dict)  # gap -> entry operator of the replays (on first use)
    queried: OrderedDict = dataclasses.field(default_factory=OrderedDict)  # frozen hops per (gap, path), bounded
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    gates: dict = dataclasses.field(default_factory=dict)  # gap -> the lock its entry is made under

    def gap(self, s: float) -> tuple[int, float]:
        """The glass gap holding plane ``s`` (the last entry at or before it, as a2's s rule) and the path to it."""
        t = self.a2_s(s)
        i = max(j for j, (a, _) in enumerate(self.gaps) if a <= t + S_TOL_MM or j == 0)
        return i, t - self.gaps[i][0]

    def entry(self, i: int) -> tuple[PropResult, Callable[..., PropResult]]:
        """Gap ``i``'s entry-plane result on the element input and the hop bound to it (made once, by the first
        caller; the gaps of one element are made independently, so a query never waits for another gap). The entry
        operator is dropped with its map once the entry is made (I6 R1 M4: ~55 MB per gap at 1024² that a section
        never reads again); a replay makes its own (:meth:`replay_op`)."""
        with self.lock:
            hit = self.entries.get(i)
            if hit is not None:
                return hit
            gate = self.gates.setdefault(i, threading.Lock())
        with gate:
            with self.lock:
                hit = self.entries.get(i)
            if hit is None:
                op = self.build(self.gaps[i][0])
                res = op(*self.start)
                theta = res.diagnostics.get("theta_max_rad")
                hop = self.hop
                if theta is not None and getattr(hop, "theta_max_rad", 0.0) is None:
                    hop = replace(hop, theta_max_rad=float(theta))  # type: ignore[type-var]
                hit = (res, hop)
                with self.lock:
                    self.entries[i] = hit
            return hit

    def replay_op(self, i: int) -> Callable[[Field, PilotState], PropResult]:
        """Gap ``i``'s entry operator for replays, made on the first replay and kept: its first call traces the map
        again, which is the build's map (the same input plane, grid, reference and pilot), so a replay equals one on
        the build's own operator bit for bit."""
        with self.lock:
            op = self.replay_ops.get(i)
            if op is None:
                op = self.replay_ops[i] = self.build(self.gaps[i][0])
            return op

    def section(self, s: float) -> tuple[PropResult, tuple[WaveWarning, ...]]:
        """The field on plane ``s`` and the warnings of the calls that made it (entry operator, hop)."""
        i, d = self.gap(s)
        res, hop = self.entry(i)
        edge = self.edge_note(i, res)
        if abs(d) <= S_TOL_MM:
            return res, (*res.warnings, *edge)
        call, record = _recording(hop)
        out = call(res.field, res.pilot, d, self.gaps[i][1])
        if record is not None:
            est = out.diagnostics.get("debye_criterion_rad")
            frozen = replace(hop, debye_rad=0.0 if est is None else est, plan=tuple(record))  # type: ignore[type-var]
            _keep(self.queried, (i, d), frozen, self.lock)
        return out, (*res.warnings, *edge, *_hop_warnings(out))

    def edge_note(self, i: int, res: PropResult) -> tuple[WaveWarning, ...]:
        """``nyquist`` (one, for every section of gap ``i``) when the entry operator's apertures clip at least
        ``EDGE_CLIP_WARN_REL`` of its input, ``1 − energy_ratio / map_energy_ratio`` (contract v1.12: the map's own
        share left out): the hard edge's diffraction in the glass is under-sampled (module docstring, "In-glass
        sections"). Values are unchanged."""
        total, numeric = res.diagnostics.get("energy_ratio"), res.diagnostics.get("map_energy_ratio")
        if total is None or not numeric:
            return ()
        clip = 1.0 - total / numeric
        if not clip >= EDGE_CLIP_WARN_REL:
            return ()
        a = self.gaps[i][0]
        b = self.gaps[i + 1][0] if i + 1 < len(self.gaps) else self.a2_s(self.hi)
        text = (
            f"[유리 내부 {a:.6g}→{b:.6g} mm] 구경 가장자리 회절 표본 부족: 구경에서 잘린 전력 {100.0 * clip:.2f} %, "
            "격자 의존 오차 가능"
        )
        return (("nyquist", text),)

    def replay_entry(self, i: int, field: Field, pilot: PilotState, notes: list[WaveWarning]) -> PropResult:
        """A replay's operator input ``field`` (the build's input pilot) to gap ``i``'s entry plane, on the replay
        operator (:meth:`replay_op`)."""
        res = self.replay_op(i)(field, pilot)
        notes.extend(res.warnings)
        notes.extend(self.edge_note(i, res))  # the replay's own clip at the element's apertures
        return res

    def replay_hop(self, s: float, res: PropResult, ref: Field, notes: list[WaveWarning]) -> Field:
        """A replayed entry ``res`` to plane ``s``: the hop on the route and plan of the ``at()`` call for that plane
        (frozen); ``ref`` = ``at(s)``."""
        i, d = self.gap(s)
        built, hop = self.entry(i)
        if abs(d) <= S_TOL_MM:
            return res.field
        with self.lock:
            frozen = self.queried.get((i, d))
        if frozen is None:  # not queried lately: freeze the build's call as frozen() does
            frozen = hop
            if getattr(hop, "debye_rad", 0.0) is None:
                est = debye_estimate_rad(built.field, built.pilot, d)
                frozen = replace(hop, debye_rad=0.0 if est is None else est)  # type: ignore[type-var]
            call, record = _recording(frozen)
            if record is not None:
                call(built.field, built.pilot, d, self.gaps[i][1])
                frozen = replace(frozen, plan=tuple(record))  # type: ignore[type-var]
            _keep(self.queried, (i, d), frozen, self.lock)
        out = frozen(res.field, res.pilot, d, self.gaps[i][1])
        out = replace(out, warnings=_hop_warnings(out))
        _pop_notes(out, res.field, built.field, ref, notes)
        return out.field


Piece = _Segment | _Interior


@dataclass(eq=False)
class _OpStep:
    """One operator of the build, frozen for :meth:`PipelineCache.replay`: the input preparation (re-reference to
    ``ref_q``, window ``shape``, ``n_up`` 2× refinements) and the operator, with the build's input pilot."""

    end_label: float
    pilot: PilotState
    ref_q: NDArray[np.complex128] | None
    shape: tuple[int, int]
    n_up: int
    call: Callable[[Field, PilotState], PropResult]
    interior: _Interior | None = None
    refine: tuple[int, int] | None = None  # routed element: the one band-limited refinement of its input
    post: tuple[Representation, tuple[float, float] | None] | None = None  # routed element: the fitted reference
    factor: tuple[tuple, NDArray[np.complex128]] | None = None  # the last re-reference factor and its field key

    def prepare(self, field: Field, notes: list[WaveWarning] | None = None) -> Field:
        """The operator input as the build prepared it; a replay field cropped to the build's window by more than
        ``ENERGY_LOSS_WARN_REL`` of its power adds a power ``nyquist`` to ``notes`` (I5 R3b M4). The re-reference
        factor depends on the field's grid and reference only, the same on every replay of the frozen chain: kept."""
        if self.ref_q is not None:
            ref_q = None if field.ref_Q is None else np.asarray(field.ref_Q).tobytes()
            key = (field.u.shape, field.dx, field.dy, field.wl0_um, field.n, field.representation, ref_q, field.ref_R)
            kept = self.factor
            if kept is None or kept[0] != key:
                kept = self.factor = (key, _sphere_quad_factor(field, self.ref_q))
            field = _as_sphere_quad(field, self.ref_q, kept[1])
        p_in = _power(field) if notes is not None and field.u.shape != self.shape else 0.0
        field = _pad_to(field, self.shape)
        if p_in > 0.0 and 1.0 - _power(field) / p_in > ENERGY_LOSS_WARN_REL:
            kept = _power(field) / p_in
            text = f"replay s = {field.s_mm:.6g} mm: 연산자 입력 창 밖 전력 {1.0 - kept:.3g}"
            notes.append(PowerLoss("nyquist", text, kept))  # type: ignore[union-attr]
        for _ in range(self.n_up):
            field = _upsample2(field)
        if self.refine is not None and self.refine != self.shape:
            field = _refine(field, self.refine)
        return field

    def finish(self, field: Field) -> Field:
        return field if self.post is None else _rereference(field, self.post)


@dataclass(frozen=True)
class _Op:
    kind: str  # "element" (a2/a3/a1 by model), "paraxial", "aperture" (a1 on an air-air surface)
    first: int
    end: int


@dataclass(frozen=True)
class _GlassGap:
    k: int
    j: int
    frame_k: F64
    frame_j: F64
    sign_k: float  # +1 when the chief leaves surface k along its local +z
    sign_j: float  # +1 when the chief arrives at surface j along its local +z
    radius_k: float
    radius_j: float


class PipelineCache:
    """``FieldCache`` over the pipeline pieces (module docstring)."""

    def __init__(
        self,
        pieces: list[Piece],
        s_range: tuple[float, float],
        is_preview: bool,
        source_power: float,
        glass_gaps: tuple[_GlassGap, ...],
        surfaces: tuple[Surface, ...],
        warnings: tuple[WaveWarning, ...],
        waist_s_mm: tuple[float, ...],
    ) -> None:
        self.is_preview = is_preview
        self._pieces = pieces
        self._range = s_range
        self._power = source_power
        self._gaps = glass_gaps
        self._slabs: dict[int, tuple] = {}  # medium_mask: each glass gap's bounding cylinder (``_slab``)
        self._surfaces = surfaces
        self.warnings = warnings
        self.waist_s_mm = waist_s_mm
        self.floor_s_mm: float | None = None  # a point source: nothing behind the emitter plane
        self.image_end: tuple[float, _Segment] | None = None  # s_end_mm: the image label and the segment ending there
        self.located: tuple[tuple[float, WaveWarning], ...] = ()  # (label, warning) of a surface, from it on
        self.plane: InputPlane | None = None  # where the build's input field lies (replay inputs too)
        self.plane_wl_um = math.nan
        self.chain: tuple[_Segment | _OpStep, ...] = ()  # the frozen build, source to image (replay)
        self._lru: OrderedDict[float, tuple[Field, PilotState, tuple[WaveWarning, ...]]] = OrderedDict()
        self._lock = threading.Lock()
        self._running: dict[float, threading.Event] = {}  # planes being evaluated now (_query: one evaluation each)
        self._replay_local = threading.local()  # per thread: the warnings of its last replay (R3b LOW 10)
        self.section_grid: tuple[tuple[int, int], float, float] | None = None  # WavePipeline.section_grid

    def s_range(self) -> tuple[float, float]:
        return self._range

    def at(self, s_mm: float, *, cancel: CancelToken | None = None) -> Field:
        """The field at ``s_mm`` (module docstring, "Field cache"). The per-query ``cancel`` (contract v1.12) is
        polled while a plane outside the LRU is evaluated (its first in-glass query runs an a2 element and a hop) or
        while this call waits for another thread's evaluation of it: ``CancelledError``, nothing stored (W7 L3)."""
        return self._query(s_mm, cancel)[0]

    def pilot_at(self, s_mm: float) -> PilotState:
        return self._query(s_mm)[1]

    def warnings_at(self, s_mm: float, *, cancel: CancelToken | None = None) -> list[WaveWarning]:
        """Operator and propagator warnings that apply to the section at ``s_mm``: those accumulated from the
        source up to that plane (operators passed, grid adaptations, the free-segment call that reaches it)."""
        return list(dict.fromkeys(self._query(s_mm, cancel)[2]))  # ``cancel`` as in at()

    def ideal_at(self, s_mm: float) -> NDArray[np.float64]:
        field, pilot, _ = self._query(s_mm)
        x, y = _coords(field.u.shape, field.dx, field.dy)
        b = np.linalg.inv(np.asarray(pilot.Q)).imag
        expo = field.k0_per_mm * (b[0, 0] * x * x + (b[0, 1] + b[1, 0]) * x * y + b[1, 1] * y * y)
        ideal = np.exp(np.minimum(expo, 0.0))
        total = float(ideal.sum()) * field.dx * field.dy
        return ideal * (self._power / total) if total > 0.0 else ideal

    def medium_mask(self, s_mm: float) -> NDArray[np.bool_]:
        field = self.at(s_mm)
        ex, ey, ez, o = _axes(field.frame)
        mask = np.zeros(field.u.shape, dtype=bool)
        pts = None
        for gap in self._gaps:
            if self._misses(gap, ez, o):
                continue  # the plane cannot cut this glass: no pixel of it is inside (the same all-False mask)
            if pts is None:
                x, y = _coords(field.u.shape, field.dx, field.dy)
                pts = o + x[..., None] * ex + y[..., None] * ey  # (ny, nx, 3) global
            with np.errstate(invalid="ignore"):
                after = self._side(gap.frame_k, self._surfaces[gap.k], pts, gap.radius_k) * gap.sign_k >= 0.0
                before = self._side(gap.frame_j, self._surfaces[gap.j], pts, gap.radius_j) * gap.sign_j <= 0.0
            mask |= after & before
        return mask

    def _misses(self, gap: _GlassGap, normal: F64, origin: F64) -> bool:
        """True when the plane through ``origin`` with unit ``normal`` lies clear of the glass ``gap`` by more than
        ``MASK_CLEAR_MM`` (its bounding cylinder, :meth:`_slab`), so the mask needs no sag evaluation there."""
        slab = self._slabs.get(id(gap))
        if slab is None:
            slab = self._slabs[id(gap)] = self._slab(gap) or ()
        if not slab:
            return False
        o, u, t0, t1, radius = slab
        c = float(normal @ u)
        reach = radius * math.sqrt(max(0.0, 1.0 - c * c))
        h = float(normal @ (o - origin))
        lo, hi = h + min(c * t0, c * t1) - reach, h + max(c * t0, c * t1) + reach
        return lo > MASK_CLEAR_MM or hi < -MASK_CLEAR_MM

    def _slab(self, gap: _GlassGap) -> tuple[F64, F64, float, float, float] | None:
        """A finite cylinder holding the glass of ``gap``: axis origin and direction (surface k's frame), axial range
        and radius; None (no shortcut) unless both semi-diameters are finite and the two surface axes are parallel.
        The axial range comes from each face's sag over its disc (a polar sample grid) widened by the largest
        sampled slope times the sample spacing; points between the faces lie on the glass side of both."""
        if not (math.isfinite(gap.radius_k) and math.isfinite(gap.radius_j)):
            return None
        o_k, u = gap.frame_k[:3, 3], gap.frame_k[:3, 2]
        o_j, u_j = gap.frame_j[:3, 3], gap.frame_j[:3, 2]
        along = float(u @ u_j)
        if abs(abs(along) - 1.0) > FRAME_MATCH_TOL:
            return None
        bounds = []
        for surface, radius in ((self._surfaces[gap.k], gap.radius_k), (self._surfaces[gap.j], gap.radius_j)):
            rho = np.linspace(0.0, radius, MASK_SLAB_RADII)[:, None]
            phi = np.linspace(0.0, 2.0 * math.pi, MASK_SLAB_AZIMUTHS, endpoint=False)[None, :]
            with np.errstate(invalid="ignore", divide="ignore"):
                z, dzx, dzy = (
                    np.asarray(v, dtype=np.float64)
                    for v in _resolve(f"sag.{surface.kind}")(surface, rho * np.cos(phi), rho * np.sin(phi))
                )
            if not (np.all(np.isfinite(z)) and np.all(np.isfinite(dzx)) and np.all(np.isfinite(dzy))):
                return None
            slack = (
                float(np.max(np.hypot(dzx, dzy)))
                * radius
                * (2.0 * math.pi / MASK_SLAB_AZIMUTHS + 1.0 / (MASK_SLAB_RADII - 1))
            )
            bounds.append((float(z.min()) - slack, float(z.max()) + slack))
        (zk_lo, zk_hi), (zj_lo, zj_hi) = bounds
        lo, hi = -math.inf, math.inf
        if gap.sign_k > 0.0:  # (z_k − sag_k)·sign_k ≥ 0
            lo = zk_lo
        else:
            hi = zk_hi
        shift = float((o_j - o_k) @ u)  # z_k = shift + along·z_j on parallel axes
        if gap.sign_j > 0.0:  # (z_j − sag_j)·sign_j ≤ 0: z_j ≤ max sag_j
            ends = (shift + along * zj_hi,)
            hi, lo = (min(hi, ends[0]), lo) if along > 0.0 else (hi, max(lo, ends[0]))
        else:  # z_j ≥ min sag_j
            ends = (shift + along * zj_lo,)
            lo, hi = (max(lo, ends[0]), hi) if along > 0.0 else (lo, min(hi, ends[0]))
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
            return None
        return o_k, u, lo, hi, gap.radius_k

    @staticmethod
    def _side(m: F64, surface: Surface, pts: F64, radius: float) -> F64:
        """``z_local − sag`` of global points in a surface's frame; NaN outside its semi-diameter."""
        loc = (pts - m[:3, 3]) @ m[:3, :3]
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.asarray(_resolve(f"sag.{surface.kind}")(surface, loc[..., 0], loc[..., 1])[0], dtype=np.float64)
        out = loc[..., 2] - z
        return np.where(np.hypot(loc[..., 0], loc[..., 1]) <= radius, out, np.nan)

    # --- queries ------------------------------------------------------------------------------------

    def _snap(self, s_mm: float) -> float:
        """``s_mm`` checked (finite, not behind a point source) and snapped to a range end within ``S_TOL_MM``."""
        if not math.isfinite(s_mm):
            raise ValueError(f"s must be finite, got {s_mm!r}")
        if self.floor_s_mm is not None and s_mm < self.floor_s_mm - S_TOL_MM:
            raise ValueError(f"s = {s_mm} mm lies behind the point source at s = {self.floor_s_mm} mm")
        lo, hi = self._range
        if self.image_end is not None and abs(s_mm - self.image_end[0]) <= S_TOL_MM:
            return self.image_end[0]
        return lo if abs(s_mm - lo) <= S_TOL_MM else hi if abs(s_mm - hi) <= S_TOL_MM else float(s_mm)

    def _query(
        self, s_mm: float, cancel: CancelToken | None = None
    ) -> tuple[Field, PilotState, tuple[WaveWarning, ...]]:
        """The LRU entry of the snapped plane, evaluated once: a caller that finds the same plane being evaluated
        by another thread waits for it and takes the LRU hit; when that evaluation raised (or the entry is gone
        again), it evaluates itself. ``cancel`` is polled while evaluating (``wave.cancel.scope``) and while
        waiting; a cancelled evaluation stores nothing and wakes the waiters, which evaluate themselves. Without
        ``cancel`` the evaluation keeps the caller's own scope (W7 round 2 R2-L2)."""
        s = self._snap(s_mm)
        key = s
        while True:
            with self._lock:
                hit = self._lru.get(key)
                if hit is not None:
                    self._lru.move_to_end(key)
                    return hit
                running = self._running.get(key)
                if running is None:
                    running = self._running[key] = threading.Event()
                    break
            while not running.wait(QUERY_WAIT_POLL_S):
                if cancel is not None and cancel.is_cancelled():
                    raise CancelledError(f"section at s = {s} mm cancelled")
        try:
            with wcancel.scope(cancel) if cancel is not None else contextlib.nullcontext():
                field, pilot, warnings = self._evaluate(s)
            here = tuple(w for label, w in self.located if label <= s + S_TOL_MM)
            value = (field, pilot, (*here, *warnings))
            with self._lock:
                self._lru[key] = value
                while len(self._lru) > LRU_QUERIES:
                    self._lru.popitem(last=False)
        finally:
            with self._lock:
                del self._running[key]
            running.set()
        return value

    def _piece(self, s: float) -> tuple[Piece, bool]:
        """The piece holding ``s`` (lo ≤ s < hi) and whether s is the end of the range; outside the range
        the first or last free segment (extrapolated along the chief ray)."""
        if s < self._range[0]:
            return self._pieces[0], False
        if self.image_end is not None and s == self.image_end[0]:
            return self.image_end[1], True  # the image-surface plane, as without the appended segment
        for piece in self._pieces:
            if piece.hi - piece.lo > S_TOL_MM and piece.lo - S_TOL_MM <= s < piece.hi - S_TOL_MM:
                return piece, False
        return self._pieces[-1], s == self._range[1]

    def _evaluate(self, s: float) -> tuple[Field, PilotState, tuple[WaveWarning, ...]]:
        piece, at_end = self._piece(s)
        if isinstance(piece, _Interior):
            res, local = piece.section(s)
            field, pilot = _relabel(res.field, res.pilot, s)
            return field, pilot, (*piece.prior, *local)
        if at_end:
            field, pilot = _relabel(*piece.end, s)
            warnings = (*piece.prior, *piece.notes, *piece.end_warnings)
            d = piece.length
        else:
            d = piece.path(s)
            if abs(d - piece.origin_d) <= S_TOL_MM:
                field, pilot = _relabel(*piece.start, s)
                warnings = piece.prior
            else:
                local: tuple[WaveWarning, ...] = piece.notes
                if piece.waist_anchor(d):
                    anchor, dd = piece.waist, d - piece.waist_d
                    local = (*local, *piece.waist_warnings)
                else:
                    anchor, dd = piece.start, d - piece.origin_d
                call, record = _recording(piece.prop)  # a replay to this plane takes the call's plan (frozen)
                res = call(*anchor, dd, piece.medium)
                piece.keep(anchor[0], dd, res, record, build=False)
                field, pilot = _relabel(res.field, res.pilot, s)
                warnings = (*piece.prior, *local, *res.warnings)
        ideal = piece.ideal_at(d, s, pilot.frame)  # ideal_at and pilot_at stay paraxial under a routing pilot
        p_start = _power(piece.start[0])
        total = piece.kept_before * (_power(field) / p_start if p_start > 0.0 else 1.0)
        if total < 1.0 - ENERGY_LOSS_WARN_REL and not any(code == "energy_loss" for code, _ in warnings):
            text = f"누적 전력 손실: 소스부터 수치 손실 누계 P {total:.4f} (조리개 제외, 단계마다 허용 이하)"
            warnings = (*warnings, ("energy_loss", text))  # build side (R3c F4): sub-threshold losses add up
        return field, pilot if ideal is None else ideal, warnings

    # --- replay (contract v1.9 C2) ------------------------------------------------------------------

    def replay(self, field_in: Field, out_s_mm: float, *, memo: dict | None = None) -> Field:
        """``field_in`` (on :attr:`plane`) through the frozen build to ``out_s_mm`` (module docstring, "Replay").

        ``memo`` (keyword extension, not in ``ReplayableFieldCache``): a caller-owned dict for one input field, used by
        one thread. A replay keeps there the field entering each chain step up to its target, the target segment's
        waist anchor and an interior target's entry-plane field, each with the warnings up to it; a later replay of
        the same ``field_in`` object, to any ``out_s_mm``, resumes from the last kept state before its target (GSM:
        one memo per mode). Field and :meth:`replay_warnings` equal a plain replay's bit for bit. A memo filled by
        another cache raises ``ValueError``; another ``field_in`` object clears it."""
        s = self._snap(out_s_mm)
        if self.plane is None or not self.chain:
            raise ValueError("replay: this cache has no frozen build")
        if isinstance(self.chain[0], _Segment) and self.chain[0].analytic:
            raise ValueError("replay: the laser source leg is analytic TEM00; build with input_field (C1) to replay")
        bad = _off_plane(field_in, self.plane, self.plane_wl_um)
        if bad:
            raise ValueError(f"replay: field_in does not lie on the input plane ({', '.join(bad)} differ)")
        if s < self.plane.s_mm - S_TOL_MM and self.floor_s_mm is not None:
            raise ValueError(f"replay: s = {s} mm lies before the input plane at s = {self.plane.s_mm} mm")
        if memo is not None:
            if memo.get("cache", self) is not self:
                raise ValueError("replay: the memo was filled by another cache")
            if memo.get("input") is not field_in:
                memo.clear()
                memo["cache"], memo["input"] = self, field_in
        ref = self.at(s)  # the build's section: the grid the replay lands on (LRU-cached for repeated s)
        target, at_end = self._piece(s)
        stop = next(  # every s has a piece of the chain (the backward point leg is excluded above)
            j for j, st in enumerate(self.chain) if st is target or (isinstance(st, _OpStep) and st.interior is target)
        )
        first = max((j for j in range(stop + 1) if memo is not None and ("in", j) in memo), default=None)
        if memo is None or first is None:
            notes: list[WaveWarning] = []
            _tilt_note(field_in, notes)
            field, first = field_in, 0
        else:
            field, kept = memo[("in", first)]
            notes = list(kept)
        out: Field | None = None
        bound = (  # the section binding: only the range end reached by the chain's last segment
            self.section_grid
            if self.section_grid is not None
            and at_end
            and stop == len(self.chain) - 1
            and isinstance(target, _Segment)
            and abs(s - self._range[1]) <= S_TOL_MM
            else None
        )
        for j in range(first, stop + 1):
            step = self.chain[j]
            if memo is not None:
                memo.setdefault(("in", j), (field, tuple(notes)))
            if isinstance(step, _Segment):
                if step is target:
                    out = self._replay_in_segment(step, field, s, at_end, ref, notes, memo, j, bound)
                    break
                if j + 1 == stop and getattr(target, "branch", False):
                    continue  # the appended segment starts where this one starts (s_end_mm)
                field = self._replay_segment(step, field, notes)[0]
                continue
            if step.interior is not None and step.interior is target:
                inner = step.interior
                key = ("entry", j, inner.gap(s)[0])
                if memo is not None and key in memo:
                    entry, kept = memo[key]
                    notes[:] = kept
                else:
                    entry = inner.replay_entry(key[2], step.prepare(field, notes), step.pilot, notes)
                    if memo is not None:
                        memo[key] = (entry, tuple(notes))
                out = replace(inner.replay_hop(s, entry, ref, notes), s_mm=s)
                break
            prepared = step.prepare(field, notes)
            res = step.call(prepared, step.pilot)
            notes.extend(w for w in res.warnings if step.post is None or w[0] != "nyquist")
            field = replace(step.finish(res.field), s_mm=step.end_label)
            if step.post is not None:
                _residual_note(field, notes)
        assert out is not None
        on_section = bound is not None and (out.u.shape, out.dx, out.dy) == bound
        if not on_section:  # a bound section is the grid asked for; otherwise land on at(s)'s
            out = _onto(out, ref, notes, f"s = {s:.6g} mm")
        p_in = _power(field_in)
        if p_in > 0.0 and self._power > 0.0:  # cumulative (I5 R3b M4): small per-step losses add up silently
            ratio, build = _power(out) / p_in, _power(ref) / self._power
            for note in notes:  # losses already reported explain part of it (R3c F4)
                build *= getattr(note, "kept", 1.0)
            if ratio < build - ENERGY_LOSS_WARN_REL:
                text = f"replay s = {s:.6g} mm: 누적 전력 손실 P_out/P_in {ratio:.4f} (빌드 {build:.4f})"
                notes.append(("energy_loss", text))
        self._replay_local.warnings = list(dict.fromkeys(notes))
        return out

    def warm_interiors(self, cancel: CancelToken | None = None) -> None:
        """Make every in-glass entry plane now (one task per glass gap on ``wave.fft.thread_map``: at most the caller's
        ``fft_threads()`` at once, each task on a budget of 1; returns when all are made or ``cancel`` is set: a gap
        not started is skipped and a running one stops at its next poll with nothing stored), so the first section in
        each gap costs one hop (module docstring, "In-glass sections"). For the session's background after ``ready``;
        queries meanwhile wait only for their own gap's entry. Kept entries are not made again."""
        gaps = [(piece, i) for piece in self._pieces if isinstance(piece, _Interior) for i in range(len(piece.gaps))]
        wfft.thread_map(lambda gap: _warm(gap[0], gap[1], cancel), gaps)

    def replay_warnings(self) -> list[WaveWarning]:
        """The warnings of the CALLING THREAD's most recent :meth:`replay` on this cache (contract v1.9 C2: "the most
        recent replay"; kept per thread, so two threads replaying on one cache never read each other's; R3b LOW 10)."""
        return list(getattr(self._replay_local, "warnings", ()))

    @staticmethod
    def _replay_segment(
        seg: _Segment, field: Field, notes: list[WaveWarning], out_grid: tuple | None = None
    ) -> tuple[Field, PropResult | None]:
        """The whole segment as the build ran it (start window, frozen route); the end field relabelled. ``out_grid``:
        the section binding of the end plane (``Pop4.out_grid``)."""
        if seg.length <= 0.0:
            return replace(field, s_mm=seg.hi), None
        f = _onto(field, seg.start[0], notes, f"s = {seg.lo:.6g} mm")
        prop = seg.frozen(seg.start, seg.length)
        if out_grid is not None and hasattr(prop, "out_grid"):
            prop = replace(prop, out_grid=out_grid)  # type: ignore[type-var]
        res = prop(f, seg.start[1], seg.length, seg.medium)
        _pop_notes(res, f, seg.start[0], seg.end[0], notes)
        return replace(res.field, s_mm=seg.hi), res

    def _replay_in_segment(
        self,
        seg: _Segment,
        field: Field,
        s: float,
        at_end: bool,
        ref: Field,
        notes: list[WaveWarning],
        memo: dict | None = None,
        j: int = 0,
        out_grid: tuple | None = None,
    ) -> Field:
        """The plane ``s`` inside ``seg`` (chain step ``j``) from the anchor ``at`` uses (segment start or pilot-waist
        field); a replayed waist anchor is kept in ``memo``."""
        if at_end:
            return replace(self._replay_segment(seg, field, notes, out_grid)[0], s_mm=s)
        f = _onto(field, seg.start[0], notes, f"s = {seg.lo:.6g} mm")
        d = seg.path(s)
        if abs(d - seg.origin_d) <= S_TOL_MM:
            return replace(f, s_mm=s)
        anchor, f_anchor = seg.start, f
        if seg.waist_anchor(d):
            if memo is not None and ("waist", j) in memo:
                f_anchor, kept = memo[("waist", j)]
                notes[:] = kept
            elif seg.waist_call_d is None:  # the anchor is the waist extra of the whole-segment call
                f_anchor = self._replay_segment(seg, field, notes)[1].extras["waist"]  # type: ignore[union-attr]
            else:
                res = seg.frozen(seg.start, seg.waist_call_d)(f, seg.start[1], seg.waist_call_d, seg.medium)
                _pop_notes(res, f, seg.start[0], seg.waist[0], notes)
                f_anchor = res.field
            if memo is not None:
                memo.setdefault(("waist", j), (f_anchor, tuple(notes)))
            anchor, d = seg.waist, d - seg.waist_d
        else:
            d -= seg.origin_d
        res = seg.frozen(anchor, d)(f_anchor, anchor[1], d, seg.medium)
        _pop_notes(res, f_anchor, anchor[0], ref, notes)
        return replace(res.field, s_mm=s)


def _onto(field: Field, ref: Field, notes: list[WaveWarning], where: str) -> Field:
    """``field`` on the build's grid ``ref`` of the same plane: as it is when it matches, centred zero-padding or
    cropping at the same pitch (``nyquist`` when the crop drops more than ``ENERGY_LOSS_WARN_REL``), else kept on
    its own grid: ``grid_promoted`` when that grid is finer (contract C3: consumers resample; R3d N1), ``nyquist``
    when it is coarser."""
    if field.u.shape == ref.u.shape and field.dx == ref.dx and field.dy == ref.dy:
        return field
    if not (math.isclose(field.dx, ref.dx, rel_tol=1e-12) and math.isclose(field.dy, ref.dy, rel_tol=1e-12)):
        finer = field.dx <= ref.dx and field.dy <= ref.dy  # a replay's own finer grid (R3d N1): consumers resample
        code = "grid_promoted" if finer else "nyquist"
        notes.append((code, f"replay {where}: 격자 간격 {field.dx:.3g} mm가 빌드 {ref.dx:.3g} mm와 다름"))
        return field
    p = _power(field)
    out = replace(_pad_to(field, ref.u.shape), dx=ref.dx, dy=ref.dy)
    if p > 0.0 and 1.0 - _power(out) / p > ENERGY_LOSS_WARN_REL:
        kept = _power(out) / p
        notes.append(PowerLoss("nyquist", f"replay {where}: 고정 창 밖 전력 {1.0 - kept:.3g}", kept))
    return out


def _unwarned_ratio(f_in: Field, f_out: Field, warnings: tuple[WaveWarning, ...]) -> float:
    """``P(f_out)/P(f_in)`` of a build step for the numeric-loss ledger, 1 when the step already warned
    ``energy_loss`` (that loss is reported; R3c F4: one physical loss, one power warning)."""
    if any(code == "energy_loss" for code, _ in warnings):
        return 1.0
    p_in = _power(f_in)
    return _power(f_out) / p_in if p_in > 0.0 else 1.0


def _pop_notes(res: PropResult, f_in: Field, ref_in: Field, ref_out: Field, notes: list[WaveWarning]) -> None:
    """A replayed free segment's warnings, and ``nyquist`` when it keeps less power than the build's own call
    (``ref_in`` to ``ref_out``) by more than ``ENERGY_LOSS_WARN_REL``: the input left the frozen window. That note
    then stands for the call's own power lines, ``energy_loss`` and the :class:`PowerLoss` of a bound window crop
    (one physical loss, one power warning; R3c F4, R3d N10)."""
    p_in, p_ref = _power(f_in), _power(ref_in)
    ratio = _power(res.field) / p_in if p_in > 0.0 else 1.0
    build = _power(ref_out) / p_ref if p_ref > 0.0 else 1.0
    if ratio < build - ENERGY_LOSS_WARN_REL:
        notes.extend(w for w in res.warnings if w[0] != "energy_loss" and not isinstance(w, PowerLoss))
        text = f"replay: 고정 격자 창 밖으로 전력 손실 (P_out/P_in {ratio:.4f}, 빌드 {build:.4f})"
        notes.append(PowerLoss("nyquist", text, ratio / build))
    else:
        notes.extend(res.warnings)


def _residual_note(field: Field, notes: list[WaveWarning]) -> None:
    """``nyquist`` when a replayed routed element's output, on the build's fitted sphere, steps its phase by more than
    ``MEASURED_STEP_LIMIT`` per pixel over lit pixels (I5 R3b LOW 8, :func:`lit_phase_step`): the build's
    ray-predicted ratio holds for the build's pilot only, not for an input whose phase it does not predict (tilts,
    masks)."""
    step = lit_phase_step(field.u)
    if step > MEASURED_STEP_LIMIT:
        text = f"replay s = {field.s_mm:.6g} mm: 맞춤 구면 기준 잔여 위상 계단 측정 {step:.2f} rad/px > 3π/4"
        notes.append(("nyquist", text))


def _tilt_note(field: Field, notes: list[WaveWarning]) -> None:
    """``nyquist`` when the input's mean tilt (power-spectrum centroid) steps the phase by more than
    ``NYQUIST_GRADIENT_LIMIT`` per pixel: the frozen windows downstream (a Fresnel focus keeps ``1/pad`` of
    its alias period) no longer hold the tilted beam. A complex64 FFT screens it; only a step within
    ``TILT_SCREEN_RAD`` of the limit is measured again in complex128, which decides and is reported, as before."""
    u = np.asarray(field.u)
    spec = sfft.fft2(u.astype(np.complex64, copy=False))
    if _tilt_step(spec.real * spec.real + spec.imag * spec.imag) <= NYQUIST_GRADIENT_LIMIT - TILT_SCREEN_RAD:
        return
    step = _tilt_step(np.abs(np.fft.fft2(np.asarray(u, np.complex128))) ** 2)
    if step > NYQUIST_GRADIENT_LIMIT:
        notes.append(("nyquist", f"replay 입력 기울기: 위상 {step:.2f} rad/px > π/2 (고정 격자)"))


def _tilt_step(spec: NDArray) -> float:
    """Phase step per pixel (rad) of the power-spectrum centroid ``spec``; 0 for a zero field."""
    total = float(spec.sum(dtype=np.float64))
    if total <= 0.0:
        return 0.0
    ny, nx = spec.shape
    steps = (
        abs(float((spec.sum(axis=0, dtype=np.float64) * np.fft.fftfreq(nx)).sum()) / total),
        abs(float((spec.sum(axis=1, dtype=np.float64) * np.fft.fftfreq(ny)).sum()) / total),
    )
    return 2.0 * math.pi * max(steps)


# --- pipeline -----------------------------------------------------------------------------------------


class WavePipeline:
    """``WavePipelineFactory`` / ``WavePipeline`` (module docstring).

    ``n_rays`` (keyword extension) fixes the a2 ray grid; ``None`` picks it by tier (contract v1.7).
    """

    def __init__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        source: Source,
        grid: GridSpec,
        surface_model: SurfaceModel = "ray",
        *,
        input_field: tuple[Field, PilotState] | None = None,
        n_rays: int | None = None,
        section_grid: tuple[tuple[int, int], float, float] | None = None,
        s_end_mm: float | None = None,
    ) -> None:
        if surface_model not in ("ray", "hybrid", "thin"):
            raise ValueError(f"unknown surface_model {surface_model!r}")
        if isinstance(source, LedSource):
            raise ValueError("LED sources are summed incoherently by sources/led_section, not by the wave pipeline")
        if len(system.surfaces) < 3:
            raise ValueError("the wave pipeline needs an object surface, at least one surface and an image surface")
        self.system = system
        self.glass = glass
        self.source = source
        self.grid = grid
        self.surface_model = surface_model
        self.input_field = input_field
        self.n_rays = n_rays
        if section_grid is not None:
            (my, mx), sdx, sdy = section_grid
            if not (int(my) > 0 and int(mx) > 0 and all(math.isfinite(v) and v > 0.0 for v in (sdx, sdy))):
                raise ValueError(f"section_grid needs a positive shape and finite pitches > 0, got {section_grid!r}")
            section_grid = ((int(my), int(mx)), float(sdx), float(sdy))
        self.section_grid = section_grid
        if s_end_mm is not None and not math.isfinite(s_end_mm):
            raise ValueError(f"s_end_mm must be finite or None, got {s_end_mm!r}")
        self.s_end_mm = None if s_end_mm is None else float(s_end_mm)
        """W6 section binding (keyword extension, inert when None): a :meth:`PipelineCache.replay` to the range end
        lands directly on this ``((ny, nx), dx, dy)`` grid when the last segment's frozen plan ends in a Fresnel leg
        (``Pop4.out_grid``; pop4 refuses a binding that would clip the beam or alias). ``at(s)`` is unchanged."""

    # --- build ------------------------------------------------------------------------------------------

    def input_plane(self, preview: bool = False) -> InputPlane:
        """The plane an ``input_field`` enters on for this tier (module docstring, "Input field")."""
        return _Build(self, None, preview).input_plane()

    def build_cache(self, cancel: CancelToken | None = None, preview: bool = False) -> PipelineCache:
        # the long callees poll it between their steps (wave/cancel, I6 R2); without one, the caller's scope (R2-L2)
        with wcancel.scope(cancel) if cancel is not None else contextlib.nullcontext():
            return _Build(self, cancel, preview).run()


def _wavelength(source: Source) -> float:
    return float(source.wl_um)  # type: ignore[union-attr]  # LED rejected in the constructor


class _Build:
    """One cache build (module docstring)."""

    def __init__(self, pipe: WavePipeline, cancel: CancelToken | None, preview: bool) -> None:
        self.pipe = pipe
        self.cancel = cancel
        self.preview = preview
        grid = pipe.grid
        self.n_grid = grid.preview_n if preview else grid.n
        self.cap = grid.n if preview else grid.n_max
        self.system = pipe.system
        self.surfaces = pipe.system.surfaces
        self.last = len(self.surfaces) - 1
        self.wl = _wavelength(pipe.source)
        self.media = pipe.glass.indices(self.system, self.wl)
        self.free = replace(self.system, surfaces=tuple(replace(s, apertures=()) for s in self.surfaces))
        self.frames = [np.asarray(f.matrix, dtype=np.float64) for f in surface_frames(self.system)]
        self.vs = vertex_s_mm(self.system)
        self.warnings: list[WaveWarning] = []
        self.located: list[tuple[int, WaveWarning]] = []  # (surface, warning): applies from that surface's plane on
        pop4 = _resolve("propagator.pop4")
        self.pop4 = replace(pop4, grid=dataclasses.replace(grid, n_max=self.cap))  # type: ignore[type-var]

    def _check_cancel(self) -> None:
        if self.cancel is not None and self.cancel.is_cancelled():
            raise CancelledError("wave pipeline build cancelled")

    # --- source, chief, labels ---------------------------------------------------------------------

    def _source_s(self) -> float:
        src = self.pipe.source
        if isinstance(src, LaserSource):
            return min(src.waist_s_mm, -LEAD_MM)
        if isinstance(src, PointSource):
            return -src.distance_mm
        return min(-LEAD_FRACTION * self.vs[-1], -LEAD_MM)

    def _chief(self, s0: float) -> TraceResult:
        src = self.pipe.source
        if isinstance(src, PointSource):
            stop = self.surfaces[self.system.stop_index]
            target = next(((ap.dx, ap.dy) for ap in stop.apertures if not ap.obscuration and ap.a > 0.0), (0.0, 0.0))
            obj = replace(self.system, surfaces=(replace(self.surfaces[0], thickness=-s0), *self.surfaces[1:]))
            rays = aim_chief_ray(obj, (src.xy_mm[0], src.xy_mm[1], s0), self.wl, self.pipe.glass, target_local=target)
        else:
            rays = RayBundle(np.array([[0.0, 0.0, s0]]), np.array([[0.0, 0.0, 1.0]]), self.wl)
        chief = trace(self.free, rays, self.pipe.glass)
        if not bool(chief.valid[0]):
            reason = RayFailure(int(chief.fail_reason[0])).name
            raise ValueError(f"chief ray failed at surface {int(chief.fail_surface[0])} ({reason})")
        real = trace(self.system, rays, self.pipe.glass)
        if int(real.fail_reason[0]) == RayFailure.VIGNETTED:
            k = int(real.fail_surface[0])
            self.located.append((k, ("energy_loss", f"면 {k} 구경이 chief ray를 가림")))
        return chief

    def _labels(self, chief: TraceResult, s0: float) -> tuple[list[float], list[float]]:
        """Display labels ``S_k`` and chief path ``P_k`` from the source plane, per surface (index 0 = source)."""
        pos, dirs = chief.pos[:, 0], chief.dir[:, 0]
        labels, paths = [s0], [0.0]
        for k in range(1, self.last + 1):
            m = self.frames[k]
            label = self.vs[k] + float((pos[k] - m[:3, 3]) @ m[:3, 2])
            if not math.isfinite(label):
                raise ValueError(f"surface {k} has no finite s (infinite gap before it)")
            if label < labels[-1] - S_TOL_MM:
                text = f"면 {k}: 표시 s {label:.6g} mm가 앞 면 {labels[-1]:.6g} mm보다 작아 앞 면 값으로 고정"
                self.located.append((k, ("s_clamped", text)))
            labels.append(max(label, labels[-1]))
            paths.append(paths[-1] + float((pos[k] - pos[k - 1]) @ dirs[k - 1]))
        return labels, paths

    def _source(self, s0: float, chief: TraceResult) -> tuple[Field, PilotState]:
        src = self.pipe.source
        n0 = float(self.media[0])
        d0 = chief.dir[0, 0]
        basis = initial_basis(d0)
        n = self.n_grid
        if isinstance(src, PointSource):
            return self._point_source(src, chief, basis)
        frame = _frame(basis[0], basis[1], d0, chief.pos[0, 0])
        if isinstance(src, LaserSource):
            pilot = pilot_from_waist(src.w0_mm, (src.waist_s_mm,) * 2, s0, n0, self.wl, frame)
            self.gauss_det0 = _det_width(pilot)
            return self._gauss_field(pilot), pilot
        a = 0.5 * src.diameter_mm
        pilot = pilot_from_waist((a, a), (s0, s0), s0, n0, self.wl, frame)
        dx, dy = self._pitch(DISC_WINDOW_MARGIN * a)
        u = _disc(a, (n, n), dx, dy)
        return Field(u, dx, dy, self.wl, n0, s0, "plane", None, None, frame), pilot

    def _gauss_field(self, pilot: PilotState) -> Field:
        """TEM00 of the pilot on its own plane, sampled by its own beam: window ±GAUSS_WINDOW_W·w (I4 R1 H1);
        ``plane`` inside the Rayleigh range, else ``sphere_quad`` about the pilot. The amplitude is
        ``(det B / det B_s0)^(1/4)`` with ``B = −Im(Q⁻¹)``, so every plane carries the source-plane power
        (P ∝ 1/√det B; I4 R1 re-review N1)."""
        n = self.n_grid
        dx, dy = self._pitch(GAUSS_WINDOW_W * max(_pilot_w(pilot)))
        x, y = _coords((n, n), dx, dy)
        q_inv = np.linalg.inv(np.asarray(pilot.Q))
        quad = x * x * q_inv[0, 0] + x * y * (q_inv[0, 1] + q_inv[1, 0]) + y * y * q_inv[1, 1]
        k0 = pilot.k0_per_mm
        if is_in(pilot):
            u, rep, ref_q = np.exp(-0.5j * k0 * quad), "plane", None
        else:
            u, rep, ref_q = np.exp(0.5 * k0 * quad.imag), "sphere_quad", np.asarray(pilot.Q)
        u = u * (_det_width(pilot) / self.gauss_det0) ** 0.25
        return Field(u.astype(FIELD_DTYPE), dx, dy, pilot.wl0_um, pilot.n, pilot.s_mm, rep, ref_q, None, pilot.frame)  # type: ignore[arg-type]

    def _gauss_prop(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        """Free-space TEM00 in the object space, analytic: the pilot carried by ``ds``, the field rebuilt there."""
        out = propagate_pilot(pilot, ds)
        return PropResult(self._gauss_field(out), out)

    def _point_source(self, src: PointSource, chief: TraceResult, basis: F64) -> tuple[Field, PilotState]:
        """Exact sphere about the point on the first operator's input tangent plane (module docstring)."""
        k = self.ops[0].first if self.ops else self.last
        r = self.paths[k]
        d = chief.dir[k - 1, 0]
        b = basis
        for j in range(1, k):  # carry the start basis to the plane (refraction-free before the first operator)
            b = transport_basis(b, chief.dir[j - 1, 0], chief.dir[j, 0], self.surfaces[j].is_mirror)
        frame = _frame(b[0], b[1], d, chief.pos[k, 0])
        n0 = float(self.media[k - 1])
        a = r * math.tan(math.asin(min(src.na, POINT_MAX_NA)))
        self.point_a = a
        q_inv = n0 / r - 1j * (self.wl * 1e-3) / (math.pi * a * a)
        pilot = PilotState(np.eye(2) / q_inv, self.labels[k], n0, self.wl, frame)
        dx, dy = self._pitch(DISC_WINDOW_MARGIN * a)
        u = _disc(a, (self.n_grid, self.n_grid), dx, dy)
        field = Field(u, dx, dy, self.wl, n0, self.labels[k], "sphere_exact", None, (r, r), frame)
        return field, pilot

    def _pitch(self, half: float) -> tuple[float, float]:
        grid = self.pipe.grid
        d = 2.0 * half / self.n_grid
        dx = grid.dx_mm if grid.dx_mm is not None else d
        dy = grid.dy_mm if grid.dy_mm is not None else (grid.dx_mm if grid.dx_mm is not None else d)
        return float(dx), float(dy)

    # --- operators ----------------------------------------------------------------------------------

    def _medium_name(self, k: int) -> str | None:
        """Glass after surface k: its own, or the previous one through a mirror or COORDBRK (D4)."""
        name: str | None = None
        for s in self.surfaces[1 : k + 1]:
            if s.glass_name is not None:
                name = s.glass_name
            elif not (s.is_mirror or s.kind == "COORDBRK"):
                name = None
        return name

    def _plan(self) -> list[_Op]:
        model = self.pipe.surface_model
        ops: list[_Op] = []
        real = [k for k in range(1, self.last) if self.surfaces[k].kind != "COORDBRK"]
        i = 0
        while i < len(real):
            k = real[i]
            s = self.surfaces[k]
            glass_before = self._medium_name(k - 1) is not None
            glass_after = self._medium_name(k) is not None
            if s.kind == "PARAXIAL":
                ops.append(_Op("paraxial", k, k))
            elif not (s.is_mirror or glass_before or glass_after):
                if s.apertures:  # an iris or dummy aperture in air: a1 (a pure aperture), no power
                    ops.append(_Op("aperture", k, k))
            elif model == "thin" or (s.is_mirror and not glass_after and not glass_before):
                ops.append(_Op("element", k, k))
            else:
                j = i
                while j + 1 < len(real) and self._medium_name(real[j]) is not None:
                    j += 1
                ops.append(_Op("element", k, real[j]))
                i = j
            i += 1
        return ops

    def _factory(self, op: _Op) -> Callable[..., object]:
        if op.kind == "aperture" or self.pipe.surface_model == "thin":
            return _resolve("surface_op.thin")
        return _resolve(f"surface_op.{self.pipe.surface_model}")

    def _operator(
        self, op: _Op, seed: Callable[[int], F64] | None, out_s_mm: float | None = None
    ) -> Callable[[Field, PilotState], PropResult]:
        if op.kind == "paraxial":
            return _resolve("paraxial_element.operator")(self.surfaces[op.first])  # type: ignore[return-value]
        return self._factory(op)(  # type: ignore[return-value]
            self.system,
            self.pipe.glass,
            self.chief,
            op.first,
            self.wl,
            end_surface_index=None if op.end == op.first else op.end,
            out_s_mm=out_s_mm,
            n_rays=self.pipe.n_rays,
            jacobian_seed=seed,
        )

    def _seed_ok(self, field: Field, k: int) -> bool:
        """Field axes equal the parabasal tangent basis of surface k (the seed's frame)."""
        ex, ey, _, _ = _axes(field.frame)
        b_in = self.bases[k - self.chief.start_surface][0]
        return bool(np.max(np.abs(np.stack([ex, ey]) - b_in)) <= FRAME_MATCH_TOL)

    def _apply(
        self, op: _Op, field: Field, pilot: PilotState, seed: Callable[[int], F64] | None, m2_in: float = 1.0
    ) -> tuple[PropResult, Field, _OpStep, RouteFit | None]:
        """Run one operator (window envelope, Nyquist reroute); returns the result, the input it used, the frozen
        step for replay and the routing fit when it replaces the paraxial pilot after this element (module
        docstring, "Routing pilot"); the result's field is then already on the fitted reference sphere."""
        model = self.pipe.surface_model
        fixed = op.kind in ("paraxial", "aperture") or model == "thin"
        call = self._operator(op, seed)
        ref_q = None
        if fixed or (model == "hybrid" and op.first == op.end):  # a1 may run: fold its phase into ref_Q
            ref_q = np.asarray(pilot.Q)
            field = _as_sphere_quad(field, ref_q)
        if not fixed:
            field = self._fit_envelope(op, field, pilot)
            self._check_cancel()
        shape, n_up = field.u.shape, 0
        fit = None if fixed else self._route_fit(op, field, pilot, m2_in)
        self._check_cancel()  # the polls between a build's heavy calls touch no value (I6 R2: cancel ≤ 1 s)
        if fit is not None and (fit.m2 > M2_ROUTE_MIN or m2_in > 1.0):
            return self._apply_routed(op, field, pilot, call, fit, ref_q)
        res = call(field, pilot)
        while (
            not fixed
            and self.pipe.grid.auto_promote
            and res.diagnostics.get("nyquist_ratio", 0.0) > 1.0
            and 2 * max(field.u.shape) <= self.cap
        ):
            self._check_cancel()
            ratio = res.diagnostics["nyquist_ratio"]
            field = _upsample2(field)
            n_up += 1
            self.warnings.append(
                ("grid_promoted", f"면 {op.first}..{op.end}: Nyquist 비 {ratio:.2f} → 격자 N {field.u.shape[1]}")
            )
            res = call(field, pilot)
        return res, field, _OpStep(self.labels[op.end], pilot, ref_q, shape, n_up, call), None  # type: ignore[arg-type]

    def _apply_routed(
        self,
        op: _Op,
        field: Field,
        pilot: PilotState,
        call: Callable[[Field, PilotState], PropResult],
        fit: RouteFit,
        ref_q: NDArray[np.complex128] | None,
    ) -> tuple[PropResult, Field, _OpStep, RouteFit]:
        """An aberrating element: the input grid is refined once (band-limited) to the pitch at which the residual
        against the fitted sphere meets Nyquist (up to the tier cap), the element runs once, and its output is put
        on that sphere. a2's own Nyquist ratio refers to its paraxial reference and is replaced by the fitted one."""
        shape = field.u.shape
        ratio = nyquist_ratio(fit, field.k0_per_mm, max(field.dx, field.dy))
        refine = shape
        if self.pipe.grid.auto_promote and ratio > 1.0:
            refine = tuple(min(max(self.cap, n), n + 2 * math.ceil(0.5 * n * (ratio - 1.0))) for n in shape)
        if refine != shape:
            field = _refine(field, refine)  # type: ignore[arg-type]
            self._check_cancel()
            self.warnings.append(
                ("grid_promoted", f"면 {op.first}..{op.end}: 맞춤 구면 Nyquist 비 {ratio:.2f} → 격자 N {refine[1]}")
            )
        res = call(field, pilot)
        post = _fitted_reference(fit)
        out = _rereference(res.field, post)
        final = nyquist_ratio(fit, field.k0_per_mm, max(field.dx, field.dy))
        measured = lit_phase_step(out.u)  # R3b LOW 8: the rays miss tilts and masks
        warnings = tuple(w for w in res.warnings if w[0] != "nyquist")
        if final > 1.0 or measured > MEASURED_STEP_LIMIT:
            grid_note = f"격자 N {field.u.shape[1]}, 상한 {self.cap}"
            text = (
                f"면 {op.first}..{op.end}: 맞춤 구면 기준 잔여 위상 Nyquist 비 {final:.2f}, "
                f"잔여 위상 계단 측정 {measured:.2f} rad/px ({grid_note})"
            )
            warnings = (*warnings, ("nyquist", text))
        res = PropResult(
            out, res.pilot, res.extras, {**res.diagnostics, "nyquist_ratio": final}, warnings, res.pop_case
        )
        step = _OpStep(self.labels[op.end], pilot, ref_q, shape, 0, call, refine=refine, post=post)  # type: ignore[arg-type]
        return res, field, step, fit

    def _fit_envelope(self, op: _Op, field: Field, pilot: PilotState) -> Field:
        """Zero-pad the window to the a2 ray envelope on the element's output plane (module docstring). The rays
        start from the unclipped support (:meth:`_unclipped_support`), so the grid does not see apertures."""
        hx, hy = self._unclipped_support(op.first, field, pilot)
        if hx <= 0.0 or hy <= 0.0:
            return field
        ang = 2.0 * math.pi * np.arange(ENVELOPE_DIRECTIONS) / ENVELOPE_DIRECTIONS
        frac = np.repeat(np.asarray(ENVELOPE_FRACTIONS), ENVELOPE_DIRECTIONS)
        x = frac * hx * np.tile(np.cos(ang), len(ENVELOPE_FRACTIONS))
        y = frac * hy * np.tile(np.sin(ang), len(ENVELOPE_FRACTIONS))
        a, b = _ray_cosines(field, pilot, x, y)
        g = np.sqrt(np.clip(1.0 - a * a - b * b, 0.0, None))
        ex, ey, ez, o = _axes(field.frame)
        pos = o + x[:, None] * ex + y[:, None] * ey
        dirs = a[:, None] * ex + b[:, None] * ey + g[:, None] * ez
        sub = replace(self.free, surfaces=self.free.surfaces[: op.end + 1])
        res = trace(sub, RayBundle(pos, dirs, self.wl, surface_index=op.first), self.pipe.glass, start_surface=op.first)
        inside = res.valid.copy()
        for row, k in enumerate(range(op.first, op.end + 1), start=1):  # semi-diameter: where the glass is
            m = self.frames[k]
            loc = (res.pos[row] - m[:3, 3]) @ m[:3, :2]
            with np.errstate(invalid="ignore"):
                inside &= np.hypot(loc[:, 0], loc[:, 1]) <= _radius(self.surfaces[k])
        p, d = res.pos[-1], res.dir[-1]
        c_pos, c_dir = self.chief.pos[op.end, 0], self.chief.dir[op.end, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = ((c_pos - p) @ c_dir) / (d @ c_dir)
            q = p + t[:, None] * d - c_pos
        ok = inside & np.isfinite(t)
        if not ok.any():
            return field
        need = ENVELOPE_MARGIN * float(np.linalg.norm(q[ok], axis=1).max())
        ny, nx = field.u.shape
        shape = (_even_cells(need, field.dy, ny, self.cap), _even_cells(need, field.dx, nx, self.cap))
        return _pad_to(field, shape)

    def _out_axes(self, op: _Op, field: Field) -> tuple[F64, F64]:
        """The element's output frame x/y axes: the input axes carried along the chief (geometry/basis, as a2)."""
        ex, _, _, _ = _axes(field.frame)
        b = np.stack([ex, np.cross(self.chief.dir[op.first - 1, 0], ex)])
        for k in range(op.first, op.end + 1):
            b = transport_basis(b, self.chief.dir[k - 1, 0], self.chief.dir[k, 0], self.surfaces[k].is_mirror)
        return b[0], b[1]

    def _route_fit(self, op: _Op, field: Field, pilot: PilotState, m2_in: float) -> RouteFit | None:
        """Ray fan through the element from the unclipped input support (``ROUTE_RAYS``² rays along the wavefront
        normals, weighted by the paraxial pilot's intensity; no apertures, kept within the semi-diameters) and the
        routing fit of its output beam (``wave/pilot_m2``)."""
        hx, hy = self._unclipped_support(op.first, field, pilot)
        if not (hx > 0.0 and hy > 0.0 and math.isfinite(hx) and math.isfinite(hy)):
            return None
        g = np.linspace(-1.0, 1.0, ROUTE_RAYS)
        gx, gy = np.meshgrid(g * hx, g * hy)
        keep = np.hypot(gx / hx, gy / hy) <= 1.0
        x, y = gx[keep], gy[keep]
        q_inv = np.linalg.inv(np.asarray(pilot.Q))
        weight = np.exp(
            pilot.k0_per_mm * (q_inv[0, 0].imag * x * x + 2.0 * q_inv[0, 1].imag * x * y + q_inv[1, 1].imag * y * y)
        )
        a, b = _ray_cosines(field, pilot, x, y)
        gz = np.sqrt(np.clip(1.0 - a * a - b * b, 0.0, None))
        ex, ey, ez, o = _axes(field.frame)
        pos = o + x[:, None] * ex + y[:, None] * ey
        dirs = a[:, None] * ex + b[:, None] * ey + gz[:, None] * ez
        sub = replace(self.free, surfaces=self.free.surfaces[: op.end + 1])
        res = trace(sub, RayBundle(pos, dirs, self.wl, surface_index=op.first), self.pipe.glass, start_surface=op.first)
        inside = res.valid.copy()
        for row, k in enumerate(range(op.first, op.end + 1), start=1):
            m = self.frames[k]
            loc = (res.pos[row] - m[:3, 3]) @ m[:3, :2]
            with np.errstate(invalid="ignore"):
                inside &= np.hypot(loc[:, 0], loc[:, 1]) <= _radius(self.surfaces[k])
        p, d = res.pos[-1], res.dir[-1]
        c_pos, c_dir = self.chief.pos[op.end, 0], self.chief.dir[op.end, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = ((c_pos - p) @ c_dir) / (d @ c_dir)
            land = p + t[:, None] * d - c_pos
        ok = inside & np.isfinite(t)
        if not ok.any():
            return None
        ox, oy = self._out_axes(op, field)
        n_out = float(self.media[op.end])
        xy = np.stack([land[ok] @ ox, land[ok] @ oy], axis=1)
        u = n_out * np.stack([d[ok] @ ox, d[ok] @ oy], axis=1)
        return fit_route(xy, u, weight[ok], n_out, pilot.k0_per_mm, m2_in)

    def _clips(self, k: int, cur: tuple[Field, PilotState], station: int) -> bool:
        """True when an aperture surface k can block part of the unclipped beam (its support ellipse, filled,
        on the input plane) or the beam support is unknown there."""
        field, pilot = cur
        hx, hy = self._unclipped_support(k, field, propagate_pilot(pilot, self.paths[k] - self.paths[station]))
        if not (hx > 0.0 and hy > 0.0 and math.isfinite(hx) and math.isfinite(hy)):
            return True
        rad = np.repeat(np.linspace(0.0, 1.0, CLIP_RADII), CLIP_AZIMUTHS)
        ang = np.tile(2.0 * math.pi * np.arange(CLIP_AZIMUTHS) / CLIP_AZIMUTHS, CLIP_RADII)
        ex, ey, _, _ = _axes(field.frame)
        pts = self.chief.pos[k, 0] + (rad * hx * np.cos(ang))[:, None] * ex + (rad * hy * np.sin(ang))[:, None] * ey
        m = self.frames[k]
        loc = (pts - m[:3, 3]) @ m[:3, :2]
        if not bool(np.all(aperture_pass(self.surfaces[k], loc[:, 0], loc[:, 1]))):
            return True
        return self._band_clips(k)

    def _band_clips(self, k: int) -> bool:
        """True when a band ray (:meth:`_source_band`) lands on surface k outside its aperture (rca-mask C1)."""
        if self.env_band is None:
            return False
        res, start = self.env_band
        row = k - start + 1  # the ray positions on surface k
        if not 0 < row < res.pos.shape[0]:
            return False
        pts = res.pos[row]
        if not np.all(np.isfinite(pts)):
            return True  # a band ray that misses the surface is not known to pass its aperture (R3c F7)
        m = self.frames[k]
        loc = (pts - m[:3, 3]) @ m[:3, :2]
        return not bool(np.all(aperture_pass(self.surfaces[k], loc[:, 0], loc[:, 1])))

    def _source_band(self, field: Field, pilot: PilotState, start: int) -> None:
        """rca-mask C1: an ``input_field`` (a mask) diffracts into its band, which the envelope rays along the reference
        normals do not see (a flat illumination's normals meet the 4f stop at its centre: 0.56 mm against r = 2 mm, so
        the stop was skipped). Band rays start at the support points (fractions 0, ½, 1 × ``ENVELOPE_DIRECTIONS``
        azimuths, and the support's bounding-box corners) with their direction cosines offset by ±α_B in 8 compass
        directions and to the 4 band-rectangle corners (±α_x, ±α_y), α_B = λ_m·B per axis (``B`` the half-band
        holding all but ``BAND_TAIL_REL``); traced once without apertures, they are read only by :meth:`_clips`
        (a ray that misses a surface counts as clipping there), never by the window sizing."""
        self.env_band = None
        if self.pipe.input_field is None:
            return
        wl_m = field.wl0_mm / field.n
        alpha = [
            wl_m * (band_half_width_px(field.u, axis, BAND_TAIL_REL) + 0.5) / (field.u.shape[axis] * d)
            for axis, d in ((1, field.dx), (0, field.dy))
        ]
        hx, hy = _support_half_widths(field)
        ang = 2.0 * math.pi * np.arange(ENVELOPE_DIRECTIONS) / ENVELOPE_DIRECTIONS
        fracs = (0.0, *ENVELOPE_FRACTIONS)
        frac = np.repeat(np.asarray(fracs), ENVELOPE_DIRECTIONS)
        x0 = frac * hx * np.tile(np.cos(ang), len(fracs))
        y0 = frac * hy * np.tile(np.sin(ang), len(fracs))
        x0 = np.concatenate((x0, hx * np.array([1.0, -1.0, 1.0, -1.0])))  # the support's bounding-box corners
        y0 = np.concatenate((y0, hy * np.array([1.0, 1.0, -1.0, -1.0])))
        a0, b0 = _ray_cosines(field, pilot, x0, y0)
        xs, ys, aa, bb = [], [], [], []
        offsets = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0))
        offsets += tuple((sa, sb, diag) for sa in (1, -1) for sb in (1, -1) for diag in (math.sqrt(2.0), 1.0))
        for sa, sb, diag in offsets:  # the band disc's compass points and the band rectangle's corners (R3c F7)
            xs.append(x0)
            ys.append(y0)
            aa.append(a0 + sa * alpha[0] / diag)
            bb.append(b0 + sb * alpha[1] / diag)
        x, y, a, b = (np.concatenate(v) for v in (xs, ys, aa, bb))
        g = np.sqrt(np.clip(1.0 - a * a - b * b, 0.0, None))
        ex, ey, ez, o = _axes(field.frame)
        pos = o + x[:, None] * ex + y[:, None] * ey
        dirs = a[:, None] * ex + b[:, None] * ey + g[:, None] * ez
        res = trace(self.free, RayBundle(pos, dirs, self.wl, surface_index=start), self.pipe.glass, start_surface=start)
        self.env_band = (res, start)

    def _source_envelope(self, field: Field, pilot: PilotState) -> None:
        """Rays from the source support edge along the wavefront normals, traced once through the system without
        apertures and kept only while they meet each surface within its semi-diameter (I4 R1 M2); with
        ``k_src`` = source support / source pilot w they give the unclipped support at every element."""
        hx, hy = _support_half_widths(field)
        wx, wy = _pilot_w(pilot)
        self.k_src = (hx / wx if 0.0 < wx < math.inf else 0.0, hy / wy if 0.0 < wy < math.inf else 0.0)
        ang = 2.0 * math.pi * np.arange(ENVELOPE_DIRECTIONS) / ENVELOPE_DIRECTIONS
        frac = np.repeat(np.asarray(ENVELOPE_FRACTIONS), ENVELOPE_DIRECTIONS)
        x = frac * hx * np.tile(np.cos(ang), len(ENVELOPE_FRACTIONS))
        y = frac * hy * np.tile(np.sin(ang), len(ENVELOPE_FRACTIONS))
        a, b = _ray_cosines(field, pilot, x, y)
        g = np.sqrt(np.clip(1.0 - a * a - b * b, 0.0, None))
        ex, ey, ez, o = _axes(field.frame)
        pos = o + x[:, None] * ex + y[:, None] * ey
        dirs = a[:, None] * ex + b[:, None] * ey + g[:, None] * ez
        start = self.first_station if isinstance(self.pipe.source, PointSource) else 1
        res = trace(self.free, RayBundle(pos, dirs, self.wl, surface_index=start), self.pipe.glass, start_surface=start)
        alive = [np.isfinite(res.pos[0, :, 0])]
        for row in range(1, res.pos.shape[0]):
            k = start + row - 1
            m = self.frames[k]
            loc = (res.pos[row] - m[:3, 3]) @ m[:3, :2]
            with np.errstate(invalid="ignore"):
                inside = np.isfinite(loc[:, 0]) & (np.hypot(loc[:, 0], loc[:, 1]) <= _radius(self.surfaces[k]))
            alive.append(alive[-1] & inside)
        self.env = (res, start, alive)
        self._source_band(field, pilot, start)

    def _unclipped_support(self, k: int, field: Field, pilot: PilotState) -> tuple[float, float]:
        """Support half-widths along the field axes on surface k's input plane with no aperture anywhere: the
        larger of the source envelope rays there and ``k_src`` x the pilot w (diffraction near a focus)."""
        res, start, alive = self.env
        row = max(k - start, 0)  # the ray segment arriving at surface k
        p, d, ok = res.pos[row], res.dir[row], alive[row]
        c_pos, c_dir = self.chief.pos[k, 0], self.chief.dir[k - 1, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = ((c_pos - p) @ c_dir) / (d @ c_dir)
            q = p + t[:, None] * d - c_pos
        ok = ok & np.isfinite(t)
        ex, ey, _, _ = _axes(field.frame)
        gx = float(np.abs(q[ok] @ ex).max()) if ok.any() else 0.0
        gy = float(np.abs(q[ok] @ ey).max()) if ok.any() else 0.0
        wx, wy = _pilot_w(pilot)
        return max(gx, self.k_src[0] * wx), max(gy, self.k_src[1] * wy)

    # --- free segments ------------------------------------------------------------------------------

    def _segment(
        self,
        start: tuple[Field, PilotState],
        lo: float,
        hi: float,
        length: float,
        k_after: int,
        bind: dict[str, float | None],
        analytic: Callable[..., PropResult] | None = None,
        m: float = 1.0,
    ) -> _Segment:
        field, pilot = start
        medium = Medium(float(self.media[k_after]), self._medium_name(k_after))
        prop = replace(self.pop4, **bind) if analytic is None else analytic  # type: ignore[type-var]
        prior = tuple(self.warnings)
        if length <= 0.0:
            return _Segment(lo, hi, 0.0, medium, prop, start, _relabel(field, pilot, hi), prior=prior)
        if analytic is not None:  # exact everywhere: no reroute, no waist anchor
            res = analytic(field, pilot, length, medium)
            end = _relabel(res.field, res.pilot, hi)
            return _Segment(lo, hi, length, medium, analytic, start, end, prior=prior, analytic=True)
        field, focus_note = self._fit_fresnel_focus(field, pilot, length, bind, m)
        self._check_cancel()
        call, record = _recording(prop)  # the leg plan as the build runs it (frozen for replay)
        res = call(field, pilot, length, medium)
        notes: list[WaveWarning] = [] if focus_note is None else [focus_note]
        while self._lost(res) and 2 * max(field.u.shape) <= self.cap:
            self._check_cancel()
            ratio = res.diagnostics["energy_ratio"]
            field = _pad_to(field, (2 * field.u.shape[0], 2 * field.u.shape[1]))
            notes.append(
                ("grid_promoted", f"구간 {lo:.6g}→{hi:.6g} mm: P_out/P_in {ratio:.4f} → 창 확대 N {field.u.shape[1]}")
            )
            call, record = _recording(prop)
            res = call(field, pilot, length, medium)
        self.warnings.extend((*notes, *res.warnings))
        diag = res.diagnostics
        if bind.get("theta_max_rad") is None and "theta_max_rad" in diag:
            bind = {**bind, "theta_max_rad": float(diag["theta_max_rad"])}
        self._check_cancel()
        plan = getattr(prop, "handoff_plan", None)  # the build call's concentric → ASM hand-off
        if plan is not None and record is not None and all(leg[0] != "concentric" for leg in record):
            # no concentric leg ran: handoff_plan's answer without one (it would re-plan the legs to find that)
            plan = (None, None, False) if prop.grid.auto_promote else None  # type: ignore[attr-defined]
        elif plan is not None:
            plan = plan(field, pilot, length)
        prop = replace(self.pop4, **bind)  # type: ignore[type-var]
        if plan is not None:
            prop = replace(prop, handoff=plan)  # frozen for at() and replay (arch-caustic P2 risk)
        end = _relabel(res.field, res.pilot, hi)
        seg = _Segment(lo, hi, length, medium, prop, (field, pilot), end, prior=prior, notes=tuple(notes))
        seg.end_warnings = res.warnings
        seg.keep(field, length, res, record, build=True)
        self._check_cancel()
        self._waist(seg, res)
        return seg

    def _lost(self, res: PropResult) -> bool:
        """A free segment changed the power by more than ``ENERGY_LOSS_WARN_REL`` (window too small)."""
        ratio = res.diagnostics.get("energy_ratio", 1.0)
        return self.pipe.grid.auto_promote and abs(ratio - 1.0) > ENERGY_LOSS_WARN_REL

    def _waist(self, seg: _Segment, res: PropResult) -> None:
        """Store the pilot-waist field of the segment (pop4 ``extras["waist"]``, else one pop4 call)."""
        field, pilot = seg.start
        d_w = waist_plane_s_mm(pilot) - pilot.s_mm
        if not 0.0 < d_w < seg.length:
            return
        extra = res.extras.get("waist")
        if extra is not None and abs(extra.s_mm - pilot.s_mm - d_w) <= S_TOL_MM * max(1.0, seg.length):
            w_pilot = propagate_pilot(pilot, extra.s_mm - pilot.s_mm)
            waist = (extra, w_pilot)
            seg.waist_warnings = res.warnings  # the segment build made it (its legs past the waist included)
        else:
            call, record = _recording(seg.prop)
            out = call(field, pilot, d_w, seg.medium)
            seg.keep(field, d_w, out, record, build=True)
            waist = (out.field, out.pilot)
            seg.waist_warnings = out.warnings
            seg.waist_call_d = d_w
        seg.waist, seg.waist_d = waist, waist[0].s_mm - pilot.s_mm
        self.waists.append(seg.lo + seg.waist_d * (seg.hi - seg.lo) / seg.length)

    def _fit_fresnel_focus(
        self, field: Field, pilot: PilotState, length: float, bind: dict[str, float | None], m: float = 1.0
    ) -> tuple[Field, WaveWarning | None]:
        """Zero-pad so a Fresnel leg into the pilot waist samples it with ``FOCUS_PX_PER_W0`` px per w0; a
        ``nyquist`` note when the tier cap stops the padding (I4 R1 L2). ``m`` = √M² of an embedded routing pilot
        (the beam's waist is m times the pilot's)."""
        if not self.pipe.grid.auto_promote or field.representation not in ("plane", "sphere_quad", "sphere_exact"):
            return field, None
        theta = bind.get("theta_max_rad")
        theta = theta_max_rad(field, pilot, length) if theta is None else theta
        debye = bind.get("debye_rad")
        debye = debye_estimate_rad(field, pilot, length) if debye is None else debye
        route = segment_route(pilot, length, theta, debye_rad=debye)
        d_w = route.waist_s_mm - pilot.s_mm
        if route.out_route != "fresnel" or route.case not in ("out_in", "out_out") or not 0.0 < d_w <= length:
            return field, None
        wl_m = pilot.wl0_mm / pilot.n
        w_pilot = propagate_pilot(pilot, d_w)
        ny, nx = field.u.shape
        pad = self.pipe.grid.pad
        shape, px = [], []
        for n_ax, d, w0 in ((ny, field.dy, m * _pilot_w(w_pilot)[1]), (nx, field.dx, m * _pilot_w(w_pilot)[0])):
            half = FOCUS_PX_PER_W0 * wl_m * d_w / (2.0 * pad * w0)  # λ_m·d/(pad·2H) ≤ w0/FOCUS_PX_PER_W0
            shape.append(_even_cells(half, d, n_ax, self.cap))
            px.append(w0 * pad * shape[-1] * d / (wl_m * d_w))  # px per w0 at the waist on the padded grid
        note = None
        if min(px) < FOCUS_PX_PER_W0 * (1.0 - 1e-9):
            note = ("nyquist", f"초점 표본 부족: waist {min(px):.2g} px/w0 < {FOCUS_PX_PER_W0} (창 제한 N {self.cap})")
        return _pad_to(field, (shape[0], shape[1])), note

    # --- input field (contract v1.9 C1) -------------------------------------------------------------

    def input_plane(self) -> InputPlane:
        return _plane_of(self._source(self._prepare(), self.chief)[0])

    def _input(self, built: Field) -> tuple[Field, PilotState]:
        """The caller's ``input_field`` after checking it lies on the source-built field's plane and grid."""
        field, pilot = self.pipe.input_field  # type: ignore[misc]
        bad = _off_plane(field, _plane_of(built), self.wl)
        if abs(pilot.s_mm - field.s_mm) > S_TOL_MM or pilot.n != field.n or pilot.wl0_um != field.wl0_um:
            bad.append("pilot s_mm/n/wl0_um")
        frame_err = np.max(np.abs(np.asarray(pilot.frame.matrix) - np.asarray(built.frame.matrix)))
        if not frame_err <= FRAME_MATCH_TOL:  # a Q in another basis would route in the wrong axes (R3b LOW 9)
            bad.append("pilot frame")
        if bad:
            tier = "preview" if self.preview else "full"
            raise ValueError(f"input_field does not lie on the {tier}-tier input plane ({', '.join(bad)} differ)")
        return field, pilot

    # --- run ----------------------------------------------------------------------------------------

    def _prepare(self) -> float:
        """Source plane label s0, chief ray, labels, parabasal bases and the operator plan."""
        s0 = self._source_s()
        self.chief = self._chief(s0)
        self.labels, self.paths = self._labels(self.chief, s0)
        self.bases = tangent_bases(self.free, self.chief)
        self.ops = self._plan()
        self.first_station = self.ops[0].first if self.ops else self.last
        return s0

    def run(self) -> PipelineCache:
        s0 = self._prepare()
        mats = parabasal_matrices(self.free, self.chief, self.wl, self.pipe.glass)
        start_surface = self.chief.start_surface
        self.waists: list[float] = []
        field, pilot = self._source(s0, self.chief)
        given = self.pipe.input_field is not None
        if given:
            field, pilot = self._input(field)
        self._source_envelope(field, pilot)
        p0 = _power(field)
        cur, ideal, m2 = (field, pilot), pilot, 1.0  # (field, routing pilot), paraxial pilot, embedded M²
        kept = 1.0  # numeric-loss ledger (free segments, aperture-free operators), unwarned losses only (R3c F4)
        cur_label, cur_station = field.s_mm, 0 if not isinstance(self.pipe.source, PointSource) else self.first_station
        bind: dict[str, float | None] = {"theta_max_rad": None, "debye_rad": None}
        analytic = self._gauss_prop if isinstance(self.pipe.source, LaserSource) and not given else None
        pieces: list[Piece] = []
        chain: list[_Segment | _OpStep] = []  # the frozen build for replay: segments and operators in order
        for op in self.ops:
            self._check_cancel()
            if op.kind == "aperture" and not self._clips(op.first, (cur[0], ideal), cur_station):
                continue  # an iris the unclipped beam passes whole changes nothing: no station, no extra gap
            seg = self._gap(cur, cur_label, cur_station, op.first, bind, analytic, ideal, m2)
            analytic = None
            pieces.append(seg)
            seg.kept_before, kept = kept, kept * _unwarned_ratio(seg.start[0], seg.end[0], seg.end_warnings)
            f_in, r_in = seg.end
            p_in = seg.ideal_end()
            seed = (lambda i: mats[i - start_surface]) if self._seed_ok(f_in, op.first) else None
            routed_iris = op.kind == "aperture" and r_in is not p_in  # no power: the routing pilot passes it
            res, used, step, fit = self._apply(op, f_in, r_in if routed_iris else p_in, seed, m2)
            self._check_cancel()
            chain += [seg, step]
            if op.end != op.first:  # element input: everything so far plus this element's grid adaptations
                step.interior = self._interior(op, (used, p_in), seed, tuple(self.warnings))
                pieces.append(step.interior)
            self.warnings.extend(res.warnings)
            if not any(self.surfaces[k].apertures for k in range(op.first, op.end + 1)):  # numeric only (D20)
                kept *= _unwarned_ratio(used, res.field, res.warnings)
            elif not any(code == "energy_loss" for code, _ in res.warnings):  # its numeric share (v1.12, R3d N9)
                kept *= float(res.diagnostics.get("map_energy_ratio", 1.0))
            if op.end != op.first:
                self._near_caustic(op, p_in, mats)
            label = self.labels[op.end]
            if fit is not None:  # an aberrating element: the fitted pilot routes from here on
                route = PilotState(fit.q, label, res.pilot.n, self.wl, res.pilot.frame)
                ideal, m2 = res.pilot, fit.m2
            elif routed_iris:
                route, ideal = res.pilot, replace(p_in, frame=res.pilot.frame)
            else:
                route, ideal, m2 = res.pilot, res.pilot, 1.0
            cur = _relabel(res.field, route, label)
            ideal = cur[1] if route is ideal else replace(ideal, s_mm=label)
            cur_label, cur_station = label, op.end
            if op.kind == "aperture":
                pass  # no optical power: the incoming route binding stays (I4 R1 H2)
            elif op.kind == "paraxial":
                bind = {"theta_max_rad": 0.0, "debye_rad": 0.0}
            elif op.kind == "element" and self.pipe.surface_model != "thin" and "theta_max_rad" in res.diagnostics:
                theta = float(res.diagnostics["theta_max_rad"])
                bind = {"theta_max_rad": theta, "debye_rad": None if fit is None else 0.0}
            else:
                bind = {"theta_max_rad": None, "debye_rad": None}
        self._check_cancel()
        pieces.append(self._gap(cur, cur_label, cur_station, self.last, bind, analytic, ideal, m2))
        pieces[-1].kept_before = kept
        chain.append(pieces[-1])
        image_s, s_hi = self.labels[self.last], self.labels[self.last]
        s_end = self.pipe.s_end_mm
        if s_end is not None and s_end > image_s + S_TOL_MM:  # the session's end past the image surface
            self._check_cancel()
            last, n_waists = pieces[-1], len(self.waists)
            length = self.paths[self.last] - self.paths[cur_station] + (s_end - image_s)
            seg = self._segment(cur, cur_label, s_end, length, self.last - 1, dict(bind), analytic, math.sqrt(m2))
            seg.ideal = None if ideal is None or ideal is cur[1] else ideal
            seg.prior, seg.kept_before, seg.branch = last.prior, last.kept_before, True
            self.waists[n_waists:] = [w for w in self.waists[n_waists:] if w > image_s + S_TOL_MM]
            pieces.append(seg)
            chain.append(seg)
            s_hi = s_end
        point = isinstance(self.pipe.source, PointSource)
        if point and given:
            s0 = field.s_mm  # nothing is known about the planes between the point and the input plane
        elif point and s0 < pieces[0].lo:
            pieces.insert(0, self._backward(pieces[0], s0))
        cache = PipelineCache(
            pieces,
            (s0, s_hi),
            self.preview,
            p0,
            self._glass_gaps(),
            self.surfaces,
            tuple(dict.fromkeys(self.warnings)),
            tuple(self.waists),
        )
        cache.floor_s_mm = s0 if point else None
        if s_hi != image_s:  # the image-surface plane keeps its own field: the end of the segment before it
            cache.image_end = (image_s, pieces[-2])
        cache.section_grid = self.pipe.section_grid
        cache.plane, cache.plane_wl_um, cache.chain = _plane_of(field), self.wl, tuple(chain)
        cache.located = tuple((self.labels[k], w) for k, w in self.located)
        cache.warnings = tuple(dict.fromkeys((*(w for _, w in self.located), *cache.warnings)))
        return cache

    def _gap(
        self,
        cur: tuple[Field, PilotState],
        lo: float,
        station: int,
        k_next: int,
        bind: dict[str, float | None],
        analytic: Callable[..., PropResult] | None = None,
        ideal: PilotState | None = None,
        m2: float = 1.0,
    ) -> _Segment:
        """Free segment from the current plane (label ``lo`` at ``station``) to surface ``k_next``'s hit; ``ideal``
        is the paraxial pilot there when a routing pilot (embedded ``m2``) walks the field."""
        hi = self.labels[k_next]
        length = self.paths[k_next] - self.paths[station]
        seg = self._segment(cur, lo, hi, length, k_next - 1, dict(bind), analytic, math.sqrt(m2))
        seg.ideal = None if ideal is None or ideal is cur[1] else ideal
        return seg

    def _backward(self, first: _Segment, s0: float) -> _Segment:
        """Point source: planes between the point and the first operator. The field there is the same exact
        sphere about the point, scaled concentrically (pitch ∝ r, amplitude ∝ 1/r, power kept)."""
        length = self.paths[self.first_station]
        a_first = self.point_a

        def concentric(field: Field, pilot: PilotState, d: float, medium: Medium) -> PropResult:
            r = max(length + d, POINT_MIN_R_REL * length)
            scale = r / length
            frame = field.frame.translated_along_z(d)
            u = (np.asarray(field.u) / scale).astype(FIELD_DTYPE)
            out = replace(field, u=u, dx=field.dx * scale, dy=field.dy * scale, s_mm=field.s_mm + d, ref_R=(r, r))
            q_inv = medium.n / r - 1j * pilot.wl0_mm / (math.pi * (scale * a_first) ** 2)
            pilot_out = PilotState(np.eye(2) / q_inv, field.s_mm + d, pilot.n, pilot.wl0_um, frame)
            return PropResult(replace(out, frame=frame), pilot_out)

        return _Segment(
            s0, first.lo, length, first.medium, concentric, first.start, first.start, origin_d=length, prior=first.prior
        )

    def _interior(
        self,
        op: _Op,
        start: tuple[Field, PilotState],
        seed: Callable[[int], F64] | None,
        prior: tuple[WaveWarning, ...],
    ) -> _Interior:
        first = op.first

        def a2_s(s: float) -> float:
            ks = range(first, op.end + 1)
            labels = [self.labels[k] for k in ks]
            paths = [self.paths[k] - self.paths[first] for k in ks]
            return self.labels[first] + float(np.interp(s, labels, paths))

        def build(out_s: float) -> Callable[[Field, PilotState], PropResult]:
            return self._operator(op, seed, out_s)

        gaps = tuple(
            (self.labels[first] + self.paths[k] - self.paths[first], Medium(float(self.media[k]), self._medium_name(k)))
            for k in range(first, op.end)
        )
        return _Interior(self.labels[first], self.labels[op.end], start, build, a2_s, prior, gaps, self.pop4)

    def _near_caustic(self, op: _Op, pilot: PilotState, mats: list[F64]) -> None:
        """near_caustic when the pilot waist falls inside the element (parabasal pilot in each glass gap)."""
        p = pilot
        start = self.chief.start_surface
        for k in range(op.first, op.end):
            m = mats[k - start]
            q = (m[:2, :2] @ p.Q + m[:2, 2:]) @ np.linalg.inv(m[2:, :2] @ p.Q + m[2:, 2:])
            p = replace(p, Q=0.5 * (q + q.T), n=float(self.media[k]))
            warn = near_caustic_warning(p, self.labels[k], self.labels[k + 1])
            if warn is not None:
                self.warnings.append(warn)
            p = propagate_pilot(p, self.paths[k + 1] - self.paths[k])

    def _glass_gaps(self) -> tuple[_GlassGap, ...]:
        real = [k for k in range(1, self.last + 1) if self.surfaces[k].kind != "COORDBRK"]
        gaps = []
        for k, j in zip(real, real[1:], strict=False):
            if self._medium_name(k) is None:
                continue
            fk, fj = self.frames[k], self.frames[j]
            if not (np.all(np.isfinite(fk)) and np.all(np.isfinite(fj))):
                continue
            sk = math.copysign(1.0, float(self.chief.dir[k, 0] @ fk[:3, 2]))
            sj = math.copysign(1.0, float(self.chief.dir[j - 1, 0] @ fj[:3, 2]))
            gaps.append(_GlassGap(k, j, fk, fj, sk, sj, _radius(self.surfaces[k]), _radius(self.surfaces[j])))
        return tuple(gaps)


def _warm(piece: _Interior, i: int, cancel: CancelToken | None) -> None:
    """Make gap ``i``'s entry plane unless ``cancel`` is set (:meth:`PipelineCache.warm_interiors`). The entry runs in
    ``wave.cancel.scope(cancel)`` (without one, the calling thread's own scope), so a token set meanwhile stops it at
    its next poll; nothing is stored then, and the first query of the gap makes the entry itself. A failure is
    likewise left to the query, which raises."""
    if cancel is not None and cancel.is_cancelled():
        return
    try:
        with wcancel.scope(cancel) if cancel is not None else contextlib.nullcontext():  # R2-L2
            piece.entry(i)
    except Exception:  # noqa: BLE001 - CancelledError, or a failure the query that needs this entry reports
        return


def _plane_of(field: Field) -> InputPlane:
    return InputPlane(field.s_mm, field.frame, field.n, field.dx, field.dy, field.u.shape)  # type: ignore[arg-type]


def _off_plane(field: Field, plane: InputPlane, wl_um: float) -> list[str]:
    """Names of the field properties that differ from ``plane`` (and the build wavelength)."""
    frame_err = np.max(np.abs(np.asarray(field.frame.matrix) - np.asarray(plane.frame.matrix)))
    defects = {
        "shape": field.u.shape != plane.shape,
        "dx/dy": not (
            math.isclose(field.dx, plane.dx_mm, rel_tol=1e-12) and math.isclose(field.dy, plane.dy_mm, rel_tol=1e-12)
        ),
        "s_mm": abs(field.s_mm - plane.s_mm) > S_TOL_MM,
        "frame": not frame_err <= FRAME_MATCH_TOL,
        "n": field.n != plane.n,
        "wl0_um": field.wl0_um != wl_um,
    }
    return [name for name, off in defects.items() if off]


def _radius(surface: Surface) -> float:
    return surface.semi_diameter if surface.semi_diameter > 0.0 else math.inf


def _det_width(pilot: PilotState) -> float:
    """``det(−Im Q⁻¹)`` of the pilot (the TEM00 power with peak amplitude 1 is ∝ 1/√ of it)."""
    return float(np.linalg.det(-np.linalg.inv(np.asarray(pilot.Q)).imag))


def _pilot_w(pilot: PilotState) -> tuple[float, float]:
    """Pilot 1/e² radius per frame axis, ``√(λ0/(π·(−Im Q⁻¹)_ii))``."""
    b = -np.linalg.inv(np.asarray(pilot.Q)).imag
    return tuple(  # type: ignore[return-value]
        math.sqrt(pilot.wl0_mm / (math.pi * b[i, i])) if b[i, i] > 0.0 else math.inf for i in (0, 1)
    )


def _disc(a: float, shape: tuple[int, int], dx: float, dy: float) -> NDArray[np.complex64]:
    """Anti-aliased uniform disc of radius ``a`` (sub-pixel area coverage, ``APERTURE_SUPERSAMPLE``²)."""
    x, y = _coords(shape, dx, dy)
    offsets = (np.arange(APERTURE_SUPERSAMPLE) + 0.5) / APERTURE_SUPERSAMPLE - 0.5
    acc = np.zeros(shape)
    for oy in offsets:
        for ox in offsets:
            acc += np.hypot(x + ox * dx, y + oy * dy) <= a
    return (acc / APERTURE_SUPERSAMPLE**2).astype(FIELD_DTYPE)
