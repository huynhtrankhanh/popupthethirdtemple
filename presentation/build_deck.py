#!/usr/bin/env python3
"""Build self-contained single-file HTML presentation with bundled H.264 MP4 & WebP assets.

Output:
  presentation/physical_realizability_popup_cards.html
"""

import base64
import json
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MEDIA_DIR = ROOT_DIR / "presentation" / "media"
OUT_HTML = ROOT_DIR / "presentation" / "physical_realizability_popup_cards.html"


def b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def collect_assets() -> dict:
    video_keys = [
        "tt_popup",
        "bc_popup",
        "bc_circ_popup",
        "pdf_closed_loop_pipeline",
        "envelope_xray_fold_live",
        "tt_contact",
        "tt_mount",
        "bc_circ_mount",
        "tt_asm",
        "bc_circ_asm",
        "thick_paper_stress_live",
    ]
    image_keys = [
        "hero_tt",
        "hero_bc",
        "hero_bc_circ",
        "cutout_tt_overview",
        "cutout_circ_overview",
        "joint_anatomy",
        "core_notch",
        "circ_fold_strip",
        "tt_asm_witness",
        "tt_stress",
    ]
    assets = {"videos": {}, "images": {}}
    for k in video_keys:
        p = MEDIA_DIR / f"{k}.mp4"
        if not p.is_file():
            raise FileNotFoundError(f"Missing video asset: {p}")
        assets["videos"][k] = b64_file(p)
    for k in image_keys:
        p = MEDIA_DIR / f"{k}.webp"
        if not p.is_file():
            raise FileNotFoundError(f"Missing image asset: {p}")
        assets["images"][k] = "data:image/webp;base64," + b64_file(p)
    return assets


SLIDES_HTML = r"""
<!-- =========================================================================
     SLIDE 01 · HERO TITLE (Template Slide 1 Obsidian Architectural Grid)
     ========================================================================= -->
<section class="slide active" data-title="Title · Track 1 (180°)" data-sec="30" data-cum="0:30"
  data-notes="Visual cue: Let both looping videos run — gesture to The Third Temple (top-right) and Smooth Round Cake (bottom-right), and point to the Track 1 / Track 2 split.
Welcome to our Advanced DSA Final Project on the Physical Realizability of Pop-Up Cards. Our project has two complementary tracks: in Track 1, I'll cover 180° pop-up cards—showing how popup_engine goes from declarative specs to 2-sided printable A4 PDFs, extracts the actual 300-DPI PDF pixels back into MuJoCo 4.0, and proves glue-free, zero-bend, zero-penetration realizability across both rigid sliceforms and smooth elastic curved cylinders. Afterward, Nga will take Track 2 beyond 180° all the way to 360° cards.
Transition: First, why do digital pop-ups fail so often in real paper?">
  <div class="frame-top">
    <div class="top-left">ADVANCED DSA · FINAL PROJECT</div>
    <div class="top-right"><span class="time-pill">0:30</span><span>TRACK 1 · 180° CARDS</span></div>
  </div>
  <div class="slide-body hero-grid">
    <div class="hero-copy">
      <div class="accent-bar-row">
        <span class="pill cobalt">TRACK 1 · 180° CARDS</span>
        <span class="pill vermilion">ZERO GLUE · ZERO VIRTUAL GEARS</span>
        <span class="pill emerald">12/12 VERIFIED</span>
      </div>
      <h1 class="hero-title">Physical Realizability<br/>of Pop-Up Cards</h1>
      <p class="hero-sub">
        A closed-loop computational fabrication &amp; MuJoCo 4.0 physics pipeline bridging
        2-sided printable A4 cardstock sheets and guaranteed glue-free 180° 3D mechanisms.
      </p>
      <div class="hero-kpi-strip">
        <div class="mini-kpi">
          <div class="mini-kpi-val">3 / 3</div>
          <div class="mini-kpi-lbl">Validated Cards · 12/12 PASS</div>
        </div>
        <div class="mini-kpi">
          <div class="mini-kpi-val">0.000<span class="unit">mm</span></div>
          <div class="mini-kpi-lbl">Assembly Solid Penetration</div>
        </div>
        <div class="mini-kpi">
          <div class="mini-kpi-val">300<span class="unit">DPI</span></div>
          <div class="mini-kpi-lbl">Actual PDF-Driven Physics</div>
        </div>
      </div>
      <div class="track-credits">
        <div class="track-badge active-track">
          <span class="tr-kicker">Track 1 · 180° cards</span>
          <span class="tr-name">Huỳnh Trần Khanh</span>
        </div>
        <div class="track-badge next-track">
          <span class="tr-kicker">Track 2 · 360° cards (Next)</span>
          <span class="tr-name">Lê Thị Thúy Nga</span>
        </div>
      </div>
    </div>
    <div class="hero-media-col">
      <div class="vid-card hero-vid">
        <div class="vid-hdr">
          <span class="dot cobalt"></span>
          <span class="vid-label">THE THIRD TEMPLE · 5×4 Rigid Sliceform (9 Slices · 19 Half-Slots)</span>
          <span class="tag-pass">180° ↔ 0°</span>
        </div>
        <div class="vid-wrap">
          <video data-vid="tt_popup" loop muted playsinline></video>
        </div>
      </div>
      <div class="vid-card hero-vid">
        <div class="vid-hdr">
          <span class="dot vermilion"></span>
          <span class="vid-label">SMOOTH ROUND CAKE · MuJoCo 4.0 &lt;flexcomp&gt; Elastic Shells</span>
          <span class="tag-pass">K=0 Curved</span>
        </div>
        <div class="vid-wrap">
          <video data-vid="bc_circ_popup" loop muted playsinline></video>
        </div>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">Advanced DSA Final Project · Track 1: 180° Pop-Up Cards (popup_engine · popup_card.v2)</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">01 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 02 · THE REALIZABILITY GAP (Template Slide 2 + Slide 8 Contrast)
     ========================================================================= -->
<section class="slide" data-title="The Realizability Gap" data-sec="35" data-cum="1:05"
  data-notes="Visual cue: Sweep clockwise across the 4 numbered cards.
Four silent failure modes create a reality gap between graphics and cardstock: (1) Virtual cheats: simulators often weld parts with magic <connect> pins or force wall angles with virtual gears — we ban both and prove locks hold by 6-DOF solid contact friction. (2) Bend-to-fit cheating: we ban flexing uncreased tabs through narrow slots — rigid folding is allowed only on declared crease lines. (3) Solid-through-solid assembly: we replay the full assembly path at <=0.12 mm anti-tunneling substeps with 0 solid contacts. (4) CAD-to-print drift: we close the loop and simulate directly from the actual 300-DPI printable PDF.
Transition: Here is how all four laws fit into a single automated pipeline.">
  <div class="frame-top">
    <div class="top-left">01 · THE REALIZABILITY GAP</div>
    <div class="top-right"><span class="time-pill">0:35 · 1:05</span><span>PHYSICAL LAWS VS. VIRTUAL CHEATS</span></div>
  </div>
  <div class="slide-body std-body">
    <div class="hdr-block">
      <h2>Why Virtual Pop-Ups Fail in Real Cardstock</h2>
      <p class="subtitle">Four non-negotiable physical invariants enforced across every mechanism in <code class="inline">popup_engine</code></p>
    </div>
    <div class="grid-2x2 gap-18">
      <!-- Card 1 -->
      <div class="dark-card law-card">
        <div class="law-top">
          <div class="num-badge cobalt">1</div>
          <div class="law-titles">
            <h3>Zero Virtual Gears &amp; Zero Magic Pins</h3>
            <span class="badge-chip vermilion">BANNED: &lt;connect&gt; &amp; gear cheats</span>
          </div>
        </div>
        <div class="law-visual-row">
          <svg class="law-svg" viewBox="0 0 210 104" fill="none">
            <rect x="6" y="6" width="90" height="92" rx="8" fill="#0F172A" stroke="#C2410C" stroke-dasharray="4 3"/>
            <text x="51" y="23" text-anchor="middle" fill="#F97316" font-size="9" font-weight="700">VIRTUAL CHEAT</text>
            <circle cx="40" cy="58" r="14" stroke="#64748B" stroke-width="2" stroke-dasharray="3 2"/>
            <circle cx="64" cy="58" r="10" stroke="#64748B" stroke-width="2" stroke-dasharray="3 2"/>
            <line x1="22" y1="36" x2="80" y2="82" stroke="#EF4444" stroke-width="2.5"/>
            <text x="51" y="90" text-anchor="middle" fill="#94A3B8" font-size="8">Forced kinematics</text>
            <path d="M100 52 L110 52" stroke="#839EEA" stroke-width="2" marker-end="url(#arr)"/>
            <rect x="114" y="6" width="90" height="92" rx="8" fill="#0F172A" stroke="#1D4ED8"/>
            <text x="159" y="23" text-anchor="middle" fill="#839EEA" font-size="9" font-weight="700">6-DOF CONTACT</text>
            <rect x="128" y="62" width="62" height="7" rx="1" fill="#E2C799"/>
            <rect x="152" y="34" width="14" height="32" rx="1" fill="#3B82F6"/>
            <rect x="152" y="69" width="22" height="5" rx="1" fill="#F97316"/>
            <path d="M159 31 L159 24 M155 27 L159 23 L163 27" stroke="#34D399" stroke-width="1.8"/>
            <text x="159" y="90" text-anchor="middle" fill="#34D399" font-size="8">0.50 N → +0.12 mm</text>
          </svg>
          <p class="law-desc">Every Bayonet L-Hook, half-slot &amp; notched core is verified in MuJoCo 6-DOF rigid-body contact under load (<strong>Tests A–F</strong>).</p>
        </div>
      </div>
      <!-- Card 2 -->
      <div class="dark-card law-card">
        <div class="law-top">
          <div class="num-badge cobalt">2</div>
          <div class="law-titles">
            <h3>Zero Bend-to-Fit Paper Insertion</h3>
            <span class="badge-chip vermilion">BANNED: flexing uncreased tabs</span>
          </div>
        </div>
        <div class="law-visual-row">
          <svg class="law-svg" viewBox="0 0 210 104" fill="none">
            <rect x="6" y="6" width="198" height="92" rx="8" fill="#0F172A" stroke="#334155"/>
            <text x="20" y="24" fill="#839EEA" font-size="9" font-weight="700">DROP  →  SLIDE  →  CREASING ONLY</text>
            <!-- Step 1 drop -->
            <rect x="16" y="72" width="50" height="5" fill="#E2C799"/>
            <rect x="33" y="72" width="16" height="5" fill="#0F172A"/>
            <rect x="36" y="38" width="10" height="22" fill="#3B82F6"/>
            <path d="M41 62 L41 70" stroke="#34D399" stroke-width="1.8"/>
            <text x="41" y="91" text-anchor="middle" fill="#CBD5E1" font-size="8">1. Drop (0 ncon)</text>
            <!-- Step 2 slide -->
            <rect x="80" y="72" width="50" height="5" fill="#E2C799"/>
            <rect x="97" y="72" width="16" height="5" fill="#0F172A"/>
            <rect x="104" y="48" width="10" height="26" fill="#3B82F6"/>
            <path d="M95 62 L112 62" stroke="#F97316" stroke-width="1.8"/>
            <text x="105" y="91" text-anchor="middle" fill="#CBD5E1" font-size="8">2. Slide +5 mm</text>
            <!-- Step 3 fold -->
            <rect x="144" y="72" width="50" height="5" fill="#E2C799"/>
            <rect x="166" y="48" width="10" height="24" fill="#3B82F6"/>
            <rect x="166" y="77" width="18" height="4" fill="#F97316"/>
            <text x="169" y="91" text-anchor="middle" fill="#34D399" font-size="8">3. Fold 90° Flat</text>
          </svg>
          <p class="law-desc">Slots clear full tab spans (<code class="inline">L ≥ span + 0.3 mm</code>). Rigid folding is permitted <em>only</em> along declared crease lines (<strong>Tests G–H</strong>).</p>
        </div>
      </div>
      <!-- Card 3 -->
      <div class="dark-card law-card">
        <div class="law-top">
          <div class="num-badge cobalt">3</div>
          <div class="law-titles">
            <h3>Zero Solid-Through-Solid Assembly</h3>
            <span class="badge-chip vermilion">BANNED: teleporting / tunneling</span>
          </div>
        </div>
        <div class="law-visual-row">
          <img class="law-thumb clickable" data-img="tt_asm_witness" alt="Assembly witness"/>
          <p class="law-desc">Full-card MuJoCo collision replay checks <strong>4,370–5,205 anti-tunneling substeps</strong> (<code class="inline">≤0.12 mm</code>) with <strong>0 solid contacts</strong> (<strong>CHECK_12</strong>).</p>
        </div>
      </div>
      <!-- Card 4 -->
      <div class="dark-card law-card">
        <div class="law-top">
          <div class="num-badge vermilion">4</div>
          <div class="law-titles">
            <h3>Closed-Loop 300-DPI PDF Ground Truth</h3>
            <span class="badge-chip cobalt">ZERO CAD-TO-PRINT DRIFT</span>
          </div>
        </div>
        <div class="law-visual-row">
          <img class="law-thumb clickable" data-img="cutout_tt_overview" alt="2-Sided Duplex A4 Kit"/>
          <p class="law-desc">Physics bodies &amp; textures are extracted back from the <strong>actual 2-sided printable A4 PDF</strong>. Any print flaw fails simulation!</p>
        </div>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">Strict Non-Penetration &amp; Zero-Bend Policy · popup_engine/validator.py</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">02 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 03 · UNIFORM 7-STAGE PIPELINE ARCHITECTURE (Graphical Flow)
     ========================================================================= -->
<section class="slide" data-title="7-Stage Pipeline Architecture" data-sec="45" data-cum="1:50"
  data-notes="Visual cue: Trace top row 01 -> 04, pause on orange highlighted Stage 03 (pdf_extractor.py), then trace bottom row 05 -> 07.
Everything runs from one card-agnostic engine with ZERO card-specific hardcoding inside popup_engine/. Stage 1 (schema.py) compiles any card plugin into popup_card.v2 (cuts, folds, locks, assembly witnesses). Stage 2 (cutout_pipeline.py) generates 1:1 duplex A4 PDF print kits with +1.6 mm mirrored back bleed. Stage 3 (pdf_extractor.py) rasterizes that actual PDF at 300 DPI and feeds extracted masks & textures into every downstream physics stage: Stage 4 zero-gear folding & A5 X-ray, Stage 5 isolated 6-DOF contact tests A–H, Stage 6 full-card non-penetration replay, and Stage 7 400 gsm thick-paper stress testing + 12-check gate.
Transition: Let's see the two distinct physical mechanisms unified by this one engine.">
  <div class="frame-top">
    <div class="top-left">02 · UNIFORM ARCHITECTURE</div>
    <div class="top-right"><span class="time-pill">0:45 · 1:50</span><span>ZERO CARD-SPECIFIC HARDCODING</span></div>
  </div>
  <div class="slide-body std-body">
    <div class="hdr-block">
      <h2>One Uniform 7-Stage Pipeline (<code class="inline-h2">popup_card.v2</code>)</h2>
      <p class="subtitle">Every downstream simulator, contact test, and validator consumes only <code class="inline">design_manifest.json</code> + the actual 2-sided PDF</p>
    </div>

    <div class="pipeline-wrap">
      <!-- Top Row: Stages 1 -> 2 -> 3 -> 4 -->
      <div class="pipe-row">
        <div class="pipe-node" data-jump="3">
          <div class="pipe-head"><span class="pipe-idx">01</span><span class="pipe-mod">schema.py</span></div>
          <div class="pipe-vis pipe-schema-svg">
            <svg viewBox="0 0 210 88" fill="none">
              <rect x="8" y="8" width="90" height="30" rx="5" fill="#1E3A8A" stroke="#839EEA"/>
              <text x="53" y="26" text-anchor="middle" fill="#FFF" font-size="9" font-weight="700">Sliceform 45°</text>
              <rect x="8" y="48" width="90" height="30" rx="5" fill="#7C2D12" stroke="#F97316"/>
              <text x="53" y="66" text-anchor="middle" fill="#FFF" font-size="9" font-weight="700">Cylinders K=0</text>
              <path d="M100 23 L122 44 M100 63 L122 44" stroke="#839EEA" stroke-width="2"/>
              <rect x="122" y="18" width="80" height="52" rx="6" fill="#0F172A" stroke="#34D399" stroke-width="1.5"/>
              <text x="162" y="38" text-anchor="middle" fill="#34D399" font-size="8.5" font-weight="700">popup_card.v2</text>
              <text x="162" y="52" text-anchor="middle" fill="#CBD5E1" font-size="7.5">cuts · folds · tabs</text>
              <text x="162" y="63" text-anchor="middle" fill="#CBD5E1" font-size="7.5">assembly_witness</text>
            </svg>
          </div>
          <div class="pipe-title">Declarative Spec → Manifest</div>
          <div class="pipe-desc">Polygons, creases, locks &amp; kinematics</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-node" data-jump="4">
          <div class="pipe-head"><span class="pipe-idx">02</span><span class="pipe-mod">cutout_pipeline.py</span></div>
          <div class="pipe-vis"><img data-img="cutout_tt_overview" alt="Cutout PDF"/></div>
          <div class="pipe-title">1:1 Duplex A4 Print Kit</div>
          <div class="pipe-desc">305-DPI art, +1.6 mm back bleed, PDF</div>
        </div>

        <div class="pipe-arrow vermilion-arr">→</div>

        <div class="pipe-node highlight-node" data-jump="4">
          <div class="pipe-head"><span class="pipe-idx vermilion-bg">03</span><span class="pipe-mod">pdf_extractor.py</span></div>
          <div class="pipe-vis pipe-schema-svg">
            <svg viewBox="0 0 210 88" fill="none">
              <rect x="6" y="8" width="60" height="72" rx="4" fill="#F8FAFC" stroke="#F97316" stroke-width="1.5"/>
              <rect x="14" y="18" width="44" height="24" fill="#E2C799" stroke="#DC2626" stroke-width="1.5"/>
              <rect x="26" y="28" width="8" height="14" fill="#FFFFFF" stroke="#DC2626"/>
              <text x="36" y="64" text-anchor="middle" fill="#111827" font-size="8" font-weight="700">300 DPI</text>
              <text x="36" y="74" text-anchor="middle" fill="#475569" font-size="7">Actual PDF</text>
              <path d="M70 44 L86 44" stroke="#F97316" stroke-width="2.5"/>
              <rect x="88" y="10" width="116" height="68" rx="6" fill="#0F172A" stroke="#F97316"/>
              <text x="146" y="27" text-anchor="middle" fill="#F97316" font-size="8.5" font-weight="700">CLOSED-LOOP EXTRACT</text>
              <text x="146" y="42" text-anchor="middle" fill="#CBD5E1" font-size="7.5">• Ink L1 cut/slot classify</text>
              <text x="146" y="54" text-anchor="middle" fill="#CBD5E1" font-size="7.5">• Solid mask + arch holes</text>
              <text x="146" y="66" text-anchor="middle" fill="#34D399" font-size="7.5">• Back coverage ≥99.3%</text>
            </svg>
          </div>
          <div class="pipe-title">Closed-Loop PDF Extraction</div>
          <div class="pipe-desc">4-conn flood-fill masks → MuJoCo OBJs</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-node" data-jump="5">
          <div class="pipe-head"><span class="pipe-idx">04</span><span class="pipe-mod">render_pipeline.py</span></div>
          <div class="pipe-vis"><img data-img="circ_fold_strip" alt="Zero-gear fold"/></div>
          <div class="pipe-title">Zero-Gear MuJoCo 360°</div>
          <div class="pipe-desc">BFS spanning tree + &lt;flexcomp&gt; A5 X-ray</div>
        </div>
      </div>

      <!-- Connector from Stage 4 down to Stage 5 -->
      <div class="pipe-turn-bar">
        <span class="turn-badge">ACTUAL EXTRACTED PDF GEOMETRY DRIVES ALL PHYSICS VERIFICATION BELOW</span>
      </div>

      <!-- Bottom Row: Stages 5 -> 6 -> 7 -->
      <div class="pipe-row pipe-row-3">
        <div class="pipe-node" data-jump="6">
          <div class="pipe-head"><span class="pipe-idx">05</span><span class="pipe-mod">contact_physics.py</span></div>
          <div class="pipe-vis"><img data-img="joint_anatomy" alt="6-DOF contacts"/></div>
          <div class="pipe-title">6-DOF Real Contacts (Tests A–H)</div>
          <div class="pipe-desc">Bayonet pull-out, half-slot lift, twist-lock (ZERO &lt;connect&gt;)</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-node" data-jump="7">
          <div class="pipe-head"><span class="pipe-idx">06</span><span class="pipe-mod">assembly_verifier.py · assembly_video.py</span></div>
          <div class="pipe-vis"><img data-img="tt_asm_witness" alt="Assembly witness"/></div>
          <div class="pipe-title">Full-Card Non-Penetration (Test I)</div>
          <div class="pipe-desc">BFS connectivity + ≤0.12 mm anti-tunneling · 0 contacts</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-node pass-node" data-jump="8">
          <div class="pipe-head"><span class="pipe-idx emerald-bg">07</span><span class="pipe-mod">stress_test.py · validator.py</span></div>
          <div class="pipe-vis"><img data-img="tt_stress" alt="Stress & 12-check gate"/></div>
          <div class="pipe-title">400 gsm Stress + 12-Check Gate</div>
          <div class="pipe-desc">5-cycle weakpoint ranking + deterministic CHECK_01–12</div>
        </div>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">Tip: Click any pipeline stage to jump directly to its live graphical proof</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">03 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 04 · MECHANISM TAXONOMY & 3 VALIDATED CARDS (Template Slide 9 Gallery)
     ========================================================================= -->
<section class="slide" data-title="Two Mechanisms, Three Cards" data-sec="45" data-cum="2:35"
  data-notes="Visual cue: Point left-to-right across the three live looping cards.
To prove the engine genuinely generalizes, we validate three complete cards spanning two very different paper physics classes — all passing 12/12 checks. Left: The Third Temple, a flagship 5x4 diagonal-spine rigid sliceform with 9 slices, 19 half-slots, cut archways, and 4 bayonet hooks across 5 duplex A4 sheets. Center: a 3x3 Square Birthday Cake with a crossed 3D candle. Right: a Smooth 360° Round Cake using deformable_cylinders_180 — three concentric developable K=0 cardstock bands flexing smoothly in MuJoCo 4.0 <flexcomp> shells around nested valley-creased circular discs and a notched spine core.
Transition: Now let's zoom into the four core verification stages, starting with closed-loop PDF extraction.">
  <div class="frame-top">
    <div class="top-left">03 · MECHANISM TAXONOMY</div>
    <div class="top-right"><span class="time-pill">0:45 · 2:35</span><span>RIGID SLICEFORMS &amp; ELASTIC SHELLS</span></div>
  </div>
  <div class="slide-body std-body">
    <div class="hdr-block">
      <h2>Two Physical Mechanisms, Three Verified Cards</h2>
      <p class="subtitle">Live zero-gear MuJoCo 4.0 renders driven directly by each card's extracted 2-sided A4 PDF</p>
    </div>
    <div class="gallery-3">
      <!-- Card 1 -->
      <div class="gallery-card">
        <div class="gal-top">
          <span class="pill cobalt">diagonal_sliceform_45</span>
          <span class="tag-pass">12/12 PASS</span>
        </div>
        <div class="gal-vid"><video data-vid="tt_popup" loop muted playsinline></video></div>
        <div class="gal-info">
          <h3>The Third Temple</h3>
          <p class="gal-sub">Flagship 5×4 architectural sliceform with cut archways</p>
          <div class="spec-grid">
            <div><span>Slices</span><strong>9 (5U × 4V)</strong></div>
            <div><span>Joinery</span><strong>19 half-slots · 4 hooks</strong></div>
            <div><span>Folded r_max</span><strong>140.0 mm (+8.5)</strong></div>
            <div><span>Print Kit</span><strong>5 Duplex A4 (10p)</strong></div>
          </div>
        </div>
      </div>
      <!-- Card 2 -->
      <div class="gallery-card">
        <div class="gal-top">
          <span class="pill cobalt">diagonal_sliceform_45</span>
          <span class="tag-pass">12/12 PASS</span>
        </div>
        <div class="gal-vid"><video data-vid="bc_popup" loop muted playsinline></video></div>
        <div class="gal-info">
          <h3>3-Tier Square Birthday Cake</h3>
          <p class="gal-sub">3×3 orthogonal sliceform + 3D crossed pop-up candle</p>
          <div class="spec-grid">
            <div><span>Slices</span><strong>6 (3U × 3V)</strong></div>
            <div><span>Joinery</span><strong>8 half-slots · 4 hooks</strong></div>
            <div><span>Folded r_max</span><strong>123.0 mm (+25.5)</strong></div>
            <div><span>Print Kit</span><strong>4 Duplex A4 (8p)</strong></div>
          </div>
        </div>
      </div>
      <!-- Card 3 -->
      <div class="gallery-card accent-vermilion">
        <div class="gal-top">
          <span class="pill vermilion">deformable_cylinders_180</span>
          <span class="tag-pass">12/12 PASS</span>
        </div>
        <div class="gal-vid"><video data-vid="bc_circ_popup" loop muted playsinline></video></div>
        <div class="gal-info">
          <h3>Smooth 360° Round Cake</h3>
          <p class="gal-sub">3 concentric &lt;flexcomp&gt; shells + nested valley discs</p>
          <div class="spec-grid">
            <div><span>Cylinders</span><strong>Ø 54 / 36 / 14 mm</strong></div>
            <div><span>Joinery</span><strong>6 slit-locks · 11 tabs</strong></div>
            <div><span>Folded r_max</span><strong>74.3 mm (+74.2)</strong></div>
            <div><span>Print Kit</span><strong>4 Duplex A4 (8p)</strong></div>
          </div>
        </div>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">Zero-Bend Orthogonal Sliceforms vs. Developable K=0 Elastic Cardstock Cylinders</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">04 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 05 · CLOSED-LOOP 300-DPI PDF VERIFICATION (Template Slide 6 Split)
     ========================================================================= -->
<section class="slide" data-title="Closed-Loop 300-DPI PDF" data-sec="50" data-cum="3:25"
  data-notes="Visual cue: Watch the live scanner sweep across U1_sanctuary on the left (optionally click 'Temple A4 Kit' to flash the 10-page duplex sheets).
Why simulate the printed PDF instead of CAD? A 1 mm slot shift, blocked archway, or misaligned duplex back ruins a physical print while passing CAD checks. On the left, pdf_extractor.py rasterizes our actual 10-page Third Temple PDF at 300 DPI via pdftoppm, verifies Portrait A4 crosshairs and 99.3%–100% back-side ink coverage, runs tight L1 ink classification for cut/slot/half-slot lines, flood-fills watertight solid masks + interior archways, and decomposes U1_sanctuary into 147 real MuJoCo solid collision boxes and double-sided textures — so any print flaw immediately fails physics.
Transition: Once those real PDF parts enter MuJoCo, we first verify zero-gear folding and envelope containment.">
  <div class="frame-top">
    <div class="top-left">04 · CLOSED-LOOP PDF VERIFICATION</div>
    <div class="top-right"><span class="time-pill">0:50 · 3:25</span><span>SIMULATE THE PRINTED SHEET, NOT CAD</span></div>
  </div>
  <div class="slide-body split-65-35">
    <div class="hdr-block span-all">
      <div class="hdr-row-between">
        <div>
          <h2>Closed-Loop 300-DPI PDF → MuJoCo Physics</h2>
          <p class="subtitle">Real live extraction of <code class="inline">U1_sanctuary</code> from <code class="inline">Third_Temple_Popup_Card_A4_Print_Kit.pdf</code></p>
        </div>
        <div class="view-toggle" data-toggle-group="pdf-stage">
          <button class="vt-btn active" data-target="pdf-vid">Live Extraction Video</button>
          <button class="vt-btn" data-target="pdf-sheet-tt">Temple A4 Kit (10p)</button>
          <button class="vt-btn" data-target="pdf-sheet-cc">Round Cake A4 Kit (8p)</button>
        </div>
      </div>
    </div>

    <div class="stage-left">
      <div class="toggle-pane active" id="pdf-vid">
        <div class="cinema-frame">
          <video data-vid="pdf_closed_loop_pipeline" loop muted playsinline></video>
        </div>
      </div>
      <div class="toggle-pane" id="pdf-sheet-tt">
        <div class="cinema-frame img-frame">
          <img class="clickable" data-img="cutout_tt_overview" alt="Third Temple 10-page Duplex A4 Print Kit"/>
        </div>
      </div>
      <div class="toggle-pane" id="pdf-sheet-cc">
        <div class="cinema-frame img-frame">
          <img class="clickable" data-img="cutout_circ_overview" alt="Round Birthday Cake 8-page Duplex A4 Print Kit"/>
        </div>
      </div>
    </div>

    <div class="stage-right stack-3">
      <div class="dark-card focus-card">
        <div class="fc-icon cobalt">PDF</div>
        <div>
          <h3>2-Sided Duplex Audit</h3>
          <p>Uniform Portrait A4 (Flip on Long Edge), corner crosshairs, +1.6 mm mirrored back bleed. Measured back ink coverage: <strong>100.0%</strong> (Temple), <strong>99.9%</strong> (Sq. Cake), <strong>99.3%</strong> (Round).</p>
        </div>
      </div>
      <div class="dark-card focus-card">
        <div class="fc-icon vermilion">L1</div>
        <div>
          <h3>Pixel-Exact Cut &amp; Hole Masks</h3>
          <p>Tight L1 ink classifier isolates <code class="inline">COL_CUT</code>, <code class="inline">COL_SLOT</code>, and <code class="inline">COL_HSLOT</code> without touching artwork—recovering real interior archways and slot openings.</p>
        </div>
      </div>
      <div class="dark-card focus-card">
        <div class="fc-icon emerald">3D</div>
        <div>
          <h3>Zero-Shortcut Physics Loop</h3>
          <p><code class="inline">mask_to_merged_boxes_mm()</code> builds the exact solid collision geoms used in <code class="inline">CHECK_12</code>. Any defect on the printable PDF immediately breaks physics!</p>
        </div>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">popup_engine/cutout_pipeline.py → popup_engine/pdf_extractor.py (SHA-256 cached 300-DPI pdftoppm)</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">05 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 06 · ZERO-GEAR FOLDING & LIVE A5 ENVELOPE X-RAY
     ========================================================================= -->
<section class="slide" data-title="Zero-Gear Folding & A5 X-Ray" data-sec="45" data-cum="4:10"
  data-notes="Visual cue: Point to synchronized 3D Temple closing (left) + gold A5 envelope X-ray (center-right), then gesture to the round cake <flexcomp> strip (top-right).
Here is the live zero-gear fold sweep of The Third Temple synced frame-for-frame with a 2D X-ray projection of all nine slice bounding boxes. ZERO virtual gears exist anywhere in the MJCF <equality> block: diagonal-spine kinematics satisfy exact rigid isometry (1.7e-16), sweeping monotonically 180° -> 0.2° with zero toggle and 0.045 mm constraint accuracy. All nine slices stay strictly inside the gold 148.5 x 210 mm ISO A5 folded cover (r_max = 140.0 mm, +8.5 mm margin). On the right, the round cake's three developable <flexcomp> shells flatten inside 74.3 mm with 0.00 mm overlap and +0.70 mm cover clearance.
Transition: Folding kinematically is necessary — but will glue-free paper locks actually hold under real forces?">
  <div class="frame-top">
    <div class="top-left">05 · ZERO-GEAR FOLDING &amp; ENVELOPE</div>
    <div class="top-right"><span class="time-pill">0:45 · 4:10</span><span>CHECK_05 · CHECK_06 · CHECK_07 · CHECK_09</span></div>
  </div>
  <div class="slide-body split-65-35">
    <div class="hdr-block span-all">
      <h2>Monotonic 180° → 0° Folding Inside ISO A5</h2>
      <p class="subtitle">Live zero-gear MuJoCo 4.0 trajectory synchronized with real-time X-ray folded envelope verification</p>
    </div>

    <div class="stage-left">
      <div class="cinema-frame">
        <video data-vid="envelope_xray_fold_live" loop muted playsinline></video>
      </div>
    </div>

    <div class="stage-right stack-2">
      <div class="dark-card compact-media-card">
        <div class="card-mini-hdr">
          <span class="dot vermilion"></span>
          <span>ELASTIC &lt;flexcomp&gt; 180° → 9.8° SWEEP</span>
        </div>
        <img class="clickable" data-img="circ_fold_strip" alt="Round cake elastic folding storyboard"/>
        <div class="mini-stat-row">
          <span>r_max <strong>74.3 mm</strong></span>
          <span>cov_clr <strong>+0.70 mm</strong></span>
          <span>overlap <strong>0.00 mm</strong></span>
        </div>
      </div>

      <div class="dark-card inv-card">
        <h3>Verified Kinematic Invariants</h3>
        <ul class="tight-list">
          <li><strong>Zero Virtual Gears:</strong> Audited MJCF <code class="inline">&lt;equality&gt;</code> block—pure hinge &amp; shell mechanics only.</li>
          <li><strong>Exact Rigid Isometry:</strong> <code class="inline">|uL·v| = 1.7×10⁻¹⁶</code> (sliceforms); <code class="inline">arc_err = 0.003 mm</code> (K=0 cylinders).</li>
          <li><strong>Strict Monotonicity:</strong> Zero toggle or snap-through from <code class="inline">90.0° → 179.9°</code> (<code class="inline">eq_err ≤ 0.045 mm</code>).</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">popup_engine/render_pipeline.py · ISO A4 Open (297×210 mm) → ISO A5 Folded (148.5×210 mm)</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">06 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 07 · 6-DOF REAL CONTACT PHYSICS (ZERO <connect> PINS · TESTS A-H)
     ========================================================================= -->
<section class="slide" data-title="6-DOF Real Contact Physics" data-sec="50" data-cum="5:00"
  data-notes="Visual cue: Point through all 4 quadrants in sequence (TL -> TR -> BL -> BR).
To prove glue-free joinery without cheating, contact_physics.py strips out ALL <connect> pins and tests every joint under real 6-DOF rigid-body contact and friction (Tests A–H). Top-left (Tests C & D): a 2x2 sliceform shears 90° -> 35.2° -> 86.2° driven purely by 3D half-slot wall contacts (up to 13 active contacts). Top-right (Tests A, B & G): our zero-bend Bayonet L-Hook drops cleanly with 0 contacts, slides +5 mm, folds flat underneath, and resists 0.50 N pull-out at dz = +0.123 mm plus 4-way shear. Bottom-left (Tests E, F & H): the round cake's whole disc drops into rim chutes and twist-locks +16° with 0 contacts, while its notched central core holds ±3.50 N within ±0.325 mm.
Transition: Individual joints hold — now the hardest test: can the entire card be assembled from flat cutouts without paper ever passing through paper?">
  <div class="frame-top">
    <div class="top-left">06 · 6-DOF REAL CONTACT PHYSICS (CHECK_11)</div>
    <div class="top-right"><span class="time-pill">0:50 · 5:00</span><span>TESTS A–H · ZERO &lt;connect&gt; PINS</span></div>
  </div>
  <div class="slide-body std-body">
    <div class="hdr-block">
      <h2>Every Glue-Free Joint Holds Purely by 6-DOF Contact</h2>
      <p class="subtitle">Real rigid-body contact friction &amp; geometric interlock in MuJoCo (<code class="inline">contact_physics.py</code>) — zero artificial pin constraints</p>
    </div>

    <div class="grid-2x2 contact-grid">
      <!-- Box 1 -->
      <div class="vid-card">
        <div class="vid-hdr">
          <span class="pill-xs cobalt">TEST C &amp; D</span>
          <span class="vid-label">2×2 Sliceform Driven Purely by Half-Slot Contacts</span>
          <span class="metric-tag">90°→35.2°→86.2° · ncon≤13</span>
        </div>
        <div class="vid-wrap"><video data-vid="tt_contact" loop muted playsinline></video></div>
      </div>

      <!-- Box 2 -->
      <div class="vid-card">
        <div class="vid-hdr">
          <span class="pill-xs vermilion">TEST A, B &amp; G</span>
          <span class="vid-label">Zero-Bend Bayonet L-Hook: Drop · Slide · Lock</span>
          <span class="metric-tag">0.50 N → dz=+0.123 mm</span>
        </div>
        <div class="vid-wrap"><video data-vid="tt_mount" loop muted playsinline></video></div>
      </div>

      <!-- Box 3 -->
      <div class="vid-card">
        <div class="vid-hdr">
          <span class="pill-xs vermilion">TEST E, F &amp; H</span>
          <span class="vid-label">Round Cake Whole-Disc Twist-Lock (−16° → +16°)</span>
          <span class="metric-tag">Core ±3.50 N → ±0.325 mm</span>
        </div>
        <div class="vid-wrap"><video data-vid="bc_circ_mount" data-start="5.2" loop muted playsinline></video></div>
      </div>

      <!-- Box 4 -->
      <div class="vid-card">
        <div class="vid-hdr">
          <span class="pill-xs emerald">ANATOMY</span>
          <span class="vid-label">Underside L-Hook Lock &amp; Notched Spine Core</span>
          <div class="mini-switch" data-toggle-group="anat-img">
            <button class="ms-btn active" data-target="anat-lhook">L-Hook</button>
            <button class="ms-btn" data-target="anat-core">Core Notch</button>
          </div>
        </div>
        <div class="vid-wrap img-fit">
          <img class="toggle-pane active clickable" id="anat-lhook" data-img="joint_anatomy" alt="Bayonet L-Hook anatomy closeup"/>
          <img class="toggle-pane clickable" id="anat-core" data-img="core_notch" alt="Unbacked flat hook and notched spine core"/>
        </div>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">Zero &lt;connect&gt; Pins · 4-Way Shear (±0.25 N) · Unbacked Flat Hook (0.50 N) · Zero-Bend Mounting Witnesses</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">07 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 08 · FULL-CARD SOLID NON-PENETRATION ASSEMBLY WITNESS (CHECK_12)
     ========================================================================= -->
<section class="slide" data-title="Full-Card Assembly Witness" data-sec="50" data-cum="5:50"
  data-notes="Visual cue: Let both full-card assembly videos play side-by-side (Third Temple left, Smooth Round Cake right), then highlight the 5 green invariant pills below.
This is Test I / CHECK_12, executed live right inside validator.py using the actual 2-sided PDF collision bodies. We replay the entire human assembly path at dense anti-tunneling resolution (<=0.12 mm translation, <=0.5° rotation per substep — smaller than half the paper thickness). Left: The Third Temple completes in 5,205 substeps — base anchors drop and fold 90°, the pre-slotted upper frame lowers onto the base, and outer cover Sheet 2 locks onto Sheet 1's four dual-fold perimeter tabs — 0 solid contacts, 0.0000 mm pen. Right: the Smooth Round Cake completes in 4,627 substeps — rolling flat bands into drums, twist-locking circular tops, dropping the notched flame core through all 3 tiers — again 0 solid contacts. Every step enforces C⁰ continuity, causal free-space entry, permitted folds only, and 100% mechanical connectivity.
Transition: Finally, what happens when a maker prints on heavy 400 gsm cardstock and folds the card repeatedly?">
  <div class="frame-top">
    <div class="top-left">07 · FULL-CARD ASSEMBLY WITNESS (TEST I / CHECK_12)</div>
    <div class="top-right"><span class="time-pill">0:50 · 5:50</span><span>ANTI-TUNNELING ≤ 0.12 mm SUBSTEPS</span></div>
  </div>
  <div class="slide-body std-body">
    <div class="hdr-block">
      <h2>Zero Solid-Through-Solid Full-Card Assembly</h2>
      <p class="subtitle">Live MuJoCo collision witness replayed from actual 2-sided PDF cutouts — every step obeys C⁰ continuity &amp; permitted folds only</p>
    </div>

    <div class="dual-cinema">
      <div class="vid-card tall-vid">
        <div class="vid-hdr">
          <span class="pill-xs cobalt">SLICEFORM · 11/11 PARTS</span>
          <span class="vid-label">The Third Temple — 5,205 Substeps</span>
          <span class="tag-pass">0 Contacts · 0.000 mm</span>
        </div>
        <div class="vid-wrap"><video data-vid="tt_asm" loop muted playsinline></video></div>
      </div>

      <div class="vid-card tall-vid">
        <div class="vid-hdr">
          <span class="pill-xs vermilion">ELASTIC CYLINDERS · 11/11 PARTS</span>
          <span class="vid-label">Smooth Round Cake — 4,627 Substeps</span>
          <span class="tag-pass">0 Contacts · 0.000 mm</span>
        </div>
        <div class="vid-wrap"><video data-vid="bc_circ_asm" loop muted playsinline></video></div>
      </div>
    </div>

    <div class="inv-pill-bar">
      <div class="inv-pill"><span>✓</span> C⁰ Continuous Motion</div>
      <div class="inv-pill"><span>✓</span> Causal Free-Space Entry</div>
      <div class="inv-pill"><span>✓</span> Permitted Folds Allowlist Only</div>
      <div class="inv-pill"><span>✓</span> 100% Mechanical Connectivity (incl. Sheet 1↔2)</div>
      <div class="inv-pill"><span>✓</span> Exact Seated Final Pose</div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">popup_engine/assembly_verifier.py + assembly_video.py · Live per-frame collision guard</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">08 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 09 · THICK-PAPER 5-CYCLE STRESS & WEAKPOINTS (Template Slide 11)
     ========================================================================= -->
<section class="slide" data-title="Thick-Paper Stress Audit" data-sec="40" data-cum="6:30"
  data-notes="Visual cue: Point to the live <flexcomp> cycle & sweeping telemetry curves (left), then the weakpoint bar chart & KPI cards (right).
Crafters often print on heavy 0.55 mm / 400 gsm cover stock — 3.88x higher bending rigidity (t³) and 2.4x stiffer creases. stress_test.py runs 5 continuous fold-and-expand cycles in MuJoCo 4.0 to pinpoint structural weakpoints quantitatively. On the left, live telemetry on the round cake shows peak load concentrating near 12° closed at the Central Spine Core P0->D1 notch (2.90 N) — about 9x higher than sliceform half-slots (0.18–0.32 N). Across all 5 heavy-stock cycles, elastic shell strain stays under 1.99%, inter-layer overlap remains 0.00 mm, and Cycle-5 height drift is just +0.02 mm on the round cake.
Transition: Let's wrap up with the full 12-check verification scoreboard.">
  <div class="frame-top">
    <div class="top-left">08 · THICK-PAPER STRESS &amp; WEAKPOINT AUDIT</div>
    <div class="top-right"><span class="time-pill">0:40 · 6:30</span><span>0.55 mm / 400 gsm · 5 CYCLES</span></div>
  </div>
  <div class="slide-body split-62-38">
    <div class="hdr-block span-all">
      <h2>5-Cycle Heavy Cardstock Stress &amp; Weakpoints</h2>
      <p class="subtitle">0.55 mm / 400 gsm cover stock (3.88× bending rigidity <code class="inline">t³</code>, 1.57× mass, 2.4× crease stiffness) — zero numerical drift</p>
    </div>

    <div class="stage-left">
      <div class="cinema-frame">
        <video data-vid="thick_paper_stress_live" loop muted playsinline></video>
      </div>
    </div>

    <div class="stage-right stack-stress">
      <!-- Dark-adapted Template Slide 11 Horizontal Bar Chart -->
      <div class="dark-card chart-card">
        <h3>Top Weakpoint Joint Loads (Peak N)</h3>
        <div class="bar-chart">
          <div class="bar-row">
            <div class="bar-head"><span class="bar-lbl"><strong>Round Cake</strong> · Core P0→D1</span><span class="bar-val vermilion-txt">2.90 N</span></div>
            <div class="bar-track"><div class="bar-fill vermilion-fill" style="width:100%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-head"><span class="bar-lbl"><strong>Round Cake</strong> · D2 Valley Seam</span><span class="bar-val orange-txt">1.47 N</span></div>
            <div class="bar-track"><div class="bar-fill orange-fill" style="width:51%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-head"><span class="bar-lbl"><strong>Square Cake</strong> · Half-Slot U2_V3</span><span class="bar-val sky-txt">0.32 N</span></div>
            <div class="bar-track"><div class="bar-fill cobalt-fill" style="width:18%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-head"><span class="bar-lbl"><strong>Third Temple</strong> · Half-Slot U5_V4</span><span class="bar-val sky-txt">0.18 N</span></div>
            <div class="bar-track"><div class="bar-fill sky-fill" style="width:12%"></div></div>
          </div>
        </div>
        <p class="chart-foot">Pinpoints exact reinforcement loci: spine core notches carry ~9× higher load than orthogonal sliceform half-slots.</p>
      </div>

      <!-- Template Slide 5/11 KPI Cards -->
      <div class="kpi-row-3">
        <div class="dark-card kpi-mini">
          <div class="kpi-num emerald-txt">0.00<span class="unit">mm</span></div>
          <div class="kpi-name">Layer Overlap</div>
          <div class="kpi-cap">All 3 cards · 5 cycles</div>
        </div>
        <div class="dark-card kpi-mini">
          <div class="kpi-num sky-txt">1.99<span class="unit">%</span></div>
          <div class="kpi-name">Peak Shell Strain</div>
          <div class="kpi-cap">C2 &lt;flexcomp&gt; drum</div>
        </div>
        <div class="dark-card kpi-mini">
          <div class="kpi-num orange-txt">+0.02<span class="unit">mm</span></div>
          <div class="kpi-name">Cycle-5 Drift</div>
          <div class="kpi-cap">Round (+0.47 Temple)</div>
        </div>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">popup_engine/stress_test.py · Peak Spine Torque: 0.365 N·m (Temple) · 0.312 N·m (Sq. Cake) · 0.585 N·m (Round)</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">09 / 10</span>
    </div>
  </div>
</section>

<!-- =========================================================================
     SLIDE 10 · 12-CHECK VERIFICATION MATRIX & CLOSING (Template Slide 10 Table)
     ========================================================================= -->
<section class="slide" data-title="12-Check Gate & Track 2 Bridge" data-sec="30" data-cum="7:00"
  data-notes="Visual cue: Gesture across the 12-check matrix, point to the reproducible CLI command, and finish cleanly on the Track 2 handoff banner.
Everything in Track 1 converges into one deterministic 12-check physical realizability gate — spanning zero-glue joinery, cut and fold manufacturability, rigid and K=0 elastic isometry, zero virtual gears, A5 envelope containment, 6-DOF contacts, and live PDF-driven CHECK_12 non-penetration assembly. All three 180° cards pass 12/12 from one reproducible command, proving that when you simulate the actual printed PDF with real contacts and anti-tunneling witnesses, what passes in physics folds cleanly in paper.
Transition: So far, every card we've verified opens from 0° to 180°. Now I'll hand over to Nga for Track 2: what happens if we don't stop at 180°—and try to close the card all the way around to 360°?">
  <div class="frame-top">
    <div class="top-left">09 · TRACK 1 GATE &amp; HANDOFF TO TRACK 2</div>
    <div class="top-right"><span class="time-pill">0:30 · 7:00</span><span>TRACK 1: 12/12 PASS → TRACK 2</span></div>
  </div>
  <div class="slide-body std-body">
    <div class="hdr-block">
      <div class="hdr-row-between">
        <div>
          <h2>12/12 Physical Realizability — Verified End-to-End</h2>
          <p class="subtitle">Complete deterministic audit output from <code class="inline">realizability_report.json</code> across all three card plugins</p>
        </div>
        <div class="thumb-trio">
          <img class="clickable" data-img="hero_tt" title="The Third Temple (12/12 PASS)"/>
          <img class="clickable" data-img="hero_bc" title="3-Tier Square Cake (12/12 PASS)"/>
          <img class="clickable" data-img="hero_bc_circ" title="Smooth Round Cake (12/12 PASS)"/>
        </div>
      </div>
    </div>

    <div class="matrix-2col">
      <table class="audit-tbl">
        <thead>
          <tr><th>Check</th><th>Invariant Verified</th><th>Measured Proof</th><th>Status</th></tr>
        </thead>
        <tbody>
          <tr><td class="cid">01</td><td>Zero-Glue Tab &amp; Slot</td><td>0 glue joints · 8–15 tabs</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">02</td><td>Mechanical Interlock</td><td>0 crease-straddling · exact 3D reg</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">03</td><td>Cut Manufacturability</td><td>Corner ≥73.7° · web ≥4.80 mm</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">04</td><td>Fold Realizability</td><td>0 blind creases · solid bridges</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">05</td><td>Rigid &amp; K=0 Isometry</td><td>|uL·v|=1.7e-16 · arc_err 0.003 mm</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">06</td><td>Zero Virtual Gears</td><td>0 artificial gears in MJCF</td><td><span class="pass-dot">PASS</span></td></tr>
        </tbody>
      </table>

      <table class="audit-tbl">
        <thead>
          <tr><th>Check</th><th>Invariant Verified</th><th>Measured Proof</th><th>Status</th></tr>
        </thead>
        <tbody>
          <tr><td class="cid">07</td><td>Monotonic 0°–180° Fold</td><td>90°→179.9° · eq_err ≤0.43 mm</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">08</td><td>Collision-Free Bays</td><td>Gap ≥9–30 mm · 0.00 mm overlap</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">09</td><td>Folded A5 Envelope</td><td>r_max 74–140 mm ≤ 148.5 mm</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">10</td><td>A4 Sheet Fit &amp; Margin</td><td>≥5 mm margin · ≥2 mm part gap</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr><td class="cid">11</td><td>6-DOF Contacts (A–H)</td><td>0 &lt;connect&gt; · 0.50–3.50 N PASS</td><td><span class="pass-dot">PASS</span></td></tr>
          <tr class="row-hi"><td class="cid">12</td><td>Live PDF Non-Penetration</td><td>4.4k–5.2k substeps · 0.000 mm pen</td><td><span class="pass-dot">PASS</span></td></tr>
        </tbody>
      </table>
    </div>

    <div class="closing-bar">
      <div class="cmd-box">
        <span class="cmd-lbl">TRACK 1 REPRO</span>
        <code>MUJOCO_GL=osmesa .venv/bin/python popup_cli.py build --all</code>
      </div>
      <div class="handoff-bridge">
        <span class="ho-pill">NEXT · TRACK 2 (360° CARDS) →</span>
        <span class="ho-text">0°–180° verified in physics. <strong>What if the card doesn't stop at 180°?</strong></span>
      </div>
    </div>
  </div>
  <div class="frame-bot">
    <div class="bot-left">Advanced DSA Final Project · Track 1 (180° Cards) Complete → Next: Track 2 (360° Cards · Lê Thị Thúy Nga)</div>
    <div class="bot-right">
      <div class="template-dots"><i class="d1"></i><i class="d2"></i><i class="d3"></i><i class="d4"></i></div>
      <span class="slide-num">10 / 10</span>
    </div>
  </div>
</section>
"""


CSS_TEXT = r"""
:root {
  /* Exact Template Slide 1 + Section 2 Obsidian Palette (#0F172A exact match!) */
  --bg-canvas: #0F172A;
  --bg-deep: #09101F;
  --bg-card: #182234;
  --bg-card-2: #1E293B;
  --border-grid: #3B4559;
  --border-soft: rgba(148, 163, 184, 0.20);
  --cobalt: #1D4ED8;
  --cobalt-bright: #3B82F6;
  --periwinkle: #839EEA;
  --sky: #99AFED;
  --vermilion: #C2410C;
  --orange: #F97316;
  --emerald: #34D399;
  --white: #FFFFFF;
  --slate: #CBD5E1;
  --muted: #94A3B8;
  --font-sans: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  --font-mono: "JetBrains Mono", "DejaVu Sans Mono", ui-monospace, SFMono-Regular, monospace;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

html, body {
  width: 100%;
  height: 100%;
  overflow: hidden;
  background: #070B13;
  color: var(--white);
  font-family: var(--font-sans);
  -webkit-font-smoothing: antialiased;
  user-select: none;
}

/* 16:9 Scaled Stage */
#viewport {
  width: 100vw;
  height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  position: relative;
  overflow: hidden;
}

#deck {
  width: 1440px;
  height: 810px;
  position: relative;
  background: var(--bg-canvas);
  box-shadow: 0 28px 90px rgba(0, 0, 0, 0.72), 0 0 0 1px rgba(148, 163, 184, 0.14);
  transform-origin: center center;
  overflow: hidden;
}

.slide {
  position: absolute;
  inset: 0;
  display: none;
  flex-direction: column;
  background-color: var(--bg-canvas);
  background-image:
    linear-gradient(rgba(148, 163, 184, 0.045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148, 163, 184, 0.045) 1px, transparent 1px),
    radial-gradient(1100px 560px at 85% 12%, rgba(29, 78, 216, 0.11), transparent 65%),
    radial-gradient(760px 440px at 10% 92%, rgba(194, 65, 12, 0.07), transparent 65%);
  background-size: 80px 80px, 80px 80px, 100% 100%, 100% 100%;
}

.slide.active {
  display: flex;
  animation: fadeSlide 240ms ease-out;
}

@keyframes fadeSlide {
  from { opacity: 0; transform: translateY(6px); }
  to   { opacity: 1; transform: translateY(0); }
}

/* Template Slide 1 Architectural Hairline Top & Bottom Bars */
.frame-top {
  height: 54px;
  min-height: 54px;
  display: grid;
  grid-template-columns: 1fr 440px;
  border-bottom: 1px solid var(--border-grid);
  align-items: center;
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}
.top-left {
  padding: 0 42px;
  color: var(--periwinkle);
  white-space: nowrap;
}
.top-right {
  height: 100%;
  border-left: 1px solid var(--border-grid);
  padding: 0 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  color: var(--slate);
  font-size: 11px;
  letter-spacing: 0.09em;
  white-space: nowrap;
}
.time-pill {
  background: rgba(29, 78, 216, 0.24);
  border: 1px solid rgba(131, 158, 234, 0.45);
  color: var(--sky);
  padding: 3px 10px;
  border-radius: 99px;
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.03em;
  white-space: nowrap;
  flex-shrink: 0;
}

.frame-bot {
  height: 46px;
  min-height: 46px;
  display: grid;
  grid-template-columns: 1fr 440px;
  border-top: 1px solid var(--border-grid);
  align-items: center;
  font-size: 12.5px;
  color: var(--muted);
}
.bot-left {
  padding: 0 42px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.bot-right {
  height: 100%;
  border-left: 1px solid var(--border-grid);
  padding: 0 28px;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.template-dots { display: flex; gap: 10px; align-items: center; }
.template-dots i { display: inline-block; width: 13px; height: 13px; border-radius: 50%; }
.template-dots .d1 { background: var(--cobalt); }
.template-dots .d2 { background: var(--vermilion); }
.template-dots .d3 { background: var(--sky); }
.template-dots .d4 { background: var(--slate); }
.slide-num {
  font-family: var(--font-mono);
  font-size: 12.5px;
  font-weight: 700;
  color: var(--slate);
  letter-spacing: 0.08em;
}

/* Main Content Regions */
.slide-body {
  flex: 1;
  min-height: 0;
  padding: 24px 42px 20px;
  overflow: hidden;
}
.std-body {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.hdr-block h2 {
  font-size: 36px;
  font-weight: 800;
  line-height: 1.12;
  letter-spacing: -0.02em;
  color: var(--white);
}
.subtitle {
  margin-top: 6px;
  font-size: 16.5px;
  color: var(--slate);
  line-height: 1.35;
}
code.inline {
  font-family: var(--font-mono);
  font-size: 0.88em;
  background: rgba(131, 158, 234, 0.14);
  color: var(--sky);
  padding: 1px 6px;
  border-radius: 5px;
}
code.inline-h2 {
  font-family: var(--font-mono);
  font-size: 0.82em;
  color: var(--periwinkle);
  font-weight: 700;
}

.hdr-row-between {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 18px;
}

/* Pills & Tags */
.pill {
  display: inline-flex;
  align-items: center;
  padding: 5px 12px;
  border-radius: 99px;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.pill.cobalt { background: rgba(29, 78, 216, 0.28); color: #93C5FD; border: 1px solid rgba(59, 130, 246, 0.5); }
.pill.vermilion { background: rgba(194, 65, 12, 0.28); color: #FDBA74; border: 1px solid rgba(249, 115, 22, 0.55); }
.pill.emerald { background: rgba(16, 185, 129, 0.18); color: var(--emerald); border: 1px solid rgba(52, 211, 153, 0.5); }

.pill-xs {
  padding: 2px 8px;
  border-radius: 6px;
  font-size: 10.5px;
  font-weight: 800;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.pill-xs.cobalt { background: var(--cobalt); color: var(--white); }
.pill-xs.vermilion { background: var(--vermilion); color: var(--white); }
.pill-xs.emerald { background: #065F46; color: var(--emerald); }

.tag-pass {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  color: var(--emerald);
  background: rgba(16, 185, 129, 0.14);
  border: 1px solid rgba(52, 211, 153, 0.42);
  padding: 2px 9px;
  border-radius: 99px;
}
.metric-tag {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  color: var(--sky);
}

/* SLIDE 1 HERO */
.hero-grid {
  display: grid;
  grid-template-columns: 1.15fr 0.95fr;
  gap: 36px;
  align-items: center;
  padding: 28px 42px;
}
.accent-bar-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 22px; }
.hero-title {
  font-size: 62px;
  font-weight: 850;
  line-height: 1.05;
  letter-spacing: -0.025em;
  color: var(--white);
}
.hero-sub {
  margin-top: 22px;
  font-size: 20px;
  line-height: 1.48;
  color: var(--slate);
  max-width: 660px;
}
.hero-kpi-strip {
  margin-top: 34px;
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 14px;
}
.mini-kpi {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 14px;
  padding: 15px 16px;
}
.mini-kpi-val {
  font-size: 30px;
  font-weight: 800;
  font-family: var(--font-mono);
  color: var(--white);
}
.mini-kpi-val .unit { font-size: 16px; color: var(--periwinkle); margin-left: 2px; }
.mini-kpi-lbl { margin-top: 4px; font-size: 12.5px; color: var(--slate); }

.track-credits {
  margin-top: 20px;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.track-badge {
  background: rgba(15, 23, 42, 0.72);
  border: 1px solid var(--border-soft);
  border-radius: 12px;
  padding: 10px 14px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.track-badge.active-track {
  border-color: rgba(131, 158, 234, 0.65);
  background: rgba(29, 78, 216, 0.16);
}
.track-badge.next-track {
  opacity: 0.72;
}
.tr-kicker {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--sky);
  letter-spacing: 0.04em;
}
.track-badge.next-track .tr-kicker { color: var(--muted); }
.tr-name { font-size: 15px; font-weight: 800; color: var(--white); }

.hero-media-col {
  display: grid;
  grid-template-rows: 1fr 1fr;
  gap: 16px;
  height: 100%;
  max-height: 640px;
}
.hero-vid { height: 100%; }

/* Video & Dark Cards */
.dark-card {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 16px;
  padding: 18px 20px;
}
.vid-card {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 14px;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  min-height: 0;
}
.vid-hdr {
  height: 36px;
  min-height: 36px;
  padding: 0 12px;
  display: flex;
  align-items: center;
  gap: 9px;
  background: rgba(11, 17, 30, 0.72);
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
}
.vid-label {
  font-size: 12.5px;
  font-weight: 700;
  color: var(--white);
  flex: 1;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
.dot.cobalt { background: var(--cobalt-bright); }
.dot.vermilion { background: var(--orange); }

.vid-wrap {
  flex: 1;
  min-height: 0;
  background: var(--bg-deep);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  position: relative;
}
.vid-wrap video, .vid-wrap img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}

/* SLIDE 2: 2x2 Laws */
.grid-2x2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  grid-template-rows: 1fr 1fr;
  flex: 1;
  min-height: 0;
}
.gap-18 { gap: 18px; }
.law-card {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 12px;
}
.law-top { display: flex; align-items: center; gap: 14px; }
.num-badge {
  width: 38px; height: 38px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: 17px; color: var(--white); flex-shrink: 0;
}
.num-badge.cobalt { background: var(--cobalt); }
.num-badge.vermilion { background: var(--vermilion); }
.law-titles { display: flex; align-items: center; justify-content: space-between; flex: 1; gap: 8px; }
.law-titles h3 { font-size: 19px; font-weight: 800; color: var(--white); }
.badge-chip {
  font-size: 10.5px; font-weight: 800; letter-spacing: 0.06em;
  padding: 4px 10px; border-radius: 99px; white-space: nowrap;
}
.badge-chip.vermilion { background: rgba(194, 65, 12, 0.25); color: #FDBA74; border: 1px solid rgba(249, 115, 22, 0.45); }
.badge-chip.cobalt { background: rgba(29, 78, 216, 0.25); color: #93C5FD; border: 1px solid rgba(59, 130, 246, 0.45); }

.law-visual-row {
  display: grid;
  grid-template-columns: 225px 1fr;
  gap: 16px;
  align-items: center;
  flex: 1;
  min-height: 0;
}
.law-svg { width: 100%; height: 112px; }
.law-thumb {
  width: 100%; height: 132px; object-fit: cover;
  border-radius: 10px; border: 1px solid rgba(148, 163, 184, 0.22);
}
.law-desc { font-size: 15px; line-height: 1.48; color: var(--slate); }
.law-desc strong { color: var(--white); }

/* SLIDE 3: 7-Stage Pipeline */
.pipeline-wrap {
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 12px;
}
.pipe-row {
  display: grid;
  grid-template-columns: 1fr 22px 1fr 22px 1fr 22px 1fr;
  align-items: center;
  gap: 6px;
  flex: 1;
  min-height: 0;
}
.pipe-row-3 {
  grid-template-columns: 1fr 28px 1fr 28px 1fr;
}
.pipe-arrow {
  text-align: center;
  font-size: 24px;
  font-weight: 800;
  color: var(--periwinkle);
}
.vermilion-arr { color: var(--orange); }
.pipe-node {
  height: 100%;
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 14px;
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  cursor: pointer;
  transition: transform 150ms ease, border-color 150ms ease;
}
.pipe-node:hover {
  transform: translateY(-2px);
  border-color: var(--periwinkle);
}
.highlight-node {
  border-color: rgba(249, 115, 22, 0.72);
  box-shadow: 0 0 24px rgba(194, 65, 12, 0.18);
}
.pass-node {
  border-color: rgba(52, 211, 153, 0.55);
}
.pipe-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.pipe-idx {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 800;
  background: var(--cobalt);
  color: var(--white);
  padding: 2px 8px;
  border-radius: 6px;
}
.pipe-idx.vermilion-bg { background: var(--vermilion); }
.pipe-idx.emerald-bg { background: #047857; }
.pipe-mod {
  font-family: var(--font-mono);
  font-size: 11.5px;
  color: var(--sky);
}
.pipe-vis {
  flex: 0 0 124px;
  height: 124px;
  background: var(--bg-deep);
  border-radius: 9px;
  border: 1px solid rgba(148, 163, 184, 0.14);
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}
.pipe-vis img { width: 100%; height: 100%; object-fit: cover; }
.pipe-schema-svg svg { width: 100%; height: 100%; }
.pipe-title { font-size: 15.5px; font-weight: 800; color: var(--white); }
.pipe-desc { font-size: 12.5px; color: var(--slate); line-height: 1.3; }

.pipe-turn-bar {
  display: flex;
  align-items: center;
  justify-content: center;
  position: relative;
}
.pipe-turn-bar::before {
  content: "";
  position: absolute;
  left: 40px; right: 40px; top: 50%;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--orange), var(--periwinkle), transparent);
}
.turn-badge {
  position: relative;
  background: var(--bg-canvas);
  border: 1px solid rgba(249, 115, 22, 0.55);
  color: #FDBA74;
  padding: 4px 16px;
  border-radius: 99px;
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.1em;
}

/* SLIDE 4: 3-Card Gallery */
.gallery-3 {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 20px;
  flex: 1;
  min-height: 0;
}
.gallery-card {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 16px;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-height: 0;
}
.gallery-card.accent-vermilion { border-color: rgba(249, 115, 22, 0.55); }
.gal-top { display: flex; align-items: center; justify-content: space-between; }
.gal-vid {
  flex: 1;
  min-height: 0;
  background: var(--bg-deep);
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid rgba(148, 163, 184, 0.14);
}
.gal-vid video { width: 100%; height: 100%; object-fit: cover; display: block; }
.gal-info h3 { font-size: 20px; font-weight: 800; color: var(--white); }
.gal-sub { font-size: 13px; color: var(--slate); margin-top: 3px; }
.spec-grid {
  margin-top: 10px;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}
.spec-grid > div {
  background: var(--bg-deep);
  border: 1px solid rgba(148, 163, 184, 0.12);
  border-radius: 8px;
  padding: 6px 9px;
  display: flex;
  flex-direction: column;
}
.spec-grid span { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
.spec-grid strong { font-size: 12.5px; font-family: var(--font-mono); color: var(--white); margin-top: 2px; }

/* SPLIT LAYOUTS (Slides 5, 6, 9) */
.split-65-35 {
  display: grid;
  grid-template-columns: 1.82fr 1fr;
  grid-template-rows: auto 1fr;
  gap: 16px 22px;
}
.split-62-38 {
  display: grid;
  grid-template-columns: 1.64fr 1fr;
  grid-template-rows: auto 1fr;
  gap: 16px 22px;
}
.span-all { grid-column: 1 / -1; }
.stage-left, .stage-right { min-height: 0; display: flex; flex-direction: column; }

.cinema-frame {
  flex: 1;
  min-height: 0;
  background: var(--bg-deep);
  border: 1px solid var(--border-soft);
  border-radius: 16px;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}
.cinema-frame video, .cinema-frame img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}
.toggle-pane { display: none !important; flex: 1; min-height: 0; }
.toggle-pane.active { display: flex !important; }
img.toggle-pane.active { display: block !important; }

.view-toggle { display: flex; gap: 6px; background: var(--bg-card); padding: 4px; border-radius: 10px; border: 1px solid var(--border-soft); }
.vt-btn {
  border: none; background: transparent; color: var(--slate);
  font-size: 12px; font-weight: 700; padding: 6px 12px; border-radius: 7px; cursor: pointer;
}
.vt-btn.active { background: var(--cobalt); color: var(--white); }

.stack-3 { gap: 14px; justify-content: space-between; }
.focus-card {
  flex: 1;
  display: flex;
  gap: 14px;
  align-items: flex-start;
  padding: 16px 18px;
}
.fc-icon {
  width: 42px; height: 42px; border-radius: 12px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-family: var(--font-mono); font-size: 13px; font-weight: 800; color: var(--white);
}
.fc-icon.cobalt { background: var(--cobalt); }
.fc-icon.vermilion { background: var(--vermilion); }
.fc-icon.emerald { background: #047857; }
.focus-card h3 { font-size: 16.5px; font-weight: 800; color: var(--white); }
.focus-card p { margin-top: 5px; font-size: 13.5px; line-height: 1.44; color: var(--slate); }

.stack-2 { gap: 14px; }
.compact-media-card {
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.card-mini-hdr {
  display: flex; align-items: center; gap: 8px;
  font-size: 11.5px; font-weight: 800; letter-spacing: 0.08em; color: var(--sky);
}
.compact-media-card img {
  width: 100%; height: 222px; object-fit: cover; border-radius: 10px;
  border: 1px solid rgba(148, 163, 184, 0.16);
}
.mini-stat-row {
  display: flex; justify-content: space-between;
  font-size: 12px; font-family: var(--font-mono); color: var(--slate);
  background: var(--bg-deep); padding: 7px 10px; border-radius: 8px;
}
.mini-stat-row strong { color: var(--emerald); }

.inv-card { flex: 1; display: flex; flex-direction: column; justify-content: center; }
.inv-card h3 { font-size: 17px; font-weight: 800; color: var(--white); margin-bottom: 10px; }
.tight-list { list-style: none; display: flex; flex-direction: column; gap: 9px; font-size: 13.8px; line-height: 1.4; color: var(--slate); }
.tight-list li { padding-left: 16px; position: relative; }
.tight-list li::before { content: "▸"; position: absolute; left: 0; color: var(--periwinkle); font-weight: 800; }
.tight-list strong { color: var(--white); }

/* SLIDE 7: 2x2 Contact Grid */
.contact-grid { gap: 16px; }
.mini-switch { display: flex; gap: 4px; }
.ms-btn {
  border: 1px solid rgba(148, 163, 184, 0.3); background: transparent; color: var(--slate);
  font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 6px; cursor: pointer;
}
.ms-btn.active { background: var(--cobalt); border-color: var(--cobalt); color: var(--white); }

/* SLIDE 8: Dual Assembly Cinema */
.dual-cinema {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
  flex: 1;
  min-height: 0;
}
.tall-vid { height: 100%; }
.inv-pill-bar {
  display: flex;
  gap: 10px;
  justify-content: space-between;
}
.inv-pill {
  flex: 1;
  background: rgba(16, 185, 129, 0.10);
  border: 1px solid rgba(52, 211, 153, 0.35);
  border-radius: 10px;
  padding: 9px 12px;
  font-size: 12.5px;
  font-weight: 700;
  color: var(--white);
  text-align: center;
  white-space: nowrap;
}
.inv-pill span { color: var(--emerald); margin-right: 4px; }

/* SLIDE 9: Stress Chart & KPIs */
.stack-stress { gap: 14px; justify-content: space-between; }
.chart-card { flex: 1; display: flex; flex-direction: column; justify-content: space-between; }
.chart-card h3 { font-size: 17px; font-weight: 800; color: var(--white); }
.bar-chart { display: flex; flex-direction: column; gap: 15px; margin: 14px 0; }
.bar-row { display: flex; flex-direction: column; gap: 6px; }
.bar-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.bar-lbl { font-size: 13.5px; color: var(--slate); }
.bar-lbl strong { color: var(--white); }
.bar-track {
  height: 14px;
  background: var(--bg-deep);
  border-radius: 99px;
  overflow: hidden;
  border: 1px solid rgba(148, 163, 184, 0.14);
}
.bar-fill { height: 100%; border-radius: 99px; }
.vermilion-fill { background: linear-gradient(90deg, #C2410C, #F97316); }
.orange-fill { background: linear-gradient(90deg, #D97706, #FBBF24); }
.cobalt-fill { background: linear-gradient(90deg, #1D4ED8, #3B82F6); }
.sky-fill { background: linear-gradient(90deg, #3B82F6, #839EEA); }
.bar-val {
  font-family: var(--font-mono); font-size: 13.5px; font-weight: 800; white-space: nowrap;
}
.vermilion-txt { color: #FB923C; }
.orange-txt { color: #FBBF24; }
.sky-txt { color: var(--sky); }
.emerald-txt { color: var(--emerald); }
.chart-foot { font-size: 12.5px; color: var(--muted); line-height: 1.4; }

.kpi-row-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.kpi-mini { padding: 14px 12px; text-align: center; }
.kpi-num { font-family: var(--font-mono); font-size: 25px; font-weight: 800; }
.kpi-num .unit { font-size: 13px; margin-left: 1px; }
.kpi-name { margin-top: 4px; font-size: 12.5px; font-weight: 800; color: var(--white); }
.kpi-cap { margin-top: 2px; font-size: 11px; color: var(--muted); }

/* SLIDE 10: 12-Check Audit Table */
.thumb-trio { display: flex; gap: 10px; }
.thumb-trio img {
  width: 88px; height: 64px; object-fit: cover; border-radius: 9px;
  border: 1px solid rgba(131, 158, 234, 0.4);
}
.matrix-2col {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 18px;
  flex: 1;
  min-height: 0;
  align-items: stretch;
}
.audit-tbl {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 14px;
  overflow: hidden;
  font-size: 13.5px;
}
.audit-tbl thead th {
  background: #0D1424;
  color: var(--periwinkle);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  text-align: left;
  padding: 11px 12px;
  border-bottom: 1px solid var(--border-grid);
}
.audit-tbl tbody td {
  padding: 10.5px 12px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.10);
  color: var(--slate);
}
.audit-tbl tbody tr:last-child td { border-bottom: none; }
.audit-tbl tbody tr:nth-child(even) { background: rgba(255, 255, 255, 0.02); }
.audit-tbl .cid { font-family: var(--font-mono); font-weight: 800; color: var(--sky); }
.audit-tbl tbody td:nth-child(2) { color: var(--white); font-weight: 700; }
.audit-tbl tbody td:nth-child(3) { font-family: var(--font-mono); font-size: 12px; }
.audit-tbl .row-hi { background: rgba(29, 78, 216, 0.16) !important; }
.pass-dot {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 800;
  color: var(--emerald);
  background: rgba(16, 185, 129, 0.15);
  border: 1px solid rgba(52, 211, 153, 0.45);
  padding: 2px 8px;
  border-radius: 99px;
}

.closing-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  background: var(--bg-card);
  border: 1px solid rgba(131, 158, 234, 0.35);
  border-radius: 14px;
  padding: 12px 18px;
}
.cmd-box { display: flex; align-items: center; gap: 12px; }
.cmd-lbl {
  font-size: 10.5px; font-weight: 800; letter-spacing: 0.1em;
  background: var(--cobalt); color: var(--white); padding: 4px 9px; border-radius: 6px;
}
.cmd-box code { font-family: var(--font-mono); font-size: 13.5px; color: var(--white); }
.takeaway-chips { display: flex; gap: 10px; }
.tk-chip {
  font-size: 12.5px; color: var(--slate);
  background: var(--bg-deep); border: 1px solid rgba(148, 163, 184, 0.2);
  padding: 6px 12px; border-radius: 99px;
}
.tk-chip strong { color: var(--orange); }
.handoff-bridge {
  display: flex;
  align-items: center;
  gap: 12px;
  background: linear-gradient(90deg, rgba(29, 78, 216, 0.24), rgba(194, 65, 12, 0.20));
  border: 1px solid rgba(131, 158, 234, 0.55);
  border-radius: 10px;
  padding: 7px 14px;
}
.ho-pill {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.07em;
  background: var(--vermilion);
  color: var(--white);
  padding: 4px 10px;
  border-radius: 99px;
  white-space: nowrap;
}
.ho-text {
  font-size: 13px;
  color: var(--slate);
  white-space: nowrap;
}
.ho-text strong { color: var(--white); }

/* Floating Minimal Presenter Controls & Overlays */
#progress-bar {
  position: fixed; bottom: 0; left: 0; height: 3px;
  background: linear-gradient(90deg, var(--cobalt), var(--orange));
  transition: width 260ms ease;
  z-index: 60;
}

#hud-controls {
  position: fixed; bottom: 8px; right: 452px;
  display: flex; gap: 5px; align-items: center;
  background: rgba(17, 24, 39, 0.88);
  backdrop-filter: blur(8px);
  border: 1px solid rgba(148, 163, 184, 0.24);
  border-radius: 99px;
  padding: 3px 9px;
  z-index: 70;
  opacity: 0.22;
  transition: opacity 200ms ease;
}
#hud-controls:hover, #hud-controls.pinned { opacity: 1; }
.hud-btn {
  border: none; background: transparent; color: var(--slate);
  font-family: var(--font-mono); font-size: 11.5px; font-weight: 700;
  padding: 4px 8px; border-radius: 6px; cursor: pointer;
}
.hud-btn:hover { background: rgba(131, 158, 234, 0.2); color: var(--white); }
.hud-btn.active { background: var(--cobalt); color: var(--white); }

#timer-pill {
  display: none;
  position: fixed; top: 14px; right: 18px;
  background: rgba(17, 24, 39, 0.92);
  border: 1px solid var(--periwinkle);
  border-radius: 10px;
  padding: 6px 12px;
  font-family: var(--font-mono);
  font-size: 14px;
  font-weight: 800;
  color: var(--white);
  z-index: 80;
  gap: 10px;
  align-items: center;
}
#timer-pill.show { display: flex; }
#timer-pill.warn { border-color: var(--orange); color: #FDBA74; }

#notes-drawer {
  display: none;
  position: fixed; bottom: 56px; left: 50%; transform: translateX(-50%);
  width: min(1020px, 92vw);
  max-height: 240px;
  overflow-y: auto;
  background: rgba(12, 18, 30, 0.96);
  border: 1px solid var(--periwinkle);
  border-radius: 14px;
  padding: 14px 20px;
  z-index: 80;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.72);
}
#notes-drawer.show { display: block; }
#notes-head { display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 800; color: var(--periwinkle); letter-spacing: 0.08em; margin-bottom: 8px; text-transform: uppercase; }
#notes-body { font-size: 14px; line-height: 1.54; color: var(--slate); white-space: pre-line; }
#notes-body strong { color: var(--white); }
#notes-body .ncue { color: #FDBA74; font-weight: 700; }
#notes-body .ntrans { color: var(--emerald); font-style: italic; }

.clickable { cursor: zoom-in; }
#lightbox {
  display: none; position: fixed; inset: 0;
  background: rgba(6, 10, 18, 0.92);
  z-index: 100; align-items: center; justify-content: center;
  padding: 32px; cursor: zoom-out;
}
#lightbox.show { display: flex; }
#lightbox img, #lightbox video {
  max-width: 94vw; max-height: 90vh; border-radius: 12px;
  border: 1px solid rgba(148, 163, 184, 0.35);
  box-shadow: 0 24px 80px rgba(0,0,0,0.8);
}

#overview-grid {
  display: none; position: fixed; inset: 0;
  background: rgba(8, 12, 22, 0.96);
  z-index: 95; padding: 36px; overflow: auto;
}
#overview-grid.show { display: block; }
.ov-title { font-size: 20px; font-weight: 800; margin-bottom: 18px; color: var(--white); display: flex; justify-content: space-between; }
.ov-cards { display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; }
.ov-card {
  background: var(--bg-card); border: 1px solid var(--border-soft);
  border-radius: 12px; padding: 14px; cursor: pointer;
}
.ov-card:hover, .ov-card.cur { border-color: var(--periwinkle); background: #222C42; }
.ov-num { font-family: var(--font-mono); font-size: 12px; color: var(--periwinkle); font-weight: 800; }
.ov-name { margin-top: 6px; font-size: 15px; font-weight: 800; color: var(--white); }
.ov-time { margin-top: 8px; font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); }

/* Mobile-only slide counter inside docked HUD (hidden on desktop) */
#hud-counter {
  display: none;
  font-family: var(--font-mono);
  font-size: 12px;
  font-weight: 800;
  color: var(--sky);
  padding: 0 6px;
  white-space: nowrap;
}

/* ============================================================================
   MOBILE & PORTRAIT RESPONSIVE LAYOUT (Vertical Mobile + Horizontal Mobile)
   Desktop 16:9 1440x810 studio projection stays 100% untouched above thresholds.
   ============================================================================ */
@media (max-width: 900px), (orientation: portrait) and (max-width: 1024px), (max-height: 540px) and (orientation: landscape) {
  html, body {
    overflow: hidden;
    background: var(--bg-canvas);
    touch-action: pan-y;
  }

  #viewport {
    width: 100vw;
    height: 100dvh;
    display: block;
    overflow: hidden;
  }

  #deck {
    width: 100% !important;
    height: 100dvh !important;
    transform: none !important;
    box-shadow: none;
    border: none;
  }

  .slide {
    position: absolute;
    inset: 0;
    height: 100dvh;
    overflow-y: auto;
    overflow-x: hidden;
    -webkit-overflow-scrolling: touch;
    padding-bottom: calc(64px + env(safe-area-inset-bottom, 0px));
  }

  /* Compact architectural top & bottom bars */
  .frame-top {
    height: auto;
    min-height: 44px;
    grid-template-columns: 1fr auto;
    padding: calc(6px + env(safe-area-inset-top, 0px)) 0 6px;
    font-size: 10px;
    letter-spacing: 0.11em;
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(17, 24, 39, 0.94);
    backdrop-filter: blur(8px);
  }
  .top-left {
    padding: 0 12px 0 16px;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .top-right {
    padding: 0 14px 0 10px;
    gap: 8px;
  }
  .top-right > span:last-child { display: none; }

  .frame-bot {
    height: auto;
    min-height: 38px;
    grid-template-columns: 1fr auto;
    font-size: 11px;
    margin-top: 8px;
  }
  .bot-left { padding: 8px 12px 8px 16px; white-space: normal; line-height: 1.35; }
  .bot-right { padding: 8px 14px; gap: 10px; }
  .template-dots i { width: 9px; height: 9px; }

  .slide-body {
    flex: none;
    padding: 16px 16px 12px;
    overflow: visible;
  }
  .std-body { gap: 14px; }

  .hdr-block h2 { font-size: 24px; line-height: 1.16; }
  .subtitle { font-size: 14px; margin-top: 5px; }
  .hdr-row-between { flex-direction: column; align-items: flex-start; gap: 10px; }

  /* Slide 1 Hero */
  .hero-grid {
    grid-template-columns: 1fr;
    gap: 18px;
    padding: 18px 16px 12px;
    align-items: start;
  }
  .accent-bar-row { gap: 6px; margin-bottom: 12px; }
  .pill { font-size: 10.5px; padding: 4px 9px; }
  .hero-title { font-size: 36px; line-height: 1.08; }
  .hero-sub { font-size: 15px; margin-top: 12px; line-height: 1.46; }
  .hero-kpi-strip { margin-top: 16px; gap: 8px; }
  .track-credits { margin-top: 12px; gap: 8px; }
  .track-badge { padding: 8px 10px; }
  .tr-kicker { font-size: 10px; }
  .tr-name { font-size: 13px; }
  .handoff-bridge { flex-direction: column; align-items: flex-start; gap: 6px; padding: 10px 12px; }
  .ho-text { white-space: normal; font-size: 12px; line-height: 1.35; }
  .mini-kpi { padding: 10px 10px; border-radius: 12px; }
  .mini-kpi-val { font-size: 20px; }
  .mini-kpi-val .unit { font-size: 12px; }
  .mini-kpi-lbl { font-size: 10.5px; line-height: 1.25; }
  .hero-media-col {
    grid-template-rows: auto auto;
    max-height: none;
    gap: 12px;
  }
  .hero-vid { height: auto; }
  .hero-vid .vid-wrap { aspect-ratio: 4 / 3; }

  /* Slide 2 & Slide 7 2x2 grids -> single column */
  .grid-2x2 {
    grid-template-columns: 1fr;
    grid-template-rows: auto;
    flex: none;
  }
  .gap-18, .contact-grid { gap: 12px; }
  .dark-card { padding: 14px; border-radius: 14px; }
  .law-top { gap: 10px; align-items: flex-start; }
  .num-badge { width: 32px; height: 32px; font-size: 14px; }
  .law-titles { flex-direction: column; align-items: flex-start; gap: 5px; }
  .law-titles h3 { font-size: 16.5px; }
  .law-visual-row { grid-template-columns: 1fr; gap: 10px; }
  .law-svg { height: auto; max-height: 132px; }
  .law-thumb { height: auto; aspect-ratio: 16 / 9; }
  .law-desc { font-size: 13.8px; }

  /* Slide 3 Pipeline -> vertical flow */
  .pipeline-wrap { flex: none; gap: 10px; }
  .pipe-row, .pipe-row-3 {
    grid-template-columns: 1fr;
    gap: 6px;
    flex: none;
  }
  .pipe-arrow {
    font-size: 18px;
    line-height: 1;
    transform: rotate(90deg);
    padding: 2px 0;
  }
  .pipe-node { height: auto; padding: 12px; }
  .pipe-vis { flex: 0 0 150px; height: 150px; }
  .pipe-turn-bar { margin: 4px 0; }
  .pipe-turn-bar::before { left: 8px; right: 8px; }
  .turn-badge { font-size: 9.5px; text-align: center; padding: 4px 10px; }

  /* Slide 4 Gallery -> vertical stack */
  .gallery-3 { grid-template-columns: 1fr; gap: 14px; flex: none; }
  .gal-vid { aspect-ratio: 4 / 3; flex: none; }
  .gal-info h3 { font-size: 18px; }

  /* Slides 5, 6, 9 Split layouts -> stacked cinema + cards */
  .split-65-35, .split-62-38 {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto;
    gap: 14px;
  }
  .stage-left, .stage-right { flex: none; min-width: 0; width: 100%; }
  .toggle-pane { width: 100%; max-width: 100%; flex-direction: column; }
  .cinema-frame { width: 100%; max-width: 100%; aspect-ratio: 16 / 9; flex: none; border-radius: 12px; }
  .cinema-frame.img-frame { aspect-ratio: auto; min-height: 220px; }
  .view-toggle { flex-wrap: wrap; width: 100%; }
  .vt-btn { flex: 1; font-size: 11px; padding: 7px 8px; text-align: center; }
  .stack-3, .stack-2, .stack-stress { gap: 10px; }
  .focus-card { padding: 13px 14px; gap: 12px; }
  .fc-icon { width: 36px; height: 36px; font-size: 11.5px; border-radius: 10px; }
  .focus-card h3 { font-size: 15px; }
  .focus-card p { font-size: 13px; }
  .compact-media-card img { height: auto; aspect-ratio: 16 / 9; }
  .mini-stat-row { font-size: 11px; flex-wrap: wrap; gap: 6px; }
  .tight-list { font-size: 13.5px; }

  /* Slide 7 Videos */
  .vid-hdr { height: auto; min-height: 36px; padding: 8px 10px; flex-wrap: wrap; justify-content: space-between; gap: 5px 8px; }
  .vid-hdr .vid-label { flex: 1 0 100%; order: 3; font-size: 12.5px; white-space: normal; line-height: 1.3; }
  .contact-grid .vid-wrap { aspect-ratio: 4 / 3; flex: none; }
  .contact-grid .vid-wrap.img-fit { aspect-ratio: 16 / 9; }

  /* Slide 8 Dual Assembly */
  .dual-cinema { grid-template-columns: 1fr; gap: 14px; flex: none; }
  .tall-vid { height: auto; }
  .tall-vid .vid-wrap { aspect-ratio: 4 / 3; flex: none; }
  .inv-pill-bar { flex-wrap: wrap; gap: 8px; }
  .inv-pill { flex: 1 1 46%; font-size: 11.5px; white-space: normal; padding: 8px 10px; }

  /* Slide 9 Stress KPIs */
  .kpi-row-3 { gap: 8px; }
  .kpi-mini { padding: 10px 8px; }
  .kpi-num { font-size: 20px; }
  .kpi-name { font-size: 11.5px; }
  .kpi-cap { font-size: 10px; }

  /* Slide 10 Audit Tables & Closing Bar */
  .thumb-trio img { width: 72px; height: 52px; }
  .matrix-2col { grid-template-columns: 1fr; gap: 12px; flex: none; }
  .audit-tbl { font-size: 12px; }
  .audit-tbl thead th { padding: 9px 8px; font-size: 10px; }
  .audit-tbl tbody td { padding: 8px 8px; }
  .audit-tbl tbody td:nth-child(3) { font-size: 11px; }
  .closing-bar { flex-direction: column; align-items: stretch; gap: 10px; padding: 12px 14px; }
  .cmd-box { flex-direction: column; align-items: flex-start; gap: 6px; }
  .cmd-box code { font-size: 11.5px; word-break: break-all; line-height: 1.4; }
  .takeaway-chips { flex-wrap: wrap; gap: 6px; }
  .tk-chip { font-size: 11.5px; padding: 5px 10px; }

  /* Docked Mobile Bottom Control Bar */
  #hud-controls {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    border-radius: 0;
    border-left: none;
    border-right: none;
    border-bottom: none;
    border-top: 1px solid var(--border-grid);
    background: rgba(11, 17, 30, 0.96);
    padding: 6px 10px calc(8px + env(safe-area-inset-bottom, 0px));
    justify-content: space-between;
    opacity: 1 !important;
    gap: 2px;
  }
  #hud-counter { display: inline-block; }
  .hud-btn {
    font-size: 12px;
    padding: 9px 10px;
    min-width: 38px;
    min-height: 38px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  #btn-fs { display: none; }

  #progress-bar { bottom: auto; top: 0; height: 3px; z-index: 90; }

  #timer-pill {
    top: auto;
    bottom: calc(60px + env(safe-area-inset-bottom, 0px));
    right: 12px;
    font-size: 12.5px;
    padding: 6px 10px;
  }

  #notes-drawer {
    width: calc(100vw - 20px);
    bottom: calc(60px + env(safe-area-inset-bottom, 0px));
    max-height: 46dvh;
    padding: 12px 14px;
  }
  #notes-head { flex-direction: column; gap: 3px; font-size: 10.5px; }
  #notes-body { font-size: 13px; line-height: 1.5; }

  #overview-grid { padding: 18px 14px 80px; }
  .ov-title { font-size: 16px; }
  .ov-cards { grid-template-columns: 1fr 1fr; gap: 10px; }
  .ov-card { padding: 11px; }
  .ov-name { font-size: 13.5px; }

  #lightbox { padding: 12px; }
}

/* ============================================================================
   HORIZONTAL MOBILE (Landscape phones: 667x375, 844x390, 932x430)
   2-column wide layout + slim top/bottom bars + Dynamic Island safe-area insets
   ============================================================================ */
@media (max-height: 540px) and (orientation: landscape) {
  .slide {
    padding-bottom: calc(48px + env(safe-area-inset-bottom, 0px));
  }

  .frame-top {
    min-height: 34px;
    padding: 4px env(safe-area-inset-right, 0px) 4px env(safe-area-inset-left, 0px);
    font-size: 9.5px;
  }
  .top-left { padding: 0 12px 0 18px; }
  .top-right { padding: 0 18px 0 10px; }
  .time-pill { padding: 2px 8px; font-size: 10px; }

  .slide-body {
    padding: 10px calc(18px + env(safe-area-inset-right, 0px)) 10px calc(18px + env(safe-area-inset-left, 0px));
  }
  .std-body { gap: 10px; }
  .hdr-block h2 { font-size: 20px; line-height: 1.15; }
  .subtitle { font-size: 12.5px; margin-top: 3px; }
  .hdr-row-between { flex-direction: row; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px 10px; }

  /* Slide 1 Hero: crisp side-by-side in landscape phone */
  .hero-grid {
    grid-template-columns: 1.05fr 0.95fr;
    gap: 16px;
    padding: 12px calc(18px + env(safe-area-inset-right, 0px)) 10px calc(18px + env(safe-area-inset-left, 0px));
    align-items: start;
  }
  .accent-bar-row { margin-bottom: 8px; gap: 5px; }
  .pill { font-size: 9.5px; padding: 3px 8px; }
  .hero-title { font-size: 28px; line-height: 1.08; }
  .hero-sub { font-size: 13px; margin-top: 8px; line-height: 1.38; }
  .hero-kpi-strip { margin-top: 12px; gap: 6px; }
  .mini-kpi { padding: 7px 8px; border-radius: 10px; }
  .mini-kpi-val { font-size: 16px; }
  .mini-kpi-lbl { font-size: 9.5px; }
  .hero-media-col { gap: 10px; }
  .hero-vid .vid-wrap { aspect-ratio: 16 / 10; max-height: 54dvh; }

  /* 2-column compact grids for wide horizontal mobile */
  .grid-2x2 { grid-template-columns: 1fr 1fr; gap: 10px; }
  .dark-card { padding: 11px 12px; border-radius: 12px; }
  .law-titles h3 { font-size: 14.5px; }
  .law-desc { font-size: 12.5px; line-height: 1.38; }
  .law-svg { max-height: 96px; }

  /* Slide 3 Pipeline: 2-col flow in landscape mobile */
  .pipe-row, .pipe-row-3 { grid-template-columns: 1fr 1fr; gap: 10px; }
  .pipe-arrow { display: none; }
  .pipe-vis { flex: 0 0 104px; height: 104px; }
  .pipe-title { font-size: 13.5px; }
  .pipe-desc { font-size: 11.5px; }

  /* Slide 4 Gallery: 3-col horizontal strip or 2-col clean grid */
  .gallery-3 { grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .gallery-card { padding: 10px; gap: 8px; }
  .gal-vid { aspect-ratio: 4 / 3; max-height: 44dvh; }
  .gal-info h3 { font-size: 14.5px; }
  .gal-sub { font-size: 11px; }
  .spec-grid { gap: 5px; margin-top: 6px; }
  .spec-grid > div { padding: 4px 6px; }
  .spec-grid span { font-size: 9px; }
  .spec-grid strong { font-size: 10.5px; }

  /* Slides 5, 6, 9: side-by-side cinema + cards so full video fits in 390px height */
  .split-65-35, .split-62-38 {
    grid-template-columns: 1.35fr 1fr;
    gap: 10px 14px;
    align-items: start;
  }
  .cinema-frame { aspect-ratio: 16 / 9; max-height: 62dvh; }
  .view-toggle { width: auto; max-width: 100%; flex-wrap: wrap; }
  .vt-btn { flex: 0 0 auto; font-size: 9.8px; padding: 4px 7px; }
  .focus-card { padding: 10px 11px; gap: 10px; }
  .fc-icon { width: 30px; height: 30px; font-size: 10.5px; }
  .focus-card h3 { font-size: 13.5px; }
  .focus-card p { font-size: 11.5px; line-height: 1.35; }
  .compact-media-card img { max-height: 36dvh; }
  .tight-list { font-size: 12px; gap: 6px; }

  /* Slide 7 & Slide 8: side-by-side live videos */
  .contact-grid .vid-wrap, .tall-vid .vid-wrap { aspect-ratio: 16 / 10; max-height: 52dvh; }
  .dual-cinema { grid-template-columns: 1fr 1fr; gap: 12px; }
  .inv-pill { flex: 1 1 auto; font-size: 10.5px; padding: 6px 8px; }

  /* Slide 9 Stress */
  .bar-chart { gap: 9px; margin: 8px 0; }
  .bar-lbl, .bar-val { font-size: 11.5px; }
  .bar-track { height: 10px; }
  .kpi-mini { padding: 7px 6px; }
  .kpi-num { font-size: 17px; }
  .kpi-name { font-size: 10.5px; }
  .kpi-cap { font-size: 9px; }

  /* Slide 10 Audit Table: 2-col side-by-side on wide landscape mobile */
  .matrix-2col { grid-template-columns: 1fr 1fr; gap: 10px; }
  .audit-tbl { font-size: 11px; }
  .audit-tbl thead th { padding: 6px 6px; font-size: 9.5px; }
  .audit-tbl tbody td { padding: 6px 6px; }
  .audit-tbl tbody td:nth-child(3) { font-size: 10px; }
  .closing-bar { flex-direction: row; align-items: center; padding: 8px 12px; }
  .cmd-box { flex-direction: row; align-items: center; }

  /* Ultra-slim docked bottom touch bar */
  #hud-controls {
    padding: 3px calc(12px + env(safe-area-inset-right, 0px)) calc(4px + env(safe-area-inset-bottom, 0px)) calc(12px + env(safe-area-inset-left, 0px));
    justify-content: center;
    gap: 8px;
  }
  .hud-btn { min-height: 34px; min-width: 34px; padding: 5px 10px; font-size: 11.5px; }
  #btn-fs { display: inline-flex; }

  #timer-pill { bottom: calc(46px + env(safe-area-inset-bottom, 0px)); right: calc(14px + env(safe-area-inset-right, 0px)); font-size: 11.5px; padding: 4px 9px; }
  #notes-drawer { bottom: calc(46px + env(safe-area-inset-bottom, 0px)); max-height: 52dvh; padding: 10px 14px; }
  #notes-body { font-size: 12.5px; line-height: 1.44; }
  .ov-cards { grid-template-columns: repeat(3, 1fr); gap: 8px; }
}

/* ============================================================================
   UNIVERSAL TOUCHSCREEN SUPPORT (Phones, Tablets, Surface, Touch Monitors)
   ============================================================================ */
.lb-close {
  position: fixed;
  top: calc(14px + env(safe-area-inset-top, 0px));
  right: calc(14px + env(safe-area-inset-right, 0px));
  background: rgba(17, 24, 39, 0.92);
  color: var(--white);
  border: 1px solid var(--periwinkle);
  border-radius: 99px;
  padding: 8px 14px;
  font-family: var(--font-mono);
  font-size: 12px;
  font-weight: 800;
  cursor: pointer;
  z-index: 110;
}

@media (pointer: coarse), (hover: none) {
  button, .pipe-node, .ov-card, .hud-btn, .vt-btn, .ms-btn {
    touch-action: manipulation;
    -webkit-tap-highlight-color: rgba(131, 158, 234, 0.25);
  }
  #hud-controls {
    opacity: 0.94;
  }
  .hud-btn {
    min-height: 36px;
    min-width: 36px;
  }
  .pipe-node:hover {
    transform: none;
  }
}
"""


JS_TEXT = r"""
(() => {
  const ASSETS = JSON.parse(document.getElementById("bundled-assets").textContent);
  const deck = document.getElementById("deck");
  const slides = Array.from(document.querySelectorAll(".slide"));
  const progressBar = document.getElementById("progress-bar");
  const notesDrawer = document.getElementById("notes-drawer");
  const notesHead = document.getElementById("notes-head");
  const notesBody = document.getElementById("notes-body");
  const timerPill = document.getElementById("timer-pill");
  const timerReadout = document.getElementById("timer-readout");
  const hudControls = document.getElementById("hud-controls");
  const lightbox = document.getElementById("lightbox");
  const overviewGrid = document.getElementById("overview-grid");

  // Decode base64 MP4s lazily into fast Blob URLs (cached per key)
  const blobUrlCache = {};
  function getVideoUrl(key) {
    if (blobUrlCache[key]) return blobUrlCache[key];
    const b64 = ASSETS.videos[key];
    if (!b64) return "";
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const blob = new Blob([bytes], { type: "video/mp4" });
    blobUrlCache[key] = URL.createObjectURL(blob);
    return blobUrlCache[key];
  }

  // Hydrate all bundled WebP images immediately
  document.querySelectorAll("img[data-img]").forEach((img) => {
    const k = img.getAttribute("data-img");
    if (ASSETS.images[k]) img.src = ASSETS.images[k];
  });

  function hydrateSlideVideos(slideEl) {
    slideEl.querySelectorAll("video[data-vid]").forEach((v) => {
      if (!v.dataset.loaded) {
        const k = v.getAttribute("data-vid");
        v.src = getVideoUrl(k);
        v.dataset.loaded = "1";
        v.load();
      }
    });
  }

  let current = 0;
  let videosPaused = false;

  function showSlide(idx) {
    const next = Math.max(0, Math.min(slides.length - 1, idx));
    // Pause videos on previous slide
    slides[current].querySelectorAll("video").forEach((v) => v.pause());
    slides[current].classList.remove("active");

    current = next;
    const s = slides[current];
    s.classList.add("active");
    hydrateSlideVideos(s);
    if (!videosPaused) {
      s.querySelectorAll("video").forEach((v) => {
        const startT = parseFloat(v.dataset.start || "0");
        const startPlay = () => {
          if (startT > 0 && v.currentTime < startT) {
            try { v.currentTime = startT; } catch (_) {}
          }
          const p = v.play();
          if (p && typeof p.catch === "function") p.catch(() => {});
        };
        if (v.readyState >= 1) {
          try { v.currentTime = startT; } catch (_) {}
          startPlay();
        } else {
          v.addEventListener("loadedmetadata", startPlay, { once: true });
          const p = v.play();
          if (p && typeof p.catch === "function") p.catch(() => {});
        }
      });
    }
    // Preload next slide's videos quietly
    if (current + 1 < slides.length) hydrateSlideVideos(slides[current + 1]);

    // Scroll active slide back to top in mobile mode
    s.scrollTop = 0;

    // Update progress bar, mobile counter & formatted speaker notes
    progressBar.style.width = `${((current + 1) / slides.length) * 100}%`;
    const hudCounter = document.getElementById("hud-counter");
    if (hudCounter) hudCounter.textContent = `${String(current + 1).padStart(2, "0")}/${slides.length}`;
    notesHead.innerHTML = `<span>Slide ${String(current + 1).padStart(2, "0")} · ${s.dataset.title}</span><span>Budget: ${s.dataset.sec}s · Cumulative ${s.dataset.cum} / 7:00</span>`;
    const rawNote = s.dataset.notes || "";
    notesBody.innerHTML = rawNote
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/^(Visual cue:[^\n]+)/gm, '<span class="ncue">$1</span>')
      .replace(/^(Transition:[^\n]+)/gm, '<span class="ntrans">$1</span>');
    window.location.hash = `slide-${current + 1}`;
  }

  // Responsive 16:9 desktop stage scaling vs. natural mobile (vertical + horizontal) flow
  function isMobileLayout() {
    const w = window.innerWidth, h = window.innerHeight;
    return w <= 900 || (w <= 1024 && h > w) || (h <= 540 && w > h);
  }
  function isTouchDevice() {
    return window.matchMedia("(pointer: coarse)").matches || (navigator.maxTouchPoints || 0) > 0;
  }
  function fitStage() {
    if (isMobileLayout()) {
      document.body.classList.add("mobile-mode");
      deck.style.transform = "none";
    } else {
      document.body.classList.remove("mobile-mode");
      const scale = Math.min(window.innerWidth / 1440, window.innerHeight / 810);
      deck.style.transform = `scale(${scale})`;
    }
  }
  window.addEventListener("resize", fitStage);
  window.addEventListener("orientationchange", () => setTimeout(fitStage, 60));
  fitStage();

  // Universal touchscreen swipe navigation (vertical mobile, horizontal mobile & touch tablets)
  let touchStartX = 0, touchStartY = 0, touchStartT = 0;
  let audioUnlocked = false;
  const viewportEl = document.getElementById("viewport");
  viewportEl.addEventListener("touchstart", (e) => {
    if (e.touches.length !== 1) return;
    touchStartX = e.touches[0].clientX;
    touchStartY = e.touches[0].clientY;
    touchStartT = Date.now();
    // Ensure muted inline videos start playing smoothly on iOS/Android first touch
    if (!audioUnlocked && !videosPaused) {
      audioUnlocked = true;
      slides[current].querySelectorAll("video").forEach((v) => v.play().catch(() => {}));
    }
  }, { passive: true });
  viewportEl.addEventListener("touchend", (e) => {
    if (e.changedTouches.length !== 1) return;
    if (lightbox.classList.contains("show") || overviewGrid.classList.contains("show")) return;
    const dx = e.changedTouches[0].clientX - touchStartX;
    const dy = e.changedTouches[0].clientY - touchStartY;
    const dt = Date.now() - touchStartT;
    if (dt < 750 && Math.abs(dx) > 52 && Math.abs(dx) > Math.abs(dy) * 1.4) {
      if (dx < 0) showSlide(current + 1);
      else showSlide(current - 1);
    }
  }, { passive: true });

  // Clickable pipeline stage jumps
  document.querySelectorAll(".pipe-node[data-jump]").forEach((node) => {
    node.addEventListener("click", () => showSlide(parseInt(node.dataset.jump, 10)));
  });

  // In-slide view toggles (Slide 5 & Slide 7)
  document.querySelectorAll("[data-toggle-group]").forEach((grp) => {
    const btns = grp.querySelectorAll("button[data-target]");
    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        btns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const targetId = btn.dataset.target;
        const parentSlide = btn.closest(".slide");
        btns.forEach((b) => {
          const pane = parentSlide.querySelector(`#${b.dataset.target}`);
          if (pane) pane.classList.toggle("active", b.dataset.target === targetId);
        });
      });
    });
  });

  // Lightbox zoom on clickable images & double-clicked (or touch-tapped) videos
  function closeLightbox() {
    lightbox.classList.remove("show");
    lightbox.innerHTML = "";
  }
  function openLightbox(el) {
    lightbox.innerHTML = "";
    const closeBtn = document.createElement("button");
    closeBtn.className = "lb-close";
    closeBtn.textContent = "✕ Close";
    closeBtn.addEventListener("click", (e) => { e.stopPropagation(); closeLightbox(); });
    lightbox.appendChild(closeBtn);
    if (el.tagName === "IMG") {
      const clone = document.createElement("img");
      clone.src = el.src;
      clone.addEventListener("click", (e) => e.stopPropagation());
      lightbox.appendChild(clone);
    } else if (el.tagName === "VIDEO") {
      const clone = document.createElement("video");
      clone.src = el.src;
      clone.controls = true;
      clone.autoplay = true;
      clone.loop = true;
      clone.muted = true;
      clone.playsInline = true;
      clone.addEventListener("click", (e) => e.stopPropagation());
      lightbox.appendChild(clone);
    }
    lightbox.classList.add("show");
  }
  document.querySelectorAll("img.clickable").forEach((img) => {
    img.addEventListener("click", (e) => { e.stopPropagation(); openLightbox(img); });
  });
  document.querySelectorAll("video[data-vid]").forEach((vid) => {
    vid.title = "Double-click (or tap on touchscreen) to inspect fullscreen";
    vid.addEventListener("dblclick", (e) => { e.stopPropagation(); openLightbox(vid); });
    vid.addEventListener("click", (e) => {
      if (isMobileLayout() || isTouchDevice()) { e.stopPropagation(); openLightbox(vid); }
    });
  });
  lightbox.addEventListener("click", closeLightbox);

  // 7:00 Presenter Countdown Timer
  let timerRunning = false;
  let timerInterval = null;
  let remainingSec = 420;
  function renderTimer() {
    const neg = remainingSec < 0;
    const abs = Math.abs(remainingSec);
    const m = Math.floor(abs / 60);
    const s = abs % 60;
    timerReadout.textContent = `${neg ? "-" : ""}${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
    timerPill.classList.toggle("warn", remainingSec <= 45);
  }
  function toggleTimer() {
    timerPill.classList.toggle("show");
    if (timerPill.classList.contains("show") && !timerRunning) {
      timerRunning = true;
      timerInterval = setInterval(() => { remainingSec -= 1; renderTimer(); }, 1000);
    } else if (!timerPill.classList.contains("show") && timerRunning) {
      timerRunning = false;
      clearInterval(timerInterval);
    }
    renderTimer();
  }
  document.getElementById("timer-reset").addEventListener("click", (e) => {
    e.stopPropagation();
    remainingSec = 420;
    renderTimer();
  });

  // Overview grid
  const ovCards = document.getElementById("ov-cards");
  slides.forEach((s, i) => {
    const c = document.createElement("div");
    c.className = "ov-card";
    c.innerHTML = `<div class="ov-num">SLIDE ${String(i + 1).padStart(2, "0")}</div><div class="ov-name">${s.dataset.title}</div><div class="ov-time">${s.dataset.sec}s · cum ${s.dataset.cum}</div>`;
    c.addEventListener("click", () => {
      overviewGrid.classList.remove("show");
      showSlide(i);
    });
    ovCards.appendChild(c);
  });
  function toggleOverview() {
    overviewGrid.classList.toggle("show");
    Array.from(ovCards.children).forEach((el, i) => el.classList.toggle("cur", i === current));
  }

  // HUD Button Wiring
  document.getElementById("btn-prev").addEventListener("click", () => showSlide(current - 1));
  document.getElementById("btn-next").addEventListener("click", () => showSlide(current + 1));
  document.getElementById("btn-play").addEventListener("click", (e) => {
    videosPaused = !videosPaused;
    e.target.textContent = videosPaused ? "▶" : "⏸";
    slides[current].querySelectorAll("video").forEach((v) => videosPaused ? v.pause() : v.play().catch(() => {}));
  });
  document.getElementById("btn-notes").addEventListener("click", (e) => {
    notesDrawer.classList.toggle("show");
    e.target.classList.toggle("active", notesDrawer.classList.contains("show"));
    hudControls.classList.toggle("pinned", notesDrawer.classList.contains("show"));
  });
  document.getElementById("btn-timer").addEventListener("click", (e) => {
    toggleTimer();
    e.target.classList.toggle("active", timerPill.classList.contains("show"));
  });
  document.getElementById("btn-grid").addEventListener("click", toggleOverview);
  document.getElementById("btn-fs").addEventListener("click", () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
    else document.exitFullscreen().catch(() => {});
  });

  // Keyboard Navigation
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      lightbox.classList.remove("show"); lightbox.innerHTML = "";
      overviewGrid.classList.remove("show");
      notesDrawer.classList.remove("show");
      return;
    }
    if (overviewGrid.classList.contains("show")) return;
    if (["ArrowRight", " ", "PageDown"].includes(e.key)) { e.preventDefault(); showSlide(current + 1); }
    else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); showSlide(current - 1); }
    else if (e.key === "Home") showSlide(0);
    else if (e.key === "End") showSlide(slides.length - 1);
    else if (e.key.toLowerCase() === "n") document.getElementById("btn-notes").click();
    else if (e.key.toLowerCase() === "t") document.getElementById("btn-timer").click();
    else if (e.key.toLowerCase() === "g") toggleOverview();
    else if (e.key.toLowerCase() === "p") document.getElementById("btn-play").click();
    else if (e.key.toLowerCase() === "f") document.getElementById("btn-fs").click();
  });

  // Support deep link hash (#slide-5)
  const m = window.location.hash.match(/^#slide-(\d+)$/);
  const startIdx = m ? Math.max(0, Math.min(slides.length - 1, parseInt(m[1], 10) - 1)) : 0;
  showSlide(startIdx);
})();
"""


def build_html():
    assets = collect_assets()
    assets_json = json.dumps(assets, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>Physical Realizability of Pop-Up Cards — popup_engine (7-Min Deck)</title>
  <style>{CSS_TEXT}</style>
</head>
<body>
  <div id="viewport">
    <main id="deck">
{SLIDES_HTML}
    </main>
  </div>

  <div id="progress-bar"></div>

  <div id="timer-pill">
    <span>7:00 TALK</span>
    <span id="timer-readout">07:00</span>
    <button id="timer-reset" class="hud-btn" title="Reset 7:00">↺</button>
  </div>

  <div id="notes-drawer">
    <div id="notes-head"></div>
    <div id="notes-body"></div>
  </div>

  <div id="hud-controls">
    <button class="hud-btn" id="btn-prev" title="Previous (←)">←</button>
    <span id="hud-counter">01/10</span>
    <button class="hud-btn" id="btn-next" title="Next (→ / Space)">→</button>
    <button class="hud-btn" id="btn-play" title="Play/Pause videos (P)">⏸</button>
    <button class="hud-btn" id="btn-notes" title="Speaker Notes & Pacing (N)">Notes</button>
    <button class="hud-btn" id="btn-timer" title="7:00 Countdown Timer (T)">7:00</button>
    <button class="hud-btn" id="btn-grid" title="Slide Overview (G)">Grid</button>
    <button class="hud-btn" id="btn-fs" title="Fullscreen (F)">⛶</button>
  </div>

  <div id="lightbox"></div>

  <div id="overview-grid">
    <div class="ov-title">
      <span>Slide Navigator · 7:00 Total Pacing Budget</span>
      <button class="hud-btn" onclick="document.getElementById('overview-grid').classList.remove('show')">ESC ✕</button>
    </div>
    <div class="ov-cards" id="ov-cards"></div>
  </div>

  <script id="bundled-assets" type="application/json">{assets_json}</script>
  <script>{JS_TEXT}</script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    sz_mb = OUT_HTML.stat().st_size / (1024 * 1024)
    print(f"Built self-contained HTML presentation: {OUT_HTML} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    build_html()
