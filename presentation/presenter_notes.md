# Presenter's Notes — *Physical Realizability of Pop-Up Cards (Track 1 · 180° Cards)*
**Course:** Advanced DSA · Final Project (Track 1: Huỳnh Trần Khanh → Track 2: Lê Thị Thúy Nga)  
**Target Duration:** 7:00 (420 seconds · ~950–1,000 spoken words at a calm ~140 WPM)  
**Deck:** `presentation/physical_realizability_popup_cards.html`  
**Keyboard / Touch Controls:** `→` / `Space` / Swipe Left Next · `←` / Swipe Right Previous · `N` In-Deck Notes · `T` Live 7:00 Countdown Timer · `P` Pause/Play Videos · `G` Slide Grid · `F` Fullscreen · Double-click (or tap on touchscreen) any video/image to zoom.

---

## Slide 01 · Title Hero (`0:00 – 0:30` · 30s)
**Visual cue:** Let both looping videos run as you speak—gesture to the *Third Temple* (top-right), the *Smooth Round Cake* (bottom-right), and the Track 1 / Track 2 split.

> "Welcome to our Advanced DSA Final Project on the **Physical Realizability of Pop-Up Cards**. Our project has two complementary tracks: in **Track 1**, I'll focus on **180° pop-up cards**—showing how `popup_engine` takes declarative specs to 2-sided printable A4 PDFs, extracts the *actual* 300-DPI PDF pixels back into **MuJoCo 4.0**, and proves **glue-free, zero-bend, zero-penetration** realizability across both rigid sliceforms and smooth elastic curved cylinders. Right after me, **Nga** will take **Track 2** past 180° all the way to **360° cards**."

**Transition:** *"First, why do digital pop-ups fail so often in real paper?"*

---

## Slide 02 · The Realizability Gap (`0:30 – 1:05` · 35s)
**Visual cue:** Sweep clockwise across the 4 numbered cards.

> "Four silent failure modes create a reality gap between graphics and cardstock:
> 1. **Virtual cheats:** Simulators often weld parts with magic `<connect>` pins or force wall angles with virtual gears. We ban both—every joint must hold purely by **6-DOF solid contact friction**.
> 2. **Bend-to-fit cheating:** Many designs assume you can flex uncreased paper tabs through narrow slots. We enforce strict **zero-bend insertion**—slots clear full tab spans, and rigid folding is allowed *only* on declared crease lines.
> 3. **Solid-through-solid assembly:** Even if the final shape works, can human hands assemble it without passing paper through paper? We verify the full assembly path at **≤0.12 mm anti-tunneling substeps**.
> 4. **CAD-to-print drift:** Simulating idealized CAD hides PDF export bugs. So we close the loop and simulate directly from the **actual 300-DPI printable PDF**."

**Transition:** *"Here is how all four laws fit into a single automated pipeline."*

---

## Slide 03 · One Uniform 7-Stage Pipeline (`1:05 – 1:50` · 45s)
**Visual cue:** Trace the flow across the top row (`01 → 04`), pause on the orange highlighted **Stage 03 (`pdf_extractor.py`)**, then trace the bottom row (`05 → 07`).

> "Everything runs from one card-agnostic engine with **zero card-specific hardcoding** inside `popup_engine/`.
> - **Stage 1 (`schema.py`)** compiles any card plugin into our common interchange format, `popup_card.v2`—encoding exact cut polygons, permitted fold lines, joinery, and step-by-step assembly witnesses.
> - **Stage 2 (`cutout_pipeline.py`)** generates 1:1 duplex ISO A4 print kits with 305-DPI artwork and `+1.6 mm` mirrored back bleed.
> - **Stage 3 (`pdf_extractor.py`)** is the closed-loop anchor: it rasterizes that *actual* PDF at 300 DPI and feeds extracted solid masks and double-sided textures into every downstream physics stage:
> - **Stage 4** runs zero-gear 360° folding and A5 envelope X-rays; **Stage 5** runs isolated 6-DOF contact tests A through H; **Stage 6** replays full-card non-penetration assembly; and **Stage 7** stress-tests heavy 400 gsm cardstock and executes our 12-check realizability gate."

**Transition:** *"Let's see the two distinct physical mechanisms unified by this one engine."*

---

## Slide 04 · Two Physical Mechanisms, Three Verified Cards (`1:50 – 2:35` · 45s)
**Visual cue:** Point left-to-right across the three live looping cards.

> "To prove the engine genuinely generalizes, we validate three complete cards spanning two very different paper physics classes—all passing **12 out of 12** checks:
> - On the left, **The Third Temple**: a flagship `5×4` **diagonal-spine rigid sliceform** with 9 interlocking slices, 19 half-slots, cut interior archways, and 4 bayonet hooks, folding inside `140.0 mm` across 5 duplex A4 sheets.
> - In the center, a **`3×3` Square Birthday Cake** with a crossed 3D pop-up candle using the exact same rigid mechanism.
> - On the right, a **Smooth 360° Round Birthday Cake**—an entirely different mechanism, `deformable_cylinders_180`. Here three concentric developable `K=0` cardstock bands flex smoothly in **MuJoCo 4.0 `<flexcomp>` elastic shells** around nested valley-creased circular discs and a notched spine core."

**Transition:** *"Now let's zoom into the four core verification stages, starting with our closed-loop PDF extractor."*

---

## Slide 05 · Closed-Loop 300-DPI PDF → MuJoCo Physics (`2:35 – 3:25` · 50s)
**Visual cue:** Watch the live scanner sweep across `U1_sanctuary` on the left. *(Optional: click "Temple A4 Kit (10p)" for 3 seconds if audience wants to see the full 2-sided sheets.)*

> "Why simulate the printed PDF instead of CAD polygons? Because a 1-millimeter slot shift, an accidentally blocked archway, or misaligned duplex back artwork will ruin a physical print while passing a CAD-only check.
>
> Look at the live extraction on the left running on our actual 10-page *Third Temple* print kit:
> - First, `pdf_extractor.py` rasterizes every page at **300 DPI** via `pdftoppm`, checking uniform Portrait A4 layout, corner registration crosshairs, and **99.3% to 100%** duplex back-side ink coverage.
> - Second, a tight L1 color classifier separates cut lines, lock slots, and half-slots cleanly from the surrounding illustration.
> - Third, watertight exterior flood-fill recovers both the silhouette and real interior archways.
> - Finally, `mask_to_merged_boxes_mm()` decomposes that pixel mask into **147 real MuJoCo solid collision boxes** and double-sided textures—so any defect in the printable PDF immediately breaks physics."

**Transition:** *"Once those real PDF parts enter MuJoCo, we first verify zero-gear folding and envelope containment."*

---

## Slide 06 · Monotonic 180° → 0° Folding Inside ISO A5 (`3:25 – 4:10` · 45s)
**Visual cue:** Point to the synchronized 3D Temple closing on the left and the glowing gold A5 envelope box on the right; briefly gesture to the round cake `<flexcomp>` strip on the top-right.

> "Here is the live zero-gear fold sweep of *The Third Temple* synced frame-for-frame with a 2D X-ray projection of all nine slice bounding boxes.
>
> Notice two things:
> - First, **zero virtual gears** exist anywhere in the MJCF `<equality>` block. The sliceform's diagonal-spine kinematics satisfy exact rigid isometry to machine precision (`1.7×10⁻¹⁶`), sweeping monotonically from `180°` down to `0.2°` with zero toggle and `0.045 mm` max constraint error.
> - Second, as the slices shear flat, all nine projections stay strictly inside the gold **`148.5 × 210 mm` ISO A5 folded cover**—peaking at `140.0 mm` with an `8.5 mm` safety margin.
> - And on the right, the round cake's three developable `<flexcomp>` shells fold down inside `74.3 mm` with **0.00 mm** inter-layer overlap and positive `+0.70 mm` cover clearance."

**Transition:** *"Folding kinematically is necessary—but will glue-free paper locks actually hold under real forces?"*

---

## Slide 07 · Every Glue-Free Joint Holds Purely by 6-DOF Contact (`4:10 – 5:00` · 50s)
**Visual cue:** Point to each of the 4 live quadrants in sequence (TL → TR → BL → BR).

> "To prove glue-free joinery without cheating, `contact_physics.py` strips out *all* `<connect>` pins and tests every joint type under real 6-DOF rigid-body contact and friction—**Tests A through H**:
> - **Top-left (Tests C & D):** A `2×2` sliceform folds from `90°` down to `35.2°` and lifts back up to `86.2°` driven *purely* by 3D half-slot wall contacts—reaching up to **13 simultaneous contacts**.
> - **Top-right (Tests A, B & G):** Our zero-bend **Bayonet L-Hook** drops straight through its slot with zero contacts, slides `5 mm`, folds flat underneath, and resists a `0.50 N` upward pull-out with just **`0.123 mm`** displacement—plus 4-way shear loads.
> - **Bottom-left (Tests E, F & H):** For the round cake, the whole circular disc drops into open rim chutes and **twist-locks `+16°`** with zero contacts, while the notched central spine core holds `±3.50 N` within `±0.325 mm`."

**Transition:** *"Individual joints hold—now the hardest test: can the entire card be assembled from flat cutouts without paper ever passing through paper?"*

---

## Slide 08 · Zero Solid-Through-Solid Full-Card Assembly (`5:00 – 5:50` · 50s)
**Visual cue:** Let both full-card assembly videos play side-by-side (`Third Temple` left, `Smooth Round Cake` right) and highlight the 5 green invariant pills at the bottom.

> "This is **Test I / `CHECK_12`**, executed live right inside `validator.py` using the extracted 2-sided PDF collision bodies.
>
> We replay the entire human assembly trajectory at dense anti-tunneling resolution—**no more than `0.12 mm` translation or `0.5°` rotation per substep**, strictly smaller than half the paper thickness.
> - On the left, *The Third Temple* completes in **5,205 substeps**: base anchor slices drop and fold their feet `90°` underneath, the pre-slotted upper frame lowers cleanly onto the base, and outer cover Sheet 2 locks onto Sheet 1's four dual-fold perimeter tabs—with **zero solid contacts and `0.0000 mm` penetration**.
> - On the right, the *Smooth Round Cake* takes **4,627 substeps**: flat printed bands curl into drums, circular tops twist-lock into rim chutes, and the notched flame core drops cleanly through all three tiers—again with **zero solid contacts**.
>
> Every single step enforces `C⁰` continuity, causal free-space entry, permitted fold creases only, and 100% mechanical graph connectivity."

**Transition:** *"Finally, what happens when a real maker prints on thick cover cardstock and opens the card repeatedly?"*

---

## Slide 09 · 5-Cycle Heavy Cardstock Stress & Weakpoints (`5:50 – 6:30` · 40s)
**Visual cue:** Point to the live `<flexcomp>` cycling video & sweeping waveforms on the left, then the weakpoint bar chart & KPI cards on the right.

> "Crafters often print pop-up cards on heavy **0.55 mm / 400 gsm cover stock**—nearly **4× higher bending rigidity** (`t³`) and `2.4×` stiffer creases.
>
> `stress_test.py` runs **5 continuous fold-and-expand cycles** in MuJoCo 4.0 to surface structural weakpoints quantitatively. On the left you see live telemetry from the round cake: peak force spikes right around `12°` closed at the **Central Spine Core `P0→D1` notch (`2.90 N`)**—about `9×` higher than the orthogonal sliceform half-slots (`0.18–0.32 N`). That immediately tells an engineer exactly where cardstock fiber strength matters most.
>
> Across all 5 heavy-stock cycles, peak elastic shell strain stays below **`1.99%`**, inter-layer overlap remains **`0.00 mm`**, and Cycle-5 open height drift is just **`+0.02 mm`** on the round cake."

**Transition:** *"Let's wrap up with the full verification scoreboard."*

---

## Slide 10 · Track 1 Gate & Seamless Handoff to Track 2 (`6:30 – 7:00` · 30s)
**Visual cue:** Gesture briefly over the 12-check table, point to the reproducible CLI command, and finish cleanly on the **NEXT · TRACK 2 (360° CARDS) →** bridge banner (switch browser tab to Track 2's dark Slide 1 right on the final sentence!).

> "Everything in **Track 1** compiles into one deterministic **12-check physical realizability gate**—spanning zero-glue joinery, cut and fold manufacturability, rigid and `K=0` elastic isometry, zero virtual gears, A5 envelope containment, 6-DOF contacts, and live PDF-driven `CHECK_12` non-penetration assembly.
>
> All three **180° cards** pass **12 out of 12** from one reproducible command—proving that when you simulate the actual printed PDF with real contacts and anti-tunneling witnesses, what passes in physics folds cleanly in paper.
>
> **Handoff to Track 2:** *So far, every card we've verified opens from 0° to 180°. Now I'll hand over to Nga for Track 2: what if we don't stop at 180°—and try to fold the card all the way around to 360°?*"

---

## Quick Q&A Cheat Sheet (Anticipated Questions)
- **Q: How long does the full build & verification take?**  
  A: One CLI command (`popup_cli.py build --all`) compiles manifests, artwork, duplex PDFs, 300-DPI PDF extraction, MuJoCo 360° renders, 6-DOF contact tests, full-card assembly videos, 5-cycle thick-paper stress tests, and all 12 checks automatically.
- **Q: Why does `CHECK_12` distinguish *folding* from *bending*?**  
  A: Creased cardstock folds cleanly like a rigid hinge along a scored fold line; *uncreased* cardstock cannot be forced through a narrower slot without creasing, buckling, or tearing. `assembly_verifier.py` maintains an explicit allowlist of declared fold lines and rejects any motion requiring uncreased bending (`allow_bending_to_fit = False`).
- **Q: Why use `<flexcomp>` for the round cake instead of hinged facets?**  
  A: Smooth circular drums are developable (`K=0`) continuous shells whose curvature changes smoothly between a round cylinder (`180°`) and a flat folded strip (`0°`). MuJoCo 4.0 `<flexcomp>` captures real membrane strain (`≤1.99%`), bending stiffness (`t³`), and self/cover clearances directly.
- **Q: How is the outer cover (Sheet 2) attached without glue?**  
  A: Sheet 1 carries 4 dual-hinged perimeter Bayonet L-Hook tabs that fold `90°` down, drop straight through Sheet 2's border slots, slide `+4 mm`, and fold `90°` flat underneath—verified mechanically in `CHECK_12` (`11/11` connected).
