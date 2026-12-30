# Labeling Guideline: Pressurized Containers & Gas Cylinders

**Task:** 2D Object Detection (YOLO format)  
**Target Class:** `0: pressurized_cylinder`

---

## 1. Objective
Produce consistent, high-precision bounding box annotations for pressurized gas cylinders and containers in cluttered waste and industrial scenes. Because missed pressurized vessels entering an incinerator create severe safety hazards (rupture/explosion), annotation rules prioritize **consistency** and a **safety-first tie-breaker** on genuinely ambiguous pressurized containers.

---

## 2. Class Definition & Scope

### Label (`0: pressurized_cylinder`)
Include any **intact or potentially pressurized** metal/composite gas vessel:
- **Domestic LPG / propane / butane tanks** (standard cooking, heating, forklift tanks).
- **Industrial & breathing-air high-pressure gas cylinders** (oxygen, acetylene, argon, CO₂, nitrogen, helium, welding, and scuba/diving tanks).
- **Portable camping / torch gas canisters** (pressurized metal butane/propane cartridges).
- **Pressurized fire extinguishers** (stored-pressure steel/aluminum canisters — explicitly **included** in `pressurized_cylinder` due to identical thermal rupture hazard in an incinerator).
- **Weathered or damaged units:** Rusted, dirty, dented, faded, or partially scorched cylinders that still appear structurally intact.

### Do NOT Label (Ignore)
- **Non-pressurized cylindrical/rounded lookalikes:** 55-gallon oil drums/barrels, paint buckets, metal/PVC pipes, ductwork, fire hydrants, clay/ceramic pots, beverage/food tin cans, plastic or glass bottles.
- **Aerosol cans** (e.g., spray paint, deodorant, lubricant, household thin-walled spray cans): Explicitly **ignored** in this dataset. Reserved strictly for a **future separate class** (e.g., `aerosol_can`) so low-volume consumer aerosols are not conflated with industrial/LPG pressure vessels and fire extinguishers.
- **Bulky metal parts** (e.g., crushed car frames, steel beams, heavy scrap machinery): Explicitly **ignored** in this single-class prototype and reserved for a **future separate class** (e.g., `bulky_metal_part`).
- **Unmistakably open or crushed shells:** Completely flattened, cut-in-half, or open-ended scrap tanks that clearly cannot hold pressure.
- **Non-physical depictions:** Cylinders shown on warning signs, posters, truck decals, or reflections.

---

## 3. Bounding Box Standards
- **Format:** Standard YOLO `.txt` per image: `<class_id> <x_center> <y_center> <width> <height>` normalized to `[0.0, 1.0]`.
- **Tight Visible Extent:** Draw the tightest axis-aligned rectangle around the **visible** silhouette of the cylinder.
- **Include Valve, Collar & Handle:** Always include the valve, neck ring, protective shroud, or extinguisher lever/nozzle inside the box. The shoulder-and-valve geometry is a primary visual cue separating cylinders from pipes and drums.
- **One Box per Instance:** In racks, cages, or scrap piles, label every visible cylinder individually. Never draw a single group box around multiple cylinders.
- **Negative Control Images:** Every verified image containing zero valid cylinders **must** have an empty `.txt` file (`0` bytes). Never omit the `.txt` file — missing files are treated as pipeline errors.

---

## 4. Edge-Case Rules

| Edge Case | Rule |
| :--- | :--- |
| **Partial Occlusion** | Label if **≥ 20–25%** of the cylinder is visible *or* if distinctive features (valve, dome shoulder, collar) make it unmistakably a pressurized cylinder. Box only the visible region. If a narrow occluder (bar, wire, strap) splits one cylinder visually, draw one tight box spanning its visible pieces. |
| **Image-Border Truncation** | Label cut-off cylinders that remain clearly identifiable; clip box edges strictly to `[0.0, 1.0]`. Do **not** extrapolate outside the frame. |
| **Distant / Tiny / Blurry** | Skip objects smaller than **~16×16 px** or too motion-blurred/low-resolution to confirm without guessing. |
| **Status Uncertainty (Empty vs. Full)** | Assume **pressurized**. Empty-looking intact cylinders often retain residual gas and pose an explosion risk. |
| **Borderline Safety Tie-Breaker** | If a metal container in a waste pile is genuinely ambiguous between an intact cylinder and an open/depressurized shell, **label it** and note the filename in `metadata.csv` for QA review. |

---

## 5. Post-Pilot QA Refinements
During visual QA of the 29-image prototype dataset, three concrete edge-case conventions were standardized to keep annotator decisions consistent:
1. **Heavily Occluded Back-Row Cylinders (`cyl_010`):** In dense chained racks, only label cylinders meeting the ≥ 20–25% visible body rule. Skip back-row cylinders where only a small valve cap peeks out behind foreground bottles.
2. **Integrated Wheeled Fire-Extinguisher Assemblies (`cyl_019`):** Cart-mounted cartridge-operated fire extinguishers (main pressurized tank + permanently strapped side propellant cartridge) are boxed as a **single pressurized extinguisher assembly** rather than split into overlapping nested boxes.
3. **Sub-Threshold Borderline Cylinders (`cyl_004`):** In cluttered scrap yards, partially occluded horizontal cylinders sitting right on the ~16 px height floor (e.g., 45×16 px under a metal frame) are still labeled when unambiguously identifiable, following the safety-first tie-breaker; `validate_dataset.py` flags these as QA review warnings rather than hard errors.

---

## 6. Self-QA Checklist 
1. Every positive and negative image has a matching `.txt` file (`0` bytes for negatives).
2. All visible cylinders in cluttered backgrounds/corners were checked (no missed background instances).
3. Boxes tightly hug visible contours, include valves/collars, and contain no duplicate double-click boxes.
4. Automated `validate_dataset.py` passes with zero hard errors and all warnings reviewed.
