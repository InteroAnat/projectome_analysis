> **Agent Codex | 2026-11-17T21:20:04+08:00 (Asia/Shanghai).** VisPa and ReMAP software milestones are consolidated in the [VisPa project note](https://github.com/bylaikaby/VisPa/blob/main/docs/project_note.md). This journal continues to hold the Projectome research record and historical software entries.

## 2026-12-04 | Legacy VisualToolkit archive

- work_agent: Codex. recorded_at: 2026-12-04T17:32:40+08:00 (Asia/Shanghai). event_at: 2026-12-04T17:18:56+08:00 (archive verification).
- Archived 550 historical VisualToolkit files with their original run layout, documentation, tables and QC figures. The legacy output directory remains available for new runs. Verified the original and archived inventories and rechecked hashes for 17 records and cited figures. The detailed path and integrity records are retained in the laboratory archive.

## 2026-10-15 | Agent Cursor | Progress workbook embeds multi-level projection strength

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

`project_overview_plot` now attaches legacy L3/L6 `Projection_Strength_*` sheets (from [multi_monkey_INS_combined.xlsx](../group_analysis/combined/multi_monkey_INS_combined.xlsx), 306/462 Selected neurons) and the long `ARM_regional_measures` sheet (L1–L6 from [per_neuron_regional_measures.csv](../notes/region_analysis_review_20261009/hierarchy_tables_20261009/combined_arm_projection_tables_462/per_neuron_regional_measures.csv), 429 neurons with sparse rows; 33 endpoint-ineligible omissions). Code: [projection_strength.py](../group_analysis/project_overview/projection_strength.py). Full matrices remain in [arm_projection_hierarchy_tables.xlsx](../notes/region_analysis_review_20261009/hierarchy_tables_20261009/combined_arm_projection_tables_462/arm_projection_hierarchy_tables.xlsx). [data_progress_table.xlsx](../group_analysis/data_progress/data_progress_table.xlsx) and [provenance.json](../group_analysis/data_progress/provenance.json) refreshed; figure layout widened in [plot.py](../group_analysis/project_overview/plot.py). Branch: `codex/insula-pipeline-evolution-20261008`.

## 2026-10-15 | Agent Cursor | Codex finishing 252385 5 µm aligned copy; scratch scripts removed

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Codex is finishing the 252385 5 µm aligned copy with [tools/align_252385_section_block.py](../tools/align_252385_section_block.py) `--complete --workers 16` (shift left 653, down 782 from section 12527). PID 57352 was still that command after the cleanup and was left running. Originals in `resample_5um` were not overwritten. The 100 µm CH00DS volume was measured and has no block shift at planes 418–420. The aligned copy is still being written.

Agent scratch scripts removed: `notes/slice_shift_252385_20261015/render_seam.py`, `render_neuron_widefield.py`, `check_seam.ijm`, `check_three.ijm`, and `tools/align_252385_native_cubes.py`. `_check_12526_12527_overlay.py` and `_residual_12526_12527.py` were already absent. PNG/JSON evidence and `shift_record.json` were left in place.

## 2026-10-15 | Agent Cursor | 252385 5 µm copy is 653/782 and still short of section 20788

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

The 100 µm CH00DS volume stays unshifted. Planes j=419 and j=420 already match j=418 at (0, 0), r≈0.70. The 33/39 px and 260/301 px candidates stay rejected. No new NRRD and no new NIfTI were written.

The 5 µm script [tools/align_252385_section_block.py](../tools/align_252385_section_block.py) has `LOW_LEFT=653` and `LOW_DOWN=782` (`round(5021×0.65/5)`, `round(6017×0.65/5)`). The plain range path raises if those two numbers change. Originals in `X:\fMOST\5micron_datasets\252385-CH1_resample\resample_5um` were left in place. `main_scripts/Visual_toolkit` was not edited.

Aligned copy: `X:\fMOST\5micron_datasets\252385-CH1_resample\resample_5um_z12527_aligned`. At 16:43 the folder held 16386 `252385_*_CH1_resample.tif` files, z 1–19926. Sections before 12527 were all present (12526 files). Post-cut sections present: 3860 of 8262 (12527–20788). z=12527 was present. z=20788 was absent, and it was still absent at 16:48, so the stack is not finished. At 16:43 the missing post-cut spans were 13654–14999, 15903–17000, 17905–19000, and 19927–20788. At 16:48, z=14999, 17000, 19000, and 20788 were still missing.

z=1 and z=12526 share the source file id (hardlinks). Aligned z=12527 is a different file. Every retained pixel equals the original 12527 moved left 653 and down 782, and the new top and right borders are zero.

Overlay of original 12526 (red) and aligned 12527 (green): [overlay_12526_vs_aligned12527.png](../notes/slice_shift_252385_20261015/overlay_12526_vs_aligned12527.png). The sulci and the midline lie on top of each other (yellow). The brain stays in the frame, with empty space on the right where the block moved left. Whole-section edge correlation, downsampled by 8, peaks at (0, 0). Writing was left running.

A 653/782 writer was already active, so no second writer was started. Range jobs that exited at 16:45 last logged `shifted through 13720`, `15979`, `17980`, and `20000`. Resume jobs for 13721–14999, 15980–17000, 17981–19000, and 20001–20788 then exited within about two minutes (no new log line; partial `*.tif.part` files left at 13735, 15983, 17986, and 20016). Still running at 16:50: PID 57352, `align_252385_section_block.py --complete --workers 16`, started 16:45. Its record (`shift_record.json`, procedure `Codex exhaustive shift/readback v1`) says shift [653, 782], `originals_overwritten` false, state `running`, pre-cut verified 12526, post-cut verified 300 (`existing_exact`, z 12527–12830), failures 0. That job had not reached the tail gaps yet.

## 2026-10-15 | Agent Codex | Neuron 024's three cut crossings support the corrected 5 µm image–SWC alignment

Focused QC is complete and the actual [024 XY/XZ comparison](../notes/slice_shift_252385_20261015/qc/neuron024_cut_alignment.png) was inspected. All three crossings of native section 12527 were tested against the unchanged own-sample raw SWC (`f207618cf712323232718e0fd0d584ace6a934389c9e79f0b4b93ffe179dee1b`). The shifted post-cut fluorescence is substantially stronger at the same SWC coordinates: original→corrected mean intensities are 3.48→87.94, 1.19→34.68 and 2.01→54.45. Nearby corrected spatial controls average 9.72, 13.36 and 6.22 at matched Z. These are descriptive dependent image samples, not an independent statistical test or anatomical acceptance threshold. Actual narrow XY and XZ views support improved alignment at nominal 5 µm resolution; individual fine-axon identity remains an acquisition-resolution proofreading question.

The 5021-versus-5201 discrepancy was additionally tested directly on identical original-pixel/SWC sample positions. Native left 5021 (5 µm left 653) gives the above corrected means; native left 5201 (5 µm left 676) gives only 10.21, 8.04 and 8.72. Thus 5021 is better supported for image–SWC correspondence, although Xiaofei's intended typed value remains unconfirmed. No SWC translation, registration fit, label reassignment or cohort change was made. Source fingerprints, exact support, clipped edges, XY/XZ physical pixel-center conventions and candidate measurements are in the existing shared QC manifest.

QC efficiency improvement: bounded nearby compressed TIFF segments are read as one span, retaining identical segment hashes and decoded coverage; sparse/tiled cases fall back to individual reads. Real original-LZW and corrected-Deflate ROIs matched independent full TIFF decoding. Synthetic sparse tiled LZW/Deflate/uncompressed cases also matched exact arrays with the fallback. All 17 existing fMOST loader tests and 27 existing visual-review tests pass (44 total). The tests write only temporary fixtures and preserve production review artifacts.

Full-stack completion/readback remains active, with 2,300 post-cut sections verified and zero failures at this milestone; all 12,526 pre-cut sections are verified unchanged. A dependent guarded job will run all 103 previous review identities only after `shift_record.json` reaches `complete_verified`. All 55 selected identities are within that 103-identity scope. Fresh bounded raw-source retries for d001/d002 each returned HTTP 500 after three requests; processed caches were explicitly not substituted. The [review guide](../notes/slice_shift_252385_20261015/README.md) now prioritizes the focused 024 evidence while full-stack verification and the bulk rerun remain pending.

## 2026-10-15 | Agent Codex | Complete the 5 µm correction and rerun source-bound bulkvisual QC (in progress)

User explicitly requested completion of the original fMOST 5 µm stack correction and bulkvisual QC, especially native neuron 024 across section 12527. Source confirmed again with the user: `X:\fMOST\5micron_datasets\252385-CH1_resample\resample_5um`, 20,788 originals, observed 11451×17941 uint16 TIFF arrays, nominal XYZ spacing 5×5×3 µm. Starting destination inventory had 16,418 files and 4,370 missing. Four old Deflate-compression workers were active; their incomplete range records were not evidence of stack completion.

Efficiency refinement: reuse the same derivative, preserve completed valid files, encode missing sections with lossless LZW, and verify the complete post-cut array against original retained pixels plus zero-padding. A representative 256-row benchmark encoded LZW in 0.094 s versus Deflate level 6 in 0.297 s, with comparable byte sizes. Took over the four identified old jobs and removed only their unfinished TIFF temporary files after they stopped. No original or SWC is overwritten. The candidate remains native left 5021/down 6017 → 5 µm left 653/down 782; the earlier textual 5201 discrepancy remains scientifically unresolved.

`tools/align_252385_section_block.py --complete --workers 16` is active. All 12,526 pre-cut files passed unchanged-file-object or exact-byte verification; the first 600 post-cut sections passed full pixel checks with zero failures at this milestone. Each verified post-cut record binds original/output SHA256 and source/output fingerprints. The single full-stack source/result record is the existing aligned-folder `shift_record.json`; its state remains running until all 8,262 post-cut sections pass and all 20,788 outputs are present. No completion is yet claimed.

Neuronal QC scope: all 103 previous own-sample review identities, with 55 selected identities kept distinct from additional review candidates. The local raw-source inventory has 21 post-cut somata, eight cut-spanning neurons, and two missing raw SWCs (d001/d002, being re-probed through the existing bounded fetcher). Neuron 024 has three graph-edge crossings of section 12527, with edge lengths about 13.4, 5.3 and 12.3 µm. Focused XY/XZ before/after views are being generated at all three crossings, with original SWCs held fixed and image/trace support matched; broad 4 mm context and thin-slab trace QC will follow completed-stack verification. Existing human annotations and historical review products remain preserved.

Module change log (local, unreleased): extended the existing alignment command with resumable completion/readback and bounded concurrency, and the existing QC command with `--focus-024` and `--bulk-qc`. The latter reuses original TIFF segment decoding and bulk-visual `trace_slab`, writing one gallery panel per usable identity and one consolidated result record instead of duplicate full volumes. Syntax checks pass; live data verification is in progress. Main review entry remains [252385 guide](../notes/slice_shift_252385_20261015/README.md). Pending: terminal stack verification, bulk rerender/readback, direct image–SWC review and scientific acceptance.

## 2026-10-15 | Agent Cursor | 252385 planes 419 and 420 already match plane 418; no shift volume written

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Original LPS `X:\fMOST\ch00ds_100x100x90\nifti\ins_monkey_datasets\331_252385_ch00ds_100x100x100_orient-LPS.nii` (898×693×573, 0.1 mm, plane axis j). Masked Pearson correlation on voxels above the black border (threshold 12, about 0.65 of each plane). Search window ±80 px. The reported shift is the integer move applied to the later coronal display: positive d_row is image down, positive di_col is +i (image right).

j=419 vs j=418 peaks at (d_row, di_col) = (0, 0). Correlation at zero shift and at the peak is 0.701. It falls to 0.517 at +10 px along the row and to 0.184 at the +80 px edge. j=420 vs j=418 also peaks at (0, 0), r = 0.697. Voxels above 100 stay at (1, 0) or (0, 0). Voxels above 400 (about 0.06 of the plane) peak at (1, 0) for j=419 and (3, −2) for j=420. Those are within a few pixels. No shift larger than about 5 px, so no new NRRD and no new NIfTI were written. The 260 px / 301 px test was not repeated.

Montage: [ch00ds_252385_measured_montage.png](../notes/slice_shift_252385_20261015/ch00ds_252385_measured_montage.png). Numbers: [ch00ds_252385_measured_shift.json](../notes/slice_shift_252385_20261015/ch00ds_252385_measured_shift.json). The 418 red / 419 green panel is yellow across the section, with a small red patch near the midline. That patch is not a translated block. This does not say a seam was repaired. Planes other than 418, 419, and 420 were not measured. Original NRRD, the source LPS NIfTI, `331_252385_shift12527`, and `331_252385_shift12527_test` were left in place. The 5 µm TIFF stack and `main_scripts/Visual_toolkit` were not edited.

## 2026-10-15 | Agent Cursor | Screened header says monkey all region

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

The figure header for `neurons_screened` is now `Screened (monkey all region)`. The number is every neuron of that monkey in the full region table, not the 462 Selected set and not the insula subset. The csv column name is still `neurons_screened`. Figure redrawn from the existing workbook. Counts are unchanged.

## 2026-10-15 | Agent Cursor | Potential insula now uses the ARM insula label; selection reasons on the table

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

This replaces the box-or-anchor rule in the entry below. **Potential insula (auto rule based)** is now: an added neuron (Selected, not atlas insula) whose own SWC-root soma is within 2 mm of an ARM insula voxel. Atlas: `ARM_in_NMT_v2.1_sym` level 6. Labels: Ia/Id, Iai, Ial, Iam/Iapm, Iapl, Ig, Pi, both sides (14 labels). Distance is a Euclidean distance transform at 0.25 mm. The rule is applied to every added neuron, unknown or labelled. The folded box and anchor distance stay as reference columns.

Of the 161 added neurons, 153 pass. The 8 that do not lie 2.02–2.59 mm from insula: 631 031, 034, 086, 136 (G); 900 077, 090, 139 (G); 797 074 (SII, Candidate). All 15 of 605's added neurons are 0.25–0.5 mm from ARM insula. Per animal, Added / Potential: 936 49/49, 605 15/15, 331 37/37, 900 10/7, 948 13/13, 945 11/11, 797 14/13, 631 12/8.

Selection reason per neuron is the ledger `EvidenceStratum`: HumanINS 260, AtlasINS 89, Candidate 63, G_exploratory 24, OriginCandidate 15, NearINS 11. 605's 21 are AtlasINS 6, OriginCandidate 9, NearINS 6. The progress table has `selected_by_reason` per animal, shown on the figure as "Selected by" with a key. The per-neuron file and the `selected_neurons` xlsx sheet have `selection_reason`, `selection_reason_text`, `soma_ARM_label`, and `ARM_insula_distance_mm`. The overview now needs nibabel and scipy; run `conda run -n projectome python tools/project_overview_plot.py`. Figure regenerated 17:03. Not committed yet. This is a rule flag, not anatomical acceptance.

## 2026-10-15 | Agent Cursor | Overview adds Added and Potential insula (auto rule based)

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

`project_overview_plot` now writes two more columns. **Added** is Selected minus ARM insula. **Potential insula (auto rule based)** is the part of Added that passes the position rule from `build_coarse_insula_review.py`: folded 251637 box plus 2 mm, or an uncertain atlas label (blank, Unknown, PrCO, `Unknown_0`) with a same-sample atlas or Henry insula neuron within 2 mm. Numeric-ID neighbours were not used. A labelled non-insula cortex such as G is not promoted by distance. This is a rule flag, not a human label and not anatomical acceptance.

Each of the 462 Selected neurons was checked. Of 161 Added, 137 pass: 111 by the box, 26 by anchor distance. 24 do not: 19 labelled non-insula, and 5 labelled non-insula that are within 2 mm (distance not used). Per animal, Added / Potential: 936 49/49, 605 15/15, 331 37/34, 900 10/1, 948 13/13, 945 11/11, 797 14/14, 631 12/0. 747 is not in the 462 and stays blank.

605's 15 added neurons (036, 090, 094, 095, 096, 097, 117, 118, 119, 120, 121, 123, 124, 126, 127) all have no portal region and soma label `Unknown_0`. None hit the box: their somas are at Z about 30.4–31.2 mm, and the 251637 boxes end near Z 26.4 mm with padding. Each is 0.29–1.90 mm from a 605 atlas-insula neuron, so all 15 are potential insula by the distance part of the rule.

Newest full neuron region table, now linked from [data_progress/README.md](../group_analysis/data_progress/README.md) and `provenance.json`: [all_neuron_review_manifest_distance_corrected.csv](../group_analysis/evolution_20261008/classification/coarse_insula_review_20261009/distance_priority_v2_20261009/all_neuron_review_manifest_distance_corrected.csv) (8,746 neurons). The 2026-10-12 recount reads it. Per-neuron output: [selected_neuron_potential_insula.csv](../group_analysis/data_progress/selected_neuron_potential_insula.csv), also the `selected_neurons` sheet of the xlsx. Code: `group_analysis/project_overview/potential_insula.py`. Figure: [data_progress_table.png](../group_analysis/data_progress/data_progress_table.png), regenerated 16:51. Not committed yet.

## 2026-10-15 | Agent Cursor | One project overview command writes group_analysis/data_progress

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

The only plot command is [tools/project_overview_plot.py](../tools/project_overview_plot.py). It calls `project_overview_plot` in [group_analysis/project_overview/track.py](../group_analysis/project_overview/track.py). `tools/progress_plot.py` was removed and was not committed. `write_progress_overview` is no longer the name of that function. Drawing stays `plot_progress_table` in [group_analysis/project_overview/plot.py](../group_analysis/project_overview/plot.py).

The parser moved out of `group_analysis/data_progress/`. That folder is only the refreshed output of this command: [data_progress_table.csv](../group_analysis/data_progress/data_progress_table.csv), [data_progress_table.xlsx](../group_analysis/data_progress/data_progress_table.xlsx), [data_progress_table.png](../group_analysis/data_progress/data_progress_table.png), [provenance.json](../group_analysis/data_progress/provenance.json), and [README.md](../group_analysis/data_progress/README.md). The same live-table description is in [tools/README.md](../tools/README.md) and [dataset_status_overview.md](../group_analysis/docs/dataset_status_overview.md).

The live table is the Tencent workbook macaque_fMOST, tab Progress Details (`BB08J2`): https://docs.qq.com/sheet/DQXFTS21ieUVGTEpJ?tab=BB08J2. The 15:56 run parsed that link, Monkey Data (`group_analysis/docs/monkey_experiment_data_summary.xlsx`), and `load_analysis_neuron_table`. The opendoc call returned HTTP 401, so animal rows came from [progress_details_BB08J2.tsv](../group_analysis/evolution_20261008/overview_sheet_20261012/progress_details_BB08J2.tsv). `provenance.json` records `tsv_fallback` and `animal_rows` 40. The function did not invent animals.

DEB lab `data_status` on the refreshed table, in row order: 936/251637 Completed, 605/252383 Pending, 331/252385 Completed, 900/252718 Pending, 948/252384 Completed, 945/252527 Pending, 797/252790 Pending, 631/252714 Pending. Those words are the Monkey Data cells. The live tab's tracing text stays in `sheet_tracing_status`. Nine animals are on the figure (the eight plus 747/250432). Table total: screened 1732, ARM insula 309, Selected 462. DEB lab bars stay on the eight: screened 1498, ARM insula 301. 797's 5 µm cell is Yes, folder `252790-CH1_resample`. This is not anatomical acceptance.

Commit `bbc4b3a4` is on `codex/insula-pipeline-evolution-20261008` and was pushed (`744793fb..bbc4b3a4`). The other untracked tools (`nrrd_to_orient_lps.py`, the 252385 align scripts, `ch00ds_5view_montage.py`, `qc_252385_shift.py`) were not in that commit.

## 2026-10-15 | Agent Cursor | 252385 CH00DS test shift is 260 px left and 301 px down from plane 419

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

The v1 sibling (`331_252385_ch00ds_shift12527.nrrd`, NRRD axis 0 -= 33 and axis 1 += 39 from plane 419) was the wrong scale. It is still on disk. This test does not replace its LPS NIfTI.

Header of `X:\fMOST\ch00ds_100x100x90\331_252385_ch00ds.nrrd`: sizes 898 573 693, directions (100, 0, 0) (0, 100, 0) (0, 0, 100) µm, endian little, encoding gzip. XY is 100 µm, so the 5 µm offset left 5201 / down 6017 is round(5201×5/100)=260 and round(6017×5/100)=301. Header Z is also 100 µm. The cut stays at plane 419 because section 12526 matched plane 418; the header Z was not used to recompute that index. Planes 0–418 are identical to the original. The 5 µm TIFF stack was not opened.

Test NRRD: `X:\fMOST\ch00ds_100x100x90\331_252385_ch00ds_shift12527_test.nrrd` (713172296 bytes, encoding raw). LPS: `X:\fMOST\ch00ds_100x100x90\nifti\ins_monkey_datasets\331_252385_shift12527_test\331_252385_ch00ds_orient-LPS.nii`, shape 898×693×573, zooms 0.1, 0.1, 0.1 mm, nibabel LPS. Original NRRD (222364408 bytes) and `331_252385_ch00ds_100x100x100_orient-LPS.nii` were not overwritten.

Montages: [ch00ds_252385_test_montage_before.png](../notes/slice_shift_252385_20261015/ch00ds_252385_test_montage_before.png), [ch00ds_252385_test_montage_after.png](../notes/slice_shift_252385_20261015/ch00ds_252385_test_montage_after.png). Plane j=418 is unchanged. From j=419 through 692 the block is one rigid move (in-frame LPS voxels match at j=419, 500, and 680). The sagittal step, the empty axial posterior to the red line, and the separated red/green overlay show that jump. About 0.515 of bright tail voxels leave the frame, so the posterior block is not seated on the anterior one.

## 2026-10-15 | Agent Codex | Independent 252385 correction supersedes the j419 candidate

User requested independent correction, previous bulk-visual QC methods, and 3D rendering. Starting state: heavily dirty Cursor checkout and multiple existing shifted products. Scope was refined to one separate CH00DS derivative, one consolidated QC manifest/review entry, and bounded original-source TIFF/SWC checks; no whole-resolution duplication, source overwrite, SWC relabeling, or cohort changes.

**Correction of the earlier Cursor claim below:** whole-volume adjacent-plane audit identifies a transient displacement at zero-based NIfTI j417 and the persistent jump at j435, rather than j419. Original j418–434 is already aligned. The new candidate shifts only j417 and j435–692 by array (-33,0,-39), using the original `331_252385_ch00ds_100x100x100_orient-LPS.nii`. All 259 changed planes and the saved affine pass exact full-voxel readback; other planes are bit-identical. Independent original-NRRD/input-NIfTI comparison confirms every voxel after transpose/reversal. Original header remains nominal 100×100×100 µm despite the parent folder's 90 µm name. Native section-to-coarse-plane mapping is unresolved; the correction uses observed coarse discontinuities rather than an inferred filename/spacing formula.

Current candidate: `X:\fMOST\ch00ds_100x100x90\nifti\ins_monkey_datasets\331_252385_shift_corrected_v01\images\331_252385_ch00ds_100x100x100_orient-LPS_desc-shiftcorr_v01.nii`. Main review entry: [252385 review guide](../notes/slice_shift_252385_20261015/README.md); [shared manifest](../notes/slice_shift_252385_20261015/qc/manifest.json). Fixed-camera five-view original/corrected renders and full-resolution boundary images were actually inspected. Main jump feature correlation improves −0.1943 to 0.9733 with residual 1.4 px; j417 improves only to 0.6407 and retains source damage. Unrelated original j104 anomaly is preserved. No global clean-volume/anatomical acceptance is claimed.

Native QC reused original TIFF compressed-segment decoding/fingerprints and existing bulk-visual five-section `trace_slab`, with own raw SWCs, 4 mm XY / 15 µm slabs, explicit source coverage and raw/log comparisons. All 55 selected graphs validate, all selected roots precede the native cut, and only selected 024 spans it. Additional 088/089 are diagnostic, not added cohort members. Six available sampled shifted-TIFF ROIs and all three seam example stacks exactly match translated original source pixels. Local seam correlations remain weak, so thin-axon continuity/SWC identity remains unverified.

Original `X:\fMOST\5micron_datasets\252385-CH1_resample\resample_5um` has 20,788 sections. During QC the aligned copy had 15,781 with 5,007 missing; this is a live nonterminal observation, not a terminal failure. Four existing alignment jobs were observed and preserved. Whole-section seam comparisons favour native left 5021 over 5201, but Xiaofei's discrepancy remains unconfirmed. Technical CH00DS correction/readback and bounded QC are complete; aligned-stack completion/full readback, native-resolution tracing, scale/orientation/calibration, damaged source planes and user scientific/visual acceptance remain pending.

Module log: added `tools/qc_252385_shift.py` (uncommitted, not released), reusing the existing montage renderer and bounded bulk-visual pixel/trace functions. Audit, repair and native-qc modes were executed; source/code/software hashes and parameters are in the manifest. See the review guide for next steps, reproducibility and the compact output tree. Existing Cursor results remain historical and are not overwritten or endorsed.

## 2026-10-15 | Agent Cursor | 252385 CH00DS block from plane 419 is a shifted NRRD sibling, then LPS

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Monkey 331 / 252385. Original `X:\fMOST\ch00ds_100x100x90\331_252385_ch00ds.nrrd` (222364408 bytes, sizes 898 573 693, directions 100, 100, 100 µm) was not overwritten. The sibling is `331_252385_ch00ds_shift12527.nrrd` (225739189 bytes, same header). LPS copy: `X:\fMOST\ch00ds_100x100x90\nifti\ins_monkey_datasets\331_252385_shift12527\331_252385_ch00ds_orient-LPS.nii`, shape 898×693×573, zooms 0.1, 0.1, 0.1 mm, nibabel LPS. The existing `331_252385_ch00ds_100x100x100_orient-LPS.nii` was left in place.

Index convention is 0-based on NRRD axis 2 (the size-693 axis; it becomes NIfTI axis j). Plane 418 matched unshifted 5 µm section 12526 and was not moved. The shift starts at plane 419 and runs through 692. Header XY is 100 µm, so the 5 µm move (left 653, down 782) is 33 px left and 39 px down. On the LPS array, row-k_col+i means the 5 µm row increases as k decreases and the 5 µm column increases with i. The LPS script leaves NIfTI i equal to NRRD axis 0 and sets NIfTI k to reversed NRRD axis 1, so the NRRD move is −33 on axis 0 and +39 on axis 1. Other `*_ch00ds_corrected.nrrd` files, the 5 µm TIFFs, and `main_scripts/Visual_toolkit` were not touched.

## 2026-10-15 | Agent Cursor | 252385 cut neurons plotted with Visual_toolkit widefield + SWC

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Public methods only: `get_low_res_widefield` then `plot_widefield_context`. Toolkit source was not edited. Original TIFFs were not written. Neurons 024, 088, and 089, each centered on the SWC passage nearest the soma on plane z = 12527 × 3 = 37581 µm. Field 10000 × 10000 × 102 µm, sections 12510–12543, both sides of the cut. Same SWC on raw `resample_5um` and `resample_5um_z12527_aligned`. PNGs: `notes/slice_shift_252385_20261015/toolkit_views/toolkit_neuron_{024,088,089}_{before,after}.png`. The in-slab trace is short (024 about 0.7 mm in XY; 089 about 0.07 mm). Neuron 088’s other cut crossing is ~26 mm away and outside this field. In the 088 pair, the bright folded tissue on the left of BEFORE sits lower and mostly outside the field AFTER.

## 2026-10-15 | Agent Cursor | CH00DS montage labels read data_progress_table.xlsx: total is selected_n, atlas is ARM_insula_n, eight DEB rows list injection_plan sites; 747 total is an em dash and has no DEB plan.

## 2026-10-15 | Agent Cursor | Project overview command is project_overview_plot

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

The function is `project_overview_plot` in `group_analysis/project_overview/track.py`. The command is `tools/project_overview_plot.py`. It parses the live table (Tencent workbook macaque_fMOST, tab Progress Details, `BB08J2`, https://docs.qq.com/sheet/DQXFTS21ieUVGTEpJ?tab=BB08J2), Monkey Data, and `load_analysis_neuron_table`, then refreshes the table and figure. `group_analysis/data_progress/` is that output folder. The parser moved from `group_analysis/data_progress/` to `group_analysis/project_overview/`. Descriptions that name the live table: [tools/README.md](../tools/README.md), [data_progress/README.md](../group_analysis/data_progress/README.md), and [dataset_status_overview.md](../group_analysis/docs/dataset_status_overview.md). One run wrote [data_progress_table.csv](../group_analysis/data_progress/data_progress_table.csv), the xlsx, and the png at 2026-10-15 15:56. The opendoc call returned HTTP 401, so rows came from [progress_details_BB08J2.tsv](../group_analysis/evolution_20261008/overview_sheet_20261012/progress_details_BB08J2.tsv) and `provenance.json` records `tsv_fallback`. DEB lab status on that table is 936 Completed, 605 Pending, 331 Completed, 900 Pending, 948 Completed, 945 Pending, 797 Pending, 631 Pending. `tools/progress_plot.py` was removed. The only command is `tools/project_overview_plot.py`.

## 2026-10-15 | Agent Cursor | 250432 uses a hardcoded i/j swap in tools/nrrd_to_orient_lps.py (no 747.txt); temp NIfTI matched the trusted LPS affine and voxels.

## 2026-10-15 | Agent Cursor | Montage labels are from group_analysis/evolution_20261008/overview_legacy_plot_20261012/data_progress_table.xlsx: atlas is ARM_insula_n, added is selected_n minus that; 747 selected_n is empty so added is blank.

## 2026-10-15 | Agent Cursor | Montage labels: atlas = atlas_INS, added = selected minus atlas; 747 atlas 8 and added 21 from the extra-screen CSV.

## 2026-10-15 | Agent Cursor | Raw CH00DS cardinal spacing then LPS matched 9/9 known-good NIfTIs (747 only via 747.txt); renamed files are in X:\fMOST\ch00ds_100x100x90\nifti\ins_monkey_datasets.

## 2026-10-15 | Agent Cursor | 250432 record is group_analysis/evolution_20261008/overview_legacy_plot_20261012/neuron_record_250432.csv (added, not in the 462 ledger).

## 2026-10-15 | Agent Cursor | 747 is 747.txt snap plus sagittal reorder and cardinal LPS (no net coronal 180). Nine fixed NIfTIs are in nifti/ins_monkey_datasets. Laterality is the shared LPS/RAI header only, not visually confirmed: 936 had one coronal 180 and 747 has none, so left-right was not matched. Labels are 462 atlas_INS regions plus potential_INS_candidate; 747 is absent there, so ARM 8 and summary union potential 29.

## 2026-10-15 | Agent Cursor | 747 uses 747.txt then cardinal LPS.

## 2026-10-15 | Agent Cursor | 747 coronal 180 only, then cardinal LPS.

## 2026-10-15 | Agent Cursor | 252385 native cubes with a portal source are being rewritten

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Of the post-cut cubes touched by local 252385 SWCs, 588 hosts are on the portal and 371 also have the shifted source cube. Four were rewritten and checked: `213_87_156`, `215_85_155`, `215_85_158`, `215_86_159`. Raw planes are sparse; the shifted source brings in the neurites that belong on that grid. Output cache: `notes/slice_shift_252385_20261015/native_aligned_cache`. Portal cubes are not overwritten. The cube that contains the cut for SWC 088, `207_128_139`, still has no source cube on the portal.

## 2026-10-15 | Agent Cursor | 252385 native cube at the cut has no shifted-source cubes on the portal

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

SWC 088 crosses section 12527. Its native cube `207_128_139` downloaded (90×360×360, cut at local plane 17). The pixels that belong there after a left-5021 / down-6017 move would come from cubes around `220_111_139`. Those return HTTP 404, as do the three opposite-sign offsets. The portal cube was not overwritten. The 5 µm aligned copy is the dataset that can be rewritten locally.

## 2026-10-15 | Agent Cursor | 252385 section block from 12527 is copied, shifted, and checked on the TIFFs

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Monkey 331 / 252385 has one block jump at section 12527. The stated native move is left 5021 px and down 6017 px on the 0.65 µm grid. The same physical move on the 5 µm sections is 653 px left and 782 px down. Applying 5021 and 6017 directly on the 5 µm images pushes the brain off the canvas.

Originals in `X:\fMOST\5micron_datasets\252385-CH1_resample\resample_5um` are not overwritten. The copy is `resample_5um_z12527_aligned`. Sections before 12527 are hard-linked. From 12527 on, each section is shifted left 653 and down 782. A red/green overlay of 12526 against raw 12527 shows the later section up and to the right. The same overlay against the shifted 12527 is yellow, and the sulci match. Fiji ImageJ and Temurin 21 are installed. The visual toolkit source was not changed. The tail through section 20788 was still being written when this note was added. Native 0.65 µm cubes are not copied yet.

## 2026-10-15 | Agent Cursor | CH00DS montage titles are Frontal, Superior, Posterior, Inferior, Coronal.

## 2026-10-15 | Agent Cursor | 747/250432 LPS: original and Z=90 sibling made the same NIfTI; left/superior were swapped, now +posterior then +left then +superior like 936.

## 2026-10-15 | Agent Cursor | CH00DS 9×5 volume montage: X:\fMOST\ch00ds_100x100x90\nifti\ins_monkeys\ch00ds_9brain_5view_montage.png

## 2026-10-15 | Agent Cursor | 605/252383 original CH00DS NRRD converted with tools/nrrd_to_orient_lps.py into nifti/ins_monkeys (599x686x480, zooms 0.1, 0.08956, 0.1 mm, nibabel LPS).

## 2026-10-15 | Agent Cursor | 605/252383 portal ch00ds.nrrd is local

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Portal `http://bap.cebsit.ac.cn/monkeydata/252383/ch00ds.nrrd` is saved at `X:\fMOST\ch00ds_100x100x90\605_252383_ch00ds.nrrd`, 394477730 bytes. The rechecked HEAD Content-Length was 394477730, the same as the earlier HEAD. Header: NRRD0004, Nrrd_Writer, type uint16, encoding raw, endian big, sizes 599 480 686, space directions (99.99999999999999, 0, 0) (0, 99.99999999999999, 0) (0, 0, 89.56268221574344), space units microns. No corrected sibling. The inch-spacing CH1 file remains `605_252383_CH1_100x100x90.nrrd` (130617833 bytes) and is not ready. Directions are 100 µm class, so 605 is in the ready set (8 of 8). Z spacing is 89.56 µm, not integer 90.

## 2026-10-15 | Agent Cursor | `tools/nrrd_to_orient_lps.py` visual check passed on the original NRRDs; 631 matches the accepted LPS NIfTI; copies remain in `nifti/ins_monkeys/script_test/`.

## 2026-10-15 | Agent Cursor | Progress plot command is tools/progress_plot.py

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

`tools/progress_plot.py` is the command for the progress figure of every cohort group. It calls `write_progress_overview`. Drawing stays in `group_analysis/data_progress/plot.py`. Usage is [tools/README.md](../tools/README.md). The root README now points at that command and at the `projectome` env. No overview folder was regenerated.

## 2026-10-15 | Agent Cursor | 605/252383 internal CH1 NRRD is not the 100 µm CH00DS grid

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

`http://10.10.31.31/ch2/252383/` listed one file. It is stored at `X:\fMOST\ch00ds_100x100x90\605_252383_CH1_100x100x90.nrrd`, 130617833 bytes. Header: uint16, encoding raw, endian big, sizes 598 479 228, space directions about (6.0569, 0, 0) (0, 6.0569, 0) (0, 0, 3.6288), space units inch. The `605_252383_ch00ds.nrrd` filename was not kept. The portal `ch00ds.nrrd` (394477730 bytes) was not downloaded. This file is not a ready 100×100×90 µm CH00DS.

## 2026-10-15 | Agent Cursor | CH00DS NRRD→NIfTI script: `tools/nrrd_to_orient_lps.py` (sagittal reorder, coronal 180, nibabel LPS / ITK-SNAP RAI).

## 2026-10-15 | Agent Cursor | CH00DS coronal 180: ins_monkeys NIfTIs flip voxel axes i (L–R) and k (S–I); affine stays nibabel LPS (−1,−1,+1), ITK-SNAP RAI.

## 2026-10-15 | Agent Cursor | CH00DS cause: `X:/fMOST/ch00ds_100x100x90/nifti/transform_from_corrected.txt` is an X flip plus Y/Z swap of the corrected LPS volumes (the Z=1→90 edit only changed magnitude on an axis that was not superior). Original NRRDs were reordered that way, then nibabel LPS / ITK-SNAP RAI, in `nifti/ins_monkeys/`.

## 2026-10-15 | Agent Cursor | CH00DS NIfTI in `X:/fMOST/ch00ds_100x100x90/nifti/`: ITK-SNAP RAI = nibabel LPS [-1,-1,+1] via `nii_reorientation.build_cardinal_affine`; each NRRD header spacing kept, no resample.

## 2026-10-15 | Agent Cursor | CH00DS volumes saved on X:

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Twenty-six portal CH00DS NRRDs are in `X:\fMOST\ch00ds_100x100x90`. Each file is `http://bap.cebsit.ac.cn/monkeydata/{sample}/ch00ds.nrrd`, the `location=ch00ds.nrrd` field of catalog section `[CH00DS]`. That catalog direction is 100 × 100 × 90 µm. This is not the 5 µm CH1 tree.

Requested brains with a NRRD: 251637, 252385, 252714, 252790, 252718, 252527, 252384, 250432. 252383 has a `[CH00DS]` section whose location is `ch00-mip.webm` (direction 65 × 65 × 60), so no NRRD was saved. Portal samples without a `[CH00DS]` section: 221747, 231623, 232717, 233001, 234162. Their `ch2` catalogs returned HTTP 404.

Original downloads were not overwritten. A `*_ch00ds_corrected.nrrd` sibling was written only when the stored header was (100, 100, 1) and the grid matched the catalog size; Z was set to 90 and the gzip payload was copied unchanged. Headers left as stored: files already (100, 100, 90); 252385 at (100, 100, 100), grid 898 × 573 × 693 against catalog 892 × 573 × 693; 251636 at (100, 100, 1), grid 976 × 533 × 711 against catalog 586 × 506 × 692; and 234197, 240025, 240901, 241334, 241349, whose headers are 5, 13, 13, 7, and 17.85 µm in plane.

## 2026-10-15 | Agent Cursor | Analysis selection remains the verified 462

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

The current analysis selection is 462 unique `SampleID::NeuronID`, DEB lab eight only. Dataset 250432 / animal 747 is outside it. The list was verified on 2026-10-12 and rechecked later. The 12 October screen did not replace this selection.

| Animal | Dataset | Selected |
|---|---|---:|
| 936 | 251637 | 261 |
| 331 | 252385 | 55 |
| 797 | 252790 | 52 |
| 945 | 252527 | 25 |
| 605 | 252383 | 21 |
| 948 | 252384 | 18 |
| 631 | 252714 | 16 |
| 900 | 252718 | 14 |
| Total | | 462 |

Composition: 436 main (260 Henry coarse INS, 89 atlas-only INS, 63 folded candidates, 24 G) plus 26 preview (15 OriginCandidate, 11 NearINS). July 353 all retained. September 420 keeps 412; the 8 left out are 250432 neurons 116, 117, 123, 126, 128, 131, 184, and 188. Inside the 462: ARM insula 301, Henry 260, ARM or Henry 349, other candidates 113.

Ledger: [neuron_summary.csv](../notes/region_analysis_review_20261009/hierarchy_tables_20261009/combined_arm_projection_tables_462/neuron_summary.csv). Defining note: [evolution_status_20261009.md](../group_analysis/evolution_20261008/reports/evolution_status_20261009.md), commit `6baef3dd`. This record does not edit the ledger and is not anatomical acceptance.

## 2026-10-15 | Agent Cursor | Step cores moved into main_scripts packages

**Agent: Cursor | Date: 2026-10-15 (Asia/Shanghai)**

Step scripts were left as they are. Core code now sits in `main_scripts/region_analysis/` (labels included; the old monolith is `legacy.py`), `main_scripts/Visual_toolkit/`, `main_scripts/fnt/`, and `main_scripts/brain_viz/`. Old import names remain as thin wrappers. `python -m unittest discover -s tests -p test_*.py` in the `projectome` env: 413 tests, OK. The step files have an empty diff.

## 2026-10-12 | Agent Cursor | Pipeline layout after the Codex evolution

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

Branch `codex/insula-pipeline-evolution-20261008` at `07120438`, base `78008cb`. Codex edited the old step pipeline in place (69 files, `git diff -w` on the R primary script is 51 insertions and 35 deletions) and added 24 drivers under `group_analysis/scripts/` plus 11 modules in `main_scripts/`. The working-tree weight is the review products: `group_analysis/visual_review_20261002/` is 353.2 GB and 83,491 files, of which `cache/` is 292.7 GB of TIFF. That folder has 0 tracked files and is absent from `.gitignore`. `main_scripts/processed_neurons/` is 3.0 GB and already ignored. Proposed layout is code in git, image products on a data path, numbered steps kept as the editable surface. No files were moved.

## 2026-10-12 | Agent Cursor | Selected total is the 462 ledger

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The progress table now has a Selected column from the 462-neuron ledger. The table total is 462. 747/250432 is not in that ledger, so its 234 screened neurons are not added. ARM insula stays its own column (309 on the nine rows; 301 on the DEB eight). ARM or Henry support on the 462 is 349.

## 2026-10-12 | Agent Cursor | Both is the ARM and spatial intersection

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The nine Both values match `both_n` in the 2026-10-12 recount. The column header is now `ARM and spatial`. The table total no longer sums that intersection on top of ARM insula. Screened stays 1732 and ARM insula stays 309.

## 2026-10-12 | Agent Cursor | Progress table total matches the nine rows

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The progress-table TOTAL row now sums the nine visible animals, including Other lab 747: screened 1732, ARM insula 309. It is labeled table total. The DEB lab summary stays the eight only: screened 1498, ARM insula 301, plan target 2400.

## 2026-10-12 | Agent Cursor | 5 µm column from the local dataset folder

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The progress overview 5 µm column is a local-copy check of `X:\fMOST\5micron_datasets`. Yes only where that folder has the sample: 251637, 252384, 252385, 252527, and 252714. The other four animals on the table have no local copy there. Absence is not proof the data are unavailable elsewhere.

## 2026-10-12 | Agent Cursor | Cohort label is Other lab

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

Animals outside the DEB lab eight are labeled `Other lab` on the progress overview. 747/250432 is Other lab. The eight stay `DEB lab`.

## 2026-10-12 | Agent Cursor | Progress overview layout made readable

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The overview PNG was redrawn with wider spacing and larger type. The injection-plan grid is one aligned row per Done monkey, without the hypothesis text inside the cells. 605 and 900 no longer have IDFP marks, and 797 no longer has an IDFM R mark. Numbers and who is included are unchanged.

## 2026-10-12 | Agent Cursor | DEB lab cohort summary restored

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The overview again has an Insula cohort size panel for the DEB lab eight only: 8 monkeys, screened 1498, ARM insula 301, plan target 2400. 747 stays on the progress table and off that summary. The injection-plan grid is the attached sheet, one row per those eight.

## 2026-10-12 | Agent Cursor | Progress table keeps animals with insula neurons

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The progress table now drops an animal unless `ARM_insula_n` > 0 or `Henry_coarse_INS_n` > 0. Spatial-only rows, including 786/242521 (2 spatial-only), are off the table. Nine animals remain: the eight DEB lab monkeys plus 747/250432. The injection-plan grid is still those eight only.

## 2026-10-12 | Agent Cursor | DEB lab cohort and injection-plan grid

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The cohort mark is **DEB lab**, not "Ins 8". The eight Done animals on the plan (936/251637, 605/252383, 900/252718, 945/252527, 797/252790, 948/252384, 331/252385, 631/252714) are `DEB lab` in the Cohort column, purple `#D1C4E9`. The other 32 rows are `not DEB lab`.

`group_analysis/docs/injection_plan_reference.md` was checked and does not match the attached grid (it gives 936 a vAIC R mark and leaves 900 without vAIC L). The figure panel follows the attached image. No extra 1s were added. The grid sits between the bars and the status table: VEN in green (vAIC L/R, Cingulate) and interoceptive cortex in FIDA / FIDI / FIDP. Printed totals stay 14 injections, 1050 cells, 3% VENs, 6+6+6 injections, 450+450+450 cells, and 2400.

The ION expected bar is **2429**, labeled July plan expectation. The saved July CSV total is 1225; that manifest sum is kept as `analysis_expected_manifest_sum` and is not the bar. The insula expected bar stays the **2400** cell target. Reality for the DEB lab eight is unchanged: 1498 screened and 301 ARM insula, from `load_analysis_neuron_table`. Figure: [data_progress_table.png](../group_analysis/evolution_20261008/overview_legacy_plot_20261012/data_progress_table.png). This is not anatomical acceptance.

## 2026-10-12 | Agent Cursor | Progress overview uses the analysis neuron table

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

`load_analysis_neuron_table` in [analysis_table.py](../group_analysis/evolution_20261008/insula_summary_20261012/analysis_table.py) reads the 462-neuron ledger [neuron_summary.csv](../notes/region_analysis_review_20261009/hierarchy_tables_20261009/combined_arm_projection_tables_462/neuron_summary.csv) and the saved recount [per_animal_insula_summary.csv](../group_analysis/evolution_20261008/insula_summary_20261012/per_animal_insula_summary.csv). `write_progress_overview` calls that loader, then `plot_progress_table` draws the saved table. Each side names the other: the loader docstring points at `write_progress_overview` / `plot_progress_table`, and those two docstrings point back at `load_analysis_neuron_table`. The July combined workbook is not the reality-bar source. The ledger file was not edited.

Reality bars, eight animals only: ION traced 1205 → 1498 (recount `neurons_screened`); insula 353 → 301 (recount `ARM_insula_n`). Expected ION stays 1225. Plan target stays 2400. 747 and the other animals stay on the table and off those bars.

Monkey Data changed five July/manifest status words: 605 and 945 re-tracking → Pending; 331 and 948 re-tracking → Completed; 631 tracking → Pending. 936 Completed, 900 Pending, and 797 Pending are unchanged. Progress Details tracing text was not copied over those eight status cells. Other animals, including 747, keep the sheet tracing word. Completed `#C6EFCE` and Pending `#B8CCE4` stay on the status cell. The eight are marked in a separate Cohort column (`Ins 8`, fill `#D1C4E9`) versus `Other`.

The figure also has the plan reminder: VEN 14 injections / 1050 cells / 3% VENs; FIDA, FIDI, and FIDP 6 injections and 450 cells each; total 2400. Live Progress Details still returned HTTP 401; the saved TSV was used and is recorded on the table. Outputs were regenerated in [overview_legacy_plot_20261012](../group_analysis/evolution_20261008/overview_legacy_plot_20261012/data_progress_table.png). This is not anatomical acceptance.

## 2026-10-12 | Agent Cursor | Progress overview loads workbook and Progress Details

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

The progress-overview figure is `plot_progress_table` in `group_analysis/data_progress/plot.py` (title "Data progress — insula multi-monkey cohort"). `write_progress_overview` in `group_analysis/data_progress/track.py` is the single pipeline: it reads Monkey Data and Progress Details, saves the table, then calls `plot_progress_table` on that saved workbook. `run(output_dir=...)` uses this path. Bare `run()` without an output folder was not executed, so the July `data_progress_table_20260701_1416.csv` was not rewritten.

The live opendoc request returned HTTP 401. Rows came from the saved extract [progress_details_BB08J2.tsv](../group_analysis/evolution_20261008/overview_sheet_20261012/progress_details_BB08J2.tsv). A missing snapshot still raises and does not invent animal 747. `--offline` skips the sheet.

Outputs in [overview_legacy_plot_20261012](../group_analysis/evolution_20261008/overview_legacy_plot_20261012/): [data_progress_table.csv](../group_analysis/evolution_20261008/overview_legacy_plot_20261012/data_progress_table.csv), [data_progress_table.xlsx](../group_analysis/evolution_20261008/overview_legacy_plot_20261012/data_progress_table.xlsx), [data_progress_table.png](../group_analysis/evolution_20261008/overview_legacy_plot_20261012/data_progress_table.png). `legacy_overview_20261009` and `insula_summary_20261012` were not overwritten.

The eight pairs still resolve. Thirty-two animals outside that eight are on the figure, including 747/250432 (234 screened, 8 ARM insula, 21 spatial-only, 2 both, Henry blank, tracing status `completed`) and 786/242521 (355 screened, 2 spatial-only). Counts are copied from the 2026-10-12 summary, not rescreened. 250432ch2 is not on the tab and is not assigned to 747. Completed `#C6EFCE` (3 cells) and Pending `#B8CCE4` (5 cells) are applied only where the status word is exactly that; lowercase `completed` is not filled. This is not anatomical acceptance and does not add rows to the 462-neuron ledger.

## 2026-10-12 | Agent Cursor | Per-animal insula recount and status colours

**Agent: Cursor | Date: 2026-10-12 (Asia/Shanghai)**

Progress Details tab BB08J2 of the Tencent sheet, spreadsheet row 141: animal 747, fMOST 250432, first injection L-CLA-1, tracing completed. The portal sample alias remains ION2508004. 250432ch2 / ION2508005 is not on that tab; 73 neurons, no insula hit, animal unresolved.

Full recount of 8,746 manifest neurons with the existing ARM rule and folded spatial screen. 250432 matches the prior screen: 234 screened, 8 ARM insula, 21 spatial-only, 2 both, union 29.

The per-animal summary is in [per_animal_insula_summary.csv](../group_analysis/evolution_20261008/insula_summary_20261012/per_animal_insula_summary.csv) and [per_animal_insula_summary.xlsx](../group_analysis/evolution_20261008/insula_summary_20261012/per_animal_insula_summary.xlsx). Completed `#C6EFCE` and Pending `#B8CCE4` are applied only where Monkey Data has that status. [per_animal_insula_summary.png](../group_analysis/evolution_20261008/insula_summary_20261012/per_animal_insula_summary.png) was drawn by `main()` in `render_per_animal_insula_summary_png.py` (outside this repo) with matplotlib `fig.savefig`, not by `plot_progress_table` or `render_overview`.

ARM counts for the original eight match the old atlas counts. The folded-screen pass matches the 2026-10-09 spatial lower bound for 936, 945, and 948, and differs for 605 (0 vs 6), 900 (1 vs 4), 797 (40 vs 45), 331 (48 vs 50), and 631 (0 vs 4). Animal 786 / 242521 has 2 spatial-only hits.

The Monkey Data sheet still has the fills. Commit 2075426 read values only, so the [legacy_overview_20261009](../group_analysis/evolution_20261008/inventory/legacy_overview_20261009/README.md) CSV/PNG dropped Completed green and Pending blue. The new xlsx puts those status colours back. The old `plot.py` palette was not deleted.

Evidence: the CSV, xlsx, and PNG linked above. This is not anatomical acceptance and does not add rows to the 462-neuron ledger.

## 2026-10-12 | Reconciliation CSVs are generated bookkeeping

`legacy_reconciliation.csv`, the stamped `data_progress_table_*.csv` files, and `per_monkey_counts_history_and_evidence.csv` are outputs of `build_progress_table`, `build_monkey_view`, and `reconcile_neuron_counts.py`. The shared status string and the July 0s for 797 and 631 are fields those writers filled. They are bookkeeping byproducts, not a source table and not a separate data defect.

The July 0 is `insula_in_combined_n` copied out of the 27 July progress snapshot. That snapshot was built while `dataset_status_manifest.csv` still had `ion_n` 0 for 252790 and 252714. Monkey Data, the reconstruction lists, and the 462-neuron ledger stay the records. Do not audit the byproduct status column as its own finding.

## 2026-10-10 | Agent Codex | Projection maps: second inspection and additive endpoint markers

User-authorized scope: reinspect projection validity, document exact reproduction/scripts, improve endpoint indication using primary paper figures, sort/archive safely and push the reviewed branch. CM032/CM033 integration remains deferred.

- Fresh documented PowerShell procedure passed direct full-graph endpoint reconstruction and full-voxel numerical checks on all 452 NIfTIs across five existing map runs. Exact 462-source union: 429 original-end eligible and 33 unassessed. Density conversion, occupancy, geometry/units, equal-animal voxel means, identity/cohort membership, integrated lengths and per-neuron end-branch/whole-axon bounds agreed. No change to existing maps was required.
- Four additive sheets cover 15 official ARM source locations at existing X56/Y200/Z87 cuts. A fixed-size, outlined dot marks an occupied endpoint voxel centre; colour is existing equal-animal candidate-end density. NMT v2.1 T1 MRI, matched grayscale and shared colour limit; no MIP/smoothing or terminal-field acceptance. All 45 panels checked independently and all four PNGs viewed.
- Direct visual review of locally hashed Zotero Gou 2025 Figure 3 and Gao 2022 Figure 3 informs visual separation of trajectories and localized structures. Our glyphs are neither author-defined arbors nor arbor centroids; Liu limitations on image-derived arbors/varicosities remain applicable. Publisher previews remain private.
- Detailed reproduction documentation, an executable PowerShell driver, independent inspector, additive renderer and final reader are in notes/projection_map_review_round2. Five focused tests passed; nine CLI entrypoints and PowerShell syntax checked. The saved-map procedure was run end to end; optional full numerical rebuild was documented but not repeated. A relative-path bug in the new inspector was found and fixed by that procedure.
- Sorting rehashed 896 local artifacts and mapped dependencies. All 172 untracked historical PNGs had references, so source-bound originals retain paths. Two temporary paper previews and three superseded development/configuration files were archived with exact old/new hashes. Private archive is narrowly ignored; unrelated work and immutable inputs preserved. Root README links the active report and procedures.

Evidence: [round-2 index](../notes/projection_map_review_round2/README.md), [reproduction](../notes/projection_map_review_round2/reproduction.md), [final readback](../notes/projection_map_review_round2/final_readback.json). Numerical consistency does not establish registration, fine soma anatomy or biological terminal identity; authoritative transform/export-origin evidence remains unavailable.

# Projectome analysis — project note

**Purpose:** Living human-readable status for fMOST / insula projectome work. Agents **merge** updates; do not replace sections.

## Legacy overview-backed per-monkey inventory (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

Following the user's instruction to use legacy overview tools, the [per-monkey inventory](../group_analysis/evolution_20261008/inventory/legacy_overview_20261009/README.md) now reuses the original Monkey Data workbook and `build_progress_table`, joining exact monkey/fMOST identities to the complete saved inventory and existing selected ledger. It keeps atlas INS, Henry visual evidence, spatial lower bounds, legacy claims and current combined rows separate. The view includes all eight overview monkeys; the complete 49-identity catalog/channel inventory remains intact. The legacy cleanup runner was not invoked, and original workbooks, scientific outputs and unrelated work were preserved.

Independent direct-source readback verifies 72 count cells, all animal/sample identities, 32 source bindings, the 462 selected identities and eight focused regressions. The actual PNG is readable and was inspected. Fifteen source differences remain explicit: legacy reconstruction zeros for 797/252790 and 631/252714 versus saved lists of 123 and 144; 353 legacy review claims versus 306 current combined rows; and two claimed versus five verified local nominal5µm copies. The 2026-10-12 section above treats the reconciliation CSV and the July progress snapshot as generated bookkeeping. Missing local copies do not establish unavailability elsewhere. The priority without a verified local copy is 797,605,900. Henry's 261 INS rows represent 260 unique neurons; duplicated neuron114 retains its L-IDD5/L-IDM fine-label conflict. No anatomical acceptance or new cohort is inferred. Existing scientific source hashes remain unchanged; the prior delivery/document receipt retains its earlier snapshot scope. CM032/CM033 integration stays deferred.

## Projectome-first delivery; MSTIM integration deferred (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The user requested finishing without CM032/CM033 first. The [current projectome delivery](../notes/region_analysis_review_20261009/projectome_delivery_20261009/README.md) consolidates the inventory, one 462-neuron classification ledger, region/table QC, descriptive ARM NIfTIs, all six hierarchy tables, native morphology evidence and animal-aware exploratory clustering. The latest saved live suite passes 437 tests with unchanged scientific source hashes; earlier counts below are dated snapshots. MSTIM interpretation/acceptance is deferred, not a gate for this phase. Completed CM033 alignment and independently checked intermediate comparisons remain preserved; no further fMRI computation is started. The interrupted CM032 supplement stays local until reviewed. Current bindings, resolved links and exact publication/remote status are recorded separately; scientific acceptance is not inferred from computational completion.

## Completed CM033 alignment handoff verified (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

Following the user's correction, the conversation **Verify cm033 alignment and normalise** and its completed DEB report establish that the isolated D-source spatial reconstruction is complete: 19 included runs, all 7,376 frames checked, fresh EPI→native→CMT→NMT processing, and all 19 EPI and NMT mean boundary montages visually reviewed. The completed run explicitly used adaptive SPM reorientation. The earlier running/failed-handoff snapshots below are historical; Windows MATLAB recovery and the completed delivery supersede them. This is completed alignment with broad visual evidence, not an absent registration dependency.

A [fresh handoff readback](../notes/region_analysis_review_20261009/cm033_integration_followup_20261009/completed_alignment_handoff_readback_20261009.json) reconciles the actual run identities, frame totals, recorded technical/visual checks and 25 source bindings. All 19 external bindings already used by the projectome bridge/statistic chain still match their saved hashes, including the installed reference mean, native anatomy, AFNI matrix and four ANTs transforms. The [CM033 regional comparison](../notes/region_analysis_review_20261009/mstim_integration_20261009/cm033_regional_comparison/README.md) therefore already reuses this completed fresh spatial chain; alignment need not be repeated to establish these outputs. The older GLM's original payload identity remains unproven, so its separate source-frame bridge and actual estimation mask remain explicit. Broad alignment completion does not establish physical laterality, fine INS registration accuracy or new GLM readiness; the source report retains the relevant coverage, sampling and temporal limits. This update changes documentation and records a readback only; images, transforms, tables and earlier receipts are unchanged.

## Original axon end-branch maps and current CM033 bridge (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The [new follow-up](../notes/region_analysis_review_20261009/end_branch_and_mstim_followup_20261009.md) adds an explicit original end-branch trajectory measure on the unchanged 462-neuron ledger: 429 eligible, 33 NA, 67 NIfTIs and separate ARM L1–L6 matrices. Independent forward graph selection and voxel interval reconstruction verify every selected edge, matrix cell and animal/group map voxel. The fresh live suite passes 427 tests. A focused voxel-face rounding defect is repaired; the complete 7,828,761-edge real-source audit finds no allocation changes, so old whole-axon maps need no regeneration. Four actual matched-slice sheets retain full official ARM names, the same MRI cuts, readable denominator labels and explicit graph-proxy status. Passing checks do not accept biological terminal fields or soma/registration anatomy.

Source-relative end-branch profiles add feature sensitivity without a new cohort or forced cell types. Earlier source classifications, Henry evidence, original graphs, raw data and unrelated edits remain preserved. The [six-item scope audit](../notes/region_analysis_review_20261009/goal_completion_audit_20261009.md) distinguishes delivered exploratory analyses from pending CM033 integration and scientific acceptance.

The [CM033 source-frame audit](../notes/region_analysis_review_20261009/cm033_integration_followup_20261009/README.md) prepares a current-payload mean in cached SPM geometry and records unequal historical/current scaling and array values. Exact old payload identity remains unproven. The external spatial job has now exited after all 19 alignment installs: Windows MATLAB could not execute from WSL. Earlier running snapshots are superseded by the additive terminal receipt. A separate projectome-only reference-to-taskA candidate fit progresses without external edits, source-array flips or a whole-series rerun; its actual fit/QC and eventual signed-statistic/estimation-mask warp remain separate steps. Full goal status remains active. Publication is recorded only after live remote readback.

## Whole-ledger axon morphology, expanded native review and current CM033 route (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The [current follow-up](../notes/region_analysis_review_20261009/terminal_coverage_followup_20261009.md) adds a complete 462-neuron graph census: 47,044 connected axon sections and 75,625 original full-graph axon ends. All saved endpoint counts and NMT axon-labelled edge lengths reconcile; seven new tests and independent real-graph checks pass. Sections are review units, not accepted terminal arbors. Six new optical-plane cases and a passage example bring actual review to 11 individual leaves across seven animals, plus two passage locations; ending completeness and fine anatomy remain unresolved. Following the user's terminology clarification, readable labels use **axon**; the SWC numeric code 2 is explained in the [measurement guide](region_analysis_terminology.md), not used as a neuronal class.

The native-image/cluster join exposes an important missing-evidence limit: all 261 selected animal-936 neurons, including all 260 Henry visual INS neurons, lack native SWCs in the designated cache. Their native measurements remain NA; the other 201 neurons have native pairs and 184 have a cached ending location. Four new tests and independent join/group readback pass. Cache availability is confounded with animal and cannot validate the Henry-only clustering sensitivity. No label, cohort or cluster was changed.

Current CM033 sources now have a record-backed 19-run mapping, four exact full-array scanner/source correspondences and completed candidate anatomy→CMT→NMT normalization. Root inspected the forward/inverse overlays without accepting fine Ial or physical laterality. Its existing all-run spatial job is verified live; the historical left-only GLM still needs a source-frame bridge to the new anatomy. External projects were read only. [Fresh source readback](../notes/region_analysis_review_20261009/terminal_coverage_followup_readback_20261009.json) checks 814 paths and records the external progress-note change separately. Existing ARM NIfTIs and L1–L6 tables remain intact; compact outputs, review figures and hashes are [logged for publication](../notes/region_analysis_review_20261009/publication_20261009.md). Full-goal completion and scientific acceptance are not claimed.

## Local Gao/Liu Methods, native terminal assessment and updated MSTIM evidence (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The [current scope/evidence update](../notes/region_analysis_review_20261009/scope_update_20261009.md) records the user's clarification: original fMOST-to-NMT transforms are unavailable, and recovery is not required for declared template-space exploration or native-image review. Existing coordinate policy, sensitivity, uncertain labels and original inputs remain preserved. Local Gao2022/2023, Gou2025, Yufeng Liu2024 and Rui-Feng Liu2026 PDF Methods are distinguished and hash-bound; Sang Liu2024's exact PDF remains unlocated within the checked local scope, without inferred algorithm details.

The [native terminal-field candidate pilot](../notes/region_analysis_review_20261009/terminal_field_assessment_20261009/README.md) verifies all 201 available native/NMT topology pairs among the unchanged 462 selected neurons. Cached cubes cover 9,209 of 48,574 candidate leaves across 184 neurons; availability is not image acceptance. Codex actually reviewed five original endings/target sections: two branched-field morphology candidates, three simple endings, a separate passing-segment example and an unresolved block-edge case. Six focused tests and independent graph/pixel/display checks pass. Current optical-plane sheets use actual planes, with nominal sampling explicitly distinguished from optical resolution. A connected axon section within an ARM region is not automatically a terminal arbor. The remaining 457 neurons and most branches of the five cases remain unreviewed here; no whole-cohort biological terminal map or scientific acceptance is claimed.

The [CM032 record/FLASH review](../notes/region_analysis_review_20261009/mstim_source_update_20261009/cm032_site_figure_review.md) supports coarse **left Ial / left vAIC pos1, MSTIM38–41**, attributed to user/session records; no exact NMT tip is required for that coarse context. Its exact warp/coverage checks and provisional regional summaries remain valid. The [updated CM033 DEB audit](../notes/region_analysis_review_20261009/mstim_source_update_20261009/cm033_updated_debfmri_audit.md) recognizes successful scan16/39 header repairs, but finds no configured current EPI normalization, incompatible historical-GLM/current-reference affines and no current atlas-ready statistic. The all-TR3 model mixes sites; separate native left/right models are preserved and identified. External fMRI projects were read only.

The earlier completion record below is a historical pre-clarification snapshot. The full objective remains active where terminal review coverage or CM033 spatial lineage is incomplete; the unavailable fMOST transform and missing exact CM032 tip are not invented recovery gates. Source hashes, current document bindings, validation and publication are recorded in the linked current update and [publication log](../notes/region_analysis_review_20261009/publication_20261009.md).

## Full-goal audit and additional CM032 T-warp validation (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The [requirement-by-requirement completion assessment](../notes/region_analysis_review_20261009/goal_completion_20261009/README.md) independently revisits the original workstreams and refined goal. The inventory, classifications/QC, six-level ARM tables, descriptive NIfTI maps, exploratory clustering, cited methods and provisional CM032 regional comparison are delivered within their declared evidence limits. A fresh delivery recheck passes all 4,973 source bindings over 4,955 paths, current maps and saved numerical/figure receipts. Tests and executable behavior remain as validated by the passing 409-test suite. A subsequent comment-only correction accurately describes the legacy region-leaf gate, with exact executable AST equality and preserved line endings recorded separately.

An additional [CM032 T-warp check](../notes/region_analysis_review_20261009/goal_completion_20261009/cm032_t_warp_recheck/t_warp_recheck.json) closes a previously available numerical validation: all 15,974,400 T voxels match exactly, maximum difference zero; coverage and compressed file hashes also agree. Sources and external fMRI files are unchanged. This does not accept registration or site localization and does not produce a new statistic.

The full refined scientific goal remains incomplete: all 462 terminal-image review states are unresolved/not available, current fMOST export-origin/individual registration acceptance is unrecovered, CM032 lacks accepted exact NMT site/registration evidence, and no checked record supersedes CM033's upstream orientation rejection. Existing CM033 transforms are not evidence of accepted lineage. Folder/record paths for the missing evidence have been requested. The public feature branch is verified; subsequent audit updates are logged in the publication record. Earlier producer/document snapshots remain historical rather than being rewritten to imply acceptance.

## Consolidated ARM NIfTIs, six-level matrices, clustering and MSTIM (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The user requested NIfTI maps and legacy-style projection matrices/tables at multiple hierarchy levels, while reducing redundant cohorts and outputs. The current [ARM map index](../group_analysis/evolution_20261008/arm_mapping_20261009/README.md) presents one primary set of twelve group sheets using full official names and matched NMT MRI slices. Main ARM endpoint/axon NIfTIs passed complete numerical readbacks. Earlier displays remain archived local derivatives; the original runner was deliberately stopped after all seven required main stages passed, before optional extra rendering. No full optional-workflow completion is claimed.

One [462-neuron workbook and ledger](../notes/region_analysis_review_20261009/hierarchy_tables_20261009/README.md) now retain all ARM L1–L6 endpoint-count, endpoint-presence and axon-length matrices, with animal and equal-animal group summaries. Endpoint measures are eligible for 429 neurons; the remaining 33 stay NA. All 154 saved count/length maps used by the exporter reconcile against the regional tables under their original grouping. The 52 atlas-background sources remain explicit: 13 Henry coarse INS annotations from 251637 and 39 candidates. No source assignment is accepted from nearby IDs, alternative coordinates or software tests. ARM indices45/545 at L4/L5 retain explicit key-range conflicts.

The [projection-profile clustering](../notes/region_analysis_review_20261009/clustering_20261009/README.md) separates whole-axon allocation and candidate ends, preserves all unavailable assignments and reports stability/animal/coverage sensitivities. Axon profiles are computable for428/462 and endpoint profiles for425/462. The primary two-cluster axon solution closely follows source hemisphere; converting features to source-relative side markedly changes the partition and weakens stability. Endpoint cuts are unbalanced, include a one-endpoint singleton and depend strongly on animal936. These are exploratory partitions, not accepted cell types. The Henry-only sensitivity comes from one animal and supplies no cross-animal replication. The final unified software suite passes409tests, separately from saved-data and anatomical validation.

The [MSTIM integration record](../notes/region_analysis_review_20261009/mstim_integration_20261009/README.md) reproduces CM032's saved signed contrast exactly with existing transforms and uses the warped actual SPM estimation mask for common coverage. It supplies L1–L6 signed response and conditional projection summaries. Global scaling does not establish percent signal change. The verified initial transform is identity into an already EPI-aligned moving image; the earlier generic inverse-affine description is superseded. Exact stimulation coordinates, anatomical registration and subject pairing remain unresolved. CM033 remains excluded pending corrected orientation and accepted model/registration. No structure-function significance or monosynaptic claim follows.

Sources, canonical data and unrelated work are preserved. [Publication status](../notes/region_analysis_review_20261009/publication_20261009.md) and the final delivery receipt record scoped verification and remote publication; earlier dated counts below remain historical records.

## Region/table repairs, readable terms and ARM-only maps (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The [region/table review](../notes/region_analysis_review_20261009/README.md) inventories 2,475 files, 999 workbook sheets and 35,073,352 CSV rows, with independent source readback. The current 353-neuron harmonized workbook has exact composite identities and matching eight-sheet membership; its four length/strength comparisons pass. Verified historical defects include 523's sum-of-logs error and duplicated unknown-side partitions, plus duplicate total columns in another export. Five [isolated diagnostic derivatives](../notes/region_analysis_review_20261009/table_audit/corrected_diagnostics_20261009/correction_provenance.json) correct those views while preserving original workbooks and the canonical cohort. Historical retained1164.580 and fresh current-rule1156.749 remain distinct source-lineage evidence.

Applied software repairs cover lossless dataframe/CSV/XLSX reload, exact SampleID/neuron identity, cortical/subcortical target namespaces, log-after-aggregation, unknown laterality, hierarchy APIs, iterative deep-tree traversal, formulas/styles preservation and source-unit plot labels. Combined exports now fail on missing quantitative sheets or identities and publish without overwrite; coordinate comparisons locate the structural root, and malformed atlas keys fail explicitly. [The final live suite](../notes/region_analysis_review_20261009/validated_repairs/live_suite.json) records the current count and import bindings. All 63 audited R/Rmd sources and 417 chunks parse; live F6 selector regressions reproduce the established separate presence/magnitude q<0.05 workflow without recomputing p-values. Earlier pending-integration/R-unavailable/F6-choice statements are superseded by these live receipts.

The user requested full ARM labels in NMT maps, without other atlases. Previous HumanINS/G/Candidate row names described selection strata; they must not serve as atlas parcel names. The new [ARM-only source manifests](../group_analysis/evolution_20261008/projection_inputs/arm_labels_20261009/README.md) preserve the same 436 main plus26 preview identities across eight animals, while direct ARM6 roots define the primary groups. All462 source/name/hash bindings agree independently:410 mapped and52 explicit background. Full ARM names retain C/S domain and side; Henry/coarse/candidate fields remain provenance. **Henry's annotation sheet applies only to251637 / animal936.** G is gustatory cortex in the ARM key, not a new insular parcel. No separate atlas file or manual fine-parcel crosswalk supplies these new map names. The retained rint policy differs from half-open at one same-label boundary voxel; published-origin sensitivity changes60/462 labels. Registration/origin acceptance remains unresolved.

The [measurement/script guide](region_analysis_terminology.md) separates candidate axon ends, retained reconstruction lengths, endpoint-target region counts, source units, normalization and three different laterality formulas. New ARM-only figures use full key names, exact reviewed sources and shared NMT MRI slices. Prior maps and figures remain historical derivatives. Biological terminal fields, fine anatomy, valid animal-level inference and accepted CM032/CM033 registration/contrast lineage remain separate gates.

The user authorized logging and push. [Publication status](../notes/region_analysis_review_20261009/publication_20261009.md) records scoped commits, file hashes, credential scanning and live remote verification. Scientific volumes and large per-node endpoint ledgers remain local with published hashes/reproduction commands; unrelated journals/configuration and scratch work remain preserved. No canonical promotion or scientific acceptance follows from software checks.

## Cross-monkey descriptive maps delivered (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

On `codex/insula-pipeline-evolution-20261008`, [462 distinct neurons across eight monkeys](../group_analysis/evolution_20261008/reports/evolution_status_20261009.md) now have candidate-endpoint and complementary all-axon maps. The main 436 are partitioned into 260 Henry coarse HumanINS, 89 atlas-only INS, 63 folded candidates and 24 G; 26 additional Unknown/near-INS candidates are previewed separately with no overlap or new anatomical acceptance. Sample 250432 remains unaggregated because its animal identity is unbound. Original fine labels, canonical tables, source data and unrelated work are preserved.

Independent readbacks pass all 245 saved maps, their source identities, complete voxels, region summaries, hemispheres, denominators and equal-animal means. Endpoint denominators are 403/436 main and 26/26 preview; the 33 main neurons lacking type-2 leaves are unassessed. The [current figure guide](../group_analysis/evolution_20261008/figures/multimonkey_coarse_20261009_layout-v2/README.md) indexes matching NMT MRI/map slices with common cuts, replacing the white depth-MIP background for inspection. All 283 tests pass. Full numeric graph equality resolves the earlier 306 byte-difference groups; nearest-anchor screening now excludes self/alternative-origin anchors, leaving a corrected 559-entry queue. Both discovery and refinement require explicit geometry/reference paths without raw fallback, with independent agreement on 1,223 historical source identities.

The [reproduction workflow](../group_analysis/evolution_20261008/reports/mapping_workflow_20261009.md) and per-run provenance record the public commands, hashes, parameters and versions. Graph endpoints are reconstruction candidates, not verified terminal arbors, boutons or synapses. Export-origin/transform lineage, fine parcel crosswalks, native/terminal review and current MSTIM acceptance remain explicit dependencies. CM032's reference payload/grid match NMT, but its subject-registration receipt is still needed; CM033 lacks an accepted current NMT result. No t-map or anatomical/stimulation association is claimed. Earlier dated sections remain historical scope records.

## Coarse INS review and cross-monkey mapping extension (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The user clarified that Henry's annotations came from visual checks of wide-field neuron outputs and requested a coarse scope so Unknown/PrCO neurons near INS can be recovered where evidence supports it. The unchanged Henry workbook has 261 INS annotation rows / 260 distinct neurons, including 35 rows in `Region_CR_PrCO` and 14 in `Region_Unknown_0` retrieval folders. Preserve these actual human coarse INS decisions; an unresolved fine parcel or conflicting warped-atlas label does not erase them. The 832 bulk image outputs are source-verified image products, not 832 completed human reviews. New review separates coarse INS, adjacent cortex, WM/boundary uncertainty and unresolved cases. Nearby neuron IDs guide retrieval only. Compare native tissue/soma evidence with warped soma positions and actual NMT tissue classes; atlas background alone is not WM.

The user also requested maps from more neurons across subject monkeys. The [refined goal](../group_analysis/evolution_20261008/terminal_projection_goal_20261008.md) now permits descriptive cross-monkey endpoint-candidate and complementary all-axon maps under the declared, still unaccepted export-origin convention. Human INS, atlas-only INS and spatial candidates remain distinguishable; exact neuron and animal identities, source-graph selection, selected/computable denominators and missing coverage remain explicit. No canonical promotion, fine-parcel acceptance, reviewed biological terminal map or t-map is implied. Earlier dated Methods-review statements below describe the scope at that time.

## Original Methods review and coordinate gate (2026-10-09)

**Agent: Codex | Date: 2026-10-09 (Asia/Shanghai)**

The user requested careful review of fundamental papers in Zotero. The [scientific basis and decisions](../group_analysis/evolution_20261008/references/scientific_basis_20261009.md) now link original full Methods for fMOST registration/arbor segmentation, insula cytoarchitecture/tracing, NMT hierarchy and multimodal comparison. Paper statements, deposited code and project adaptations are distinguished, with citation/attachment keys, hashes, section/page anchors and limitations. Full paper contents remain in temporary storage and Zotero is unchanged.

Gou 2025 supports registration of the raw fMOST sample to NMT; deposited code separately transforms SWC points. The current IONDATA export's exact transform and coordinate origin are still unbound. Its published edge-origin convention changes **227/1,912 own-root labels** in a controlled comparison on the same local ARM6; hemisphere remains unchanged. The [all-neuron soma audit](../group_analysis/evolution_20261008/atlas_locations/soma_audit_20261009/delivery_readback_20261009.md) retains all **8,746 identities**, **2,480 files / 1,912 covered neurons**, **6,834 missing local SWCs**, and all original/manual/portal/direct-lookup channels. The [origin addendum](../group_analysis/evolution_20261008/atlas_locations/soma_audit_20261009/coordinate_origin_uncertainty_20261009.md) records three coordinate policies without changing sources, labels, maps or cohort membership. 112's R-IDM and 114's provisional R-IDM remain as reviewed decisions.

Terminal arbors/fields supported by morphology and source-image review remain the biological priority. Graph leaves are reconstruction diagnostics, not boutons or synapses. Gou's Methods specifies Ward dendrogram linkage, while the inspected deposited code uses average linkage; model/version/feature dependencies require reconciliation before claiming reproduction. Fine histological IDM/IDD5 assignments also cannot be accepted from the coarse ARM `Ia/Id` label alone. The [refined goal](../group_analysis/evolution_20261008/terminal_projection_goal_20261008.md) incorporates these findings. No real candidate-endpoint mapping run was initiated during this Methods review.

Verified software corrections remain separate: the [folded discovery-rule audit](../group_analysis/evolution_20261008/validation/discovery_geometry_rule_20261009.md) agrees independently on all 1,223 historical identities; the legacy Known/Unresolved report now correctly handles two `Out_of_Bounds` target entries without reclassifying neurons. All 32 existing length maps pass the [hardened complete readback](../group_analysis/evolution_20261008/projection_maps/curated_reference_review_20261009_v2/projection_run_readback.json). The earlier 161-test suite is dated evidence; subsequent focused checks and independent endpoint-readback hardening are additional work, not a declaration of scientific acceptance. Current source registration, fine anatomy, biological terminal/truncation review, cohort freeze and CM032/CM033 readiness remain unresolved.

## Active evolution goal (2026-10-08; terminal sites prioritized)

**Agent: Codex | Date: 2026-10-08 (Asia/Shanghai)**

The active new branch is `codex/insula-pipeline-evolution-20261008`, based on `78008cb`, with inherited edits and original data preserved. The user has refined the goal to prioritize **terminal sites and terminal fields**, retaining axon trajectories as a complementary measure. The [refined goal](../group_analysis/evolution_20261008/terminal_projection_goal_20261008.md) preserves the baseline, complete monkey/dataset inventory, 251637 candidate rule, region QC, incremental implementation and CM032/CM033 MSTIM workstreams. It distinguishes reconstruction leaves from reviewed biological terminals and from boutons/synapses.

The initial descriptive pilot is **all type-2 axon edge length**, averaged within animal/source subregion and divided by voxel volume for density, on the pinned skull-stripped symmetric NMT v2.1 MRI grid (0.25 mm). It includes 260 neurons from one animal and eight declared source subregions; all 32 saved maps passed independent complete pixel/geometry/aggregation readback. The 161-test software suite passed. No terminal-site detector, inferential t map, registration acceptance or cohort promotion is established. Its original MIP MRI background takes the brightest voxel through depth, explaining the white flattened appearance. New [matched MRI/map slices](../group_analysis/evolution_20261008/projection_maps/curated_reference_matched_slices_20261008/matched_slices_provenance.json) preserve the maps and original figures, use shared grayscale/color windows, and disclose each selected cut.

The [260-source leaf census](../group_analysis/evolution_20261008/validation/terminal_leaf_source_audit_20261008.json) verifies 27,020 type-2 leaves, separate from dendritic and unresolved-type leaves. Existing `Terminal_Count` represents distinct all-compartment target regions, not axonal endpoint abundance. The [terminal methods plan](../group_analysis/evolution_20261008/references/terminal_site_measurement_plan_20261008.md) requires full-graph endpoint identities, truncation/coverage review and reviewed target-local arbors before biological terminal interpretation. The legacy treatment of `Out_of_Bounds` as a known target remains a focused reporting defect to correct.

The [evolution evidence index](../group_analysis/evolution_20261008/README.md) links the current 47-portal-ID / 49-inventory-ID / 8,746-neuron-identity audit, exact source manifests, map readback, verified Zotero methods and MSTIM readiness. Current subject-registration acceptance remains a gate even where actual NMT reference pixels and geometry match. Earlier dated sections below retain their recorded scope; the review branch named in their snapshot is historical.

## Status snapshot (2026-10-08; software/output review complete; scientific acceptance pending)

**Agent: Codex | Date: 2026-10-08 (Asia/Shanghai)**

| | |
|---|---|
| **Now** | Persisted canonical harmonized cohort: **353**, L:R **155:198**, six contributing samples. Canonical raw combined table and global FNT remain **306**. Separate Phase 0 staging: **420**, L:R **188:232**, nine contributing samples, **67 added / 0 removed** versus harmonized canonical. Review branch: `codex/fmost-methods-review-20261002`; membership is not promoted by image production. |
| **Visual review** | Current manifest: **832 identities across nine monkeys**, comprising **301 copied-CH1 identities** and **531 derived-context candidates**. Full Soma source-pixel audit passed: **782 complete, 28 partial-neighbor, 20 center-unavailable and two own-SWC-unavailable** outcomes. Full regional scope is terminal: **528 usable fields verified** (**60 complete, 468 partial**) and **three explicit own-root 404 failures**. Full copied-TIFF verification passed all **301 identities**: **299 contexts match every saved source voxel**, with two explicit own-SWC failures; **1,913,600,000 voxels** compared and **13,802,521,121 source bytes** read. All source jobs and the regional watcher have exited. All **20 earlier missing Soma centers** are reconciled: seventeen have source-verified copied contexts and three retain dated root failures; no regional root recovery or Soma regeneration is required. Current review outputs contain **827 usable contexts** and **810 usable Soma packages**. Fresh CSV/XLSX and nine-page gallery readback passed all 832 identities, preserving human annotations, exact staging provenance and canonical inputs. Final local integrity passed all **85,105 bound files / 379,262,869,363 bytes**, with zero failures; PID **24148** has exited. Region software readback passes 1,912 distinct neurons and eleven rebuilt subtables. Historical exports retain two manual-label conflicts; the user confirmed anatomical R for 251637/112 and /114 in NeuronView on 2026-10-08. |
| **Native raw graphs** | Full 832-identity local audit passed: **830 available own-source SWCs**, **16,929,320 nodes**, and two explicit own-SWC-unavailable outcomes. Strict ID/parent/cycle/root/finite-coordinate validation and raw-hash agreement with the full soma audit passed. Structural validity does not establish tracing completeness or anatomical acceptance. |
| **Code and methods evidence** | Recorded visual/exporter/resource suite: **108 tests passed**; exporter, manifest-test and table-refresh hashes still match that recorded validation. Clustering/SWC evidence remains the separate **33 focused tests and six exploratory CLI runs**. Methods note covers **29 primary/official references**, including **eight Zotero indexed-PDF method checks**. Neither these software checks nor the exploratory runs establish an accepted cluster count. |
| **Next** | Reconcile the preserved L prefixes for 251637/112 and /114 with the user-confirmed R hemisphere in explicitly reviewed derivatives; validate 114's provisional user-selected IDM parcel and review the flagged native section crop. Scientific follow-up remains review/freeze of anatomy and membership, reconciliation of raw/harmonized inputs, and FNT rebuild for the exact accepted cohort before morphology/projection comparisons with explicit representations and animal sensitivity. |
| **Scientific limits** | No validated subtype count. Existing FNT is from an older cohort; staging includes **17 distant coordinate rescues** and **27 ambiguous harmonizations** awaiting scientific review. Broader source calibration/orientation and fine native tissue architecture remain unverified; the user's NeuronView confirmation resolves hemisphere specifically for 251637/112 and /114. Partial/missing source coverage remains explicit in verified fields. Animal/injection imbalance and transform/tracing provenance limit inference; software verification does not establish anatomical acceptance. |

The September 26 snapshot recorded geometry, BH ranking, Ig mapping and ingest as pending. Commits through `78008cb` implement those software changes; anatomical acceptance and cohort promotion remain pending. The early October 2 review used the saved September 28 portal refresh of 46 samples. Later October 2 live snapshots cover all nine new samples: 27 successful requests and 1,922 portal neurons. That later evidence is saved under `notes/bulk_visual_review_20261002/portal_snapshot/`; it does not promote new candidates into the canonical cohort.

Current bulk evidence: `group_analysis/visual_review_20261002/manifest/identity_manifest.csv` (SHA-256 `7a3b3b77f413220993716dfaab07cfdff2840ab8ccf03fb972348854966659de`), `notes/bulk_visual_review_20261002/all_soma_source_pixel_readback_20261003.json`, `copied_context_package_readback_20261003.json`, `terminal_regional_scope_readback_20261004.json`, `copied_context_source_pixel_readback_20261003.json` and `excel_limit_validation_20261003.json`. These are component-specific evidence; all bulk source/integrity gates have passed. The additional region software/export audit has passed; anatomical acceptance remains separate. Earlier dated counts below retain their historical scope.

**Related:** multimodal opto living note → `D:/multimodal_fmri/docs/project_note.md`  
**Env (cross-modal):** prefer `multimodal_ins_win` for new shared scripts; `projectome` env still OK for projectome-only work.

### Known source TIFF defect: 252384 overview sections (2026-10-08; OPEN)

**Agent: Codex | Date: 2026-10-08 (Asia/Shanghai)**

**Confirmed defect in stored resampled overview pixels:** sections **12461-12464** show abrupt horizontal seams and displaced tissue strips. The central section used for the **252384/003.swc** locator is **12464**. Its apparent outside-brain marker placement cannot be used to accept a soma region or coordinate rescue. The exact affected TIFF is:

```text
\\10.102.8.200\microscopy_data\fMOST\5micron_datasets\252384_CH1_resample\resample_5um\252384_12464_CH1_resample.tif
```

The ten inspected sections are 12459-12468; 12459-12460 and 12465-12468 appear substantially more continuous. This is a targeted finding, not an audit of every TIFF in the dataset. Section 12464 is a single-page, 16-bit unsigned, LZW-compressed image of **16,266 x 10,653 pixels**, **27,764,445 bytes**, SHA-256 `3c183670016158cde76ec4a62fdb8cc53e78e3945504944ce643494068961621`. Independent tifffile/imagecodecs and Pillow readers produced identical decoded arrays, without decoding errors; all 333 compressed segments lie within the file. The observed defect is present before plotting, with no detected decoder/truncation explanation. The upstream acquisition, stitching, resampling or export cause remains unresolved.

**Review consequence:** flag this single-section locator as **unsuitable for anatomical placement review**. A multi-section MIP can conceal the discontinuities and is not a repair or registration validation. `context_complete=true` means requested files loaded, not that stitching/tissue coverage passed. No source TIFF, SWC coordinates, original bulk image, region assignment or cohort membership was changed. Correct native-to-overview alignment remains unverified; repairing or replacing the affected overview requires source-provenance review first.

Evidence: [unmarked TIFF preview](../notes/visual_toolkit_native_style_20261008/sample-252384_section-12464_desc-unmarkedOverview_display.png), [ten individual sections](../notes/visual_toolkit_native_style_20261008/sample-252384_neuron-003_desc-individualSections_alignmentQC.png), [independent decoding check](../notes/visual_toolkit_native_style_20261008/section-12464_independent_decode_check.json). The inline preview is contrast-adjusted and downsampled only; original TIFF bytes are unchanged. The pre-edit note and scoped rollback manifest are under `notes/visual_toolkit_native_style_20261008/tiff_bug_note_rollback/`.

### Native toolkit presentation and locator review (2026-10-08)

The user prefers the original two primary views: grayscale high-resolution soma and green wide-field MIP with highlighted traces. Additional atlas, orthogonal and locator QC panels remain supplementary. The public toolkit's added orientation subtitle was removed to restore its original title; acquisition, crop geometry and coordinate fixes were retained. The GUI source was not changed. The new offline `main_scripts/render_cached_toolkit_pair.py` calls the existing public plot methods on saved own-source crops and writes to a separate, previously nonexistent output folder.

Three actual pairs were rendered and all six PNGs visually inspected: **252384/003, 252527/058 and 252383/001**, in [the native-style preview gallery](../group_analysis/visual_review_native_style_20261008/index.html). The first two retain genuine copied LowRes context. For 252383/001, the wider field is explicitly `DerivedContext`, assembled from its own high-resolution tiles, with partial coverage clearly labelled. This optional batch fallback is not a new GUI control or a substitute whole-section acquisition; its nominal XY spacing is 5.2 um, and missing tiles remain explicit. The existing 832-identity bulk images were not overwritten or fully rerendered.

For **252384/003**, original and current toolkit arithmetic produce the same XY crop origin and soma point; no new XY shift was detected. At identical coordinates, the single section 12464 appears nearly blank around the marker, while the MIP of the ten acquired sections 12459-12468 shows fluorescent structure there. The original-style local context MIP also shows fluorescent processes beneath the SWC overlay. This supports local correspondence and demonstrates a projection/source-content contribution to the apparent placement, but does not establish a tissue boundary, physical registration or anatomical laterality. The raw-SWC-to-overview shared-origin/axes assumption remains unverified. Earlier low-signal/source-gap explanations alone do not prove correct mapping; no soma coordinate was moved.

The [supplementary comparison](../notes/visual_toolkit_native_style_20261008/sample-252384_neuron-003_desc-sectionVsMIP_alignmentQC.png) uses max pooling solely for diagnostic display and does not change the toolkit's primary style. Focused checks passed **17 image-loader and six export/provenance tests**. Preview inputs and outputs are hash-bound; scoped pre-edit copies and rollback metadata are under `notes/visual_toolkit_native_style_20261008/rollback/`. Original source crops, SWCs, annotations and cohort membership are preserved.

**Subsequent individual-section inspection:** all ten recorded TIFFs were reread with matching whole-file hashes and shown at a shared display scale. **12461-12464 show abrupt strip displacement/seams**, including the locator's central section **12464**; 12459-12460 and 12465-12468 appear substantially more spatially continuous. The problematic structure is present in the TIFFs before plotting. The exact upstream stitching/resampling/export cause is unverified. The MIP hides some discontinuities and must not be treated as registration validation. The earlier inference from signal under its marker was too reassuring. **252384/003's single-section locator is unsuitable for anatomical placement review**, and its native-to-overview alignment remains unresolved. `context_complete=true` records that all requested files loaded, not valid stitching or tissue coverage. See [individual-section QC](../notes/visual_toolkit_native_style_20261008/sample-252384_neuron-003_desc-individualSections_alignmentQC.png). No source repair, coordinate shift, rescue acceptance or original bulk-image replacement was applied.

### Provisional IDM assignment for 251637/114 (2026-10-08)

**Agent: Codex | Date: 2026-10-08 (Asia/Shanghai)**

Following the hemisphere confirmation, the user instructed: "make it IDM first,". The current working assignment for **251637/114.swc is R-IDM, layer 3**, with **IDM provisional by user decision**. Both original Henry rows (L-IDD5 and L-IDM) remain preserved; the duplicate has not been reassigned to 115. **112.swc also uses R-IDM**, retaining its supplied IDM parcel and correcting only its confirmed hemisphere.

The [reviewed assignment record](../notes/region_analysis_review_20261004/case_112_114_20261004/idm_assignment_20261008/reviewed_soma_assignments.json) was applied through the existing `PopulationRegionAnalysis.apply_soma_labels` interface to both own cached atlas SWCs. Fresh isolated JSON results and saved readback pass: **both R-IDM / R / ITi, zero hemisphere conflicts**, with dependent hierarchy and laterality recomputed. This validates application of the decision, not independent parcel anatomy. Original Henry workbook and SWC hashes are unchanged; existing workbooks, bulk figures and production code were not replaced. Exact pre-edit note copies and a hash manifest are retained in this assignment folder's `note_rollback/` directory.

The earlier confirmation entry below records the state before this provisional parcel choice; the current working label is now IDM, while final anatomical parcel validation remains open.

### Human NeuronView confirmation of 251637/112 and /114 (2026-10-08)

**Agent: Codex | Date: 2026-10-08 (Asia/Shanghai)**

The user directly checked **251637/112.swc and 251637/114.swc in NeuronView and confirmed that both are anatomically right (R)**: "confirmed, those two are indeed on the right, as I checked using neuronview". This resolves the hemisphere question for these two neurons and identifies their supplied manual L prefixes as incorrect. It agrees with the atlas-root and native-control evidence recorded on October 4. The inspection is user-reported; Codex has not repeated a NeuronView inspection.

**114's IDD5-versus-IDM parcel annotation remains unresolved.** Its two Henry rows must not be silently reassigned to 115. Original Henry workbooks, source images, production code and existing derived tables are unchanged by this confirmation. The October 4 isolated derivatives still contain the original L labels and Unknown/Unclassified results; those historical outputs have not been regenerated. This two-neuron confirmation does not establish global acquisition calibration, registration accuracy, fine parcel identity or cohort acceptance.

The [dated human confirmation](../notes/region_analysis_review_20261004/case_112_114_20261004/human_laterality_confirmation_20261008.json) preserves the source statement and scope. The [case record](../notes/region_analysis_review_20261004/case_112_114_20261004/README.md) now distinguishes confirmed hemisphere from the unresolved parcel. Pre-edit copies of the three updated notes and a hash manifest are retained in the case's `confirmation_20261008_rollback/` folder. Earlier dated conclusions below retain their historical scope.

### Targeted native check of 251637/112 and /114 (2026-10-04 08:22)

**Agent: Codex | Date: 2026-10-04 08:22 (Asia/Shanghai)**

Fresh server atlas graphs match the cached sources for both historical conflicts. Direct native full-section, high-resolution soma and public-style wide-field checks place both somata on viewer-left, in the same displayed hemisphere as same-sample agreeing Henry-R control 111; Henry-L control 422 lies on viewer-right. The original March bulk views were also inspected, and both regenerated soma NIfTIs match every original voxel. Original lab/repository Henry workbooks are byte-identical; all thirty source workbooks checked remain unchanged.

Across Henry's full sheet, **293/295 distinct neurons agree with the official atlas hemisphere**; only 112/114 conflict. Adjacent 110/111/113/116 are all annotated R with nearby R roots. **Evidence favors localized manual L-prefix errors and R hemisphere for 112/114**, conditional on the supplied atlas and the other human annotations. Original labels remain preserved; isolated outputs still flag the conflicts rather than silently correcting accepted data. No independent acquisition-orientation certificate or source registration transform was recovered.

114 is entered twice (L-IDD5 and L-IDM, both layer 3), and 115 has no entry. The existing Henry-layer merge already documents its duplicate-selection policy; region identity remains unresolved and the second entry must not automatically be reassigned to 115. Detailed case sources, exact Excel rows, original/current figures and hash-bound readbacks: [112/114 targeted review](../notes/region_analysis_review_20261004/case_112_114_20261004/README.md). This check changed no production code or original annotations.

### Completed region software and visual review (2026-10-04 07:40)

**Agent: Codex | Date: 2026-10-04 07:40 (Asia/Shanghai)**

The public step1 path completed isolated real-data exports for **1,483 cached atlas-space sources** and **127 recovered own-sample atlas-space sources**. Recovery retained the original missing-source inventory and verified each sample's endpoint against a known cached graph. The existing regeneration path produced a fresh **562-neuron 251637 master and eleven subtables**, preserving all historical template memberships. Independent saved-output readback passes **1,912 distinct neurons / 2,172 export rows** with **zero failures**, zero changed bound SWCs and zero changed protected inputs. The overlap of 260 neurons between the cached and full master batches is counted once in the distinct-neuron total.

The checks cover full-precision roots, atlas soma/endpoint lookup, official hemisphere-mask semantics, label conflicts, declared neuron-type rules, parent-child lengths, parent-voxel projection allocation, hierarchy labels, ipsi/contra/unknown lengths, finest projection/log-strength matrices and cross-sheet types. Every rebuilt subtable sheet matches the corresponding fresh-master subset. All **seven baseline rounding-boundary rows** (five new-monkey rows and two older-table instances) were reconciled against source roots, with **zero direct atlas soma-label changes**. Initial checker findings came from vector NumPy rounding versus the existing scalar Python per-edge rounding; production length policy was retained and the corrected independent checker passed. Original findings remain in the dated batch reports and final report.

The official hemisphere reference is wired into the existing editable step1 script. Manual soma labels and their sources are retained alongside automatic lookup. All twelve April manual type-correction cases were reconciled: ten recompute as ITi; **251637/112 and /114** retain manual **L-IDM / L-IDD5**, conflict with their atlas-space R roots, and resolve to **Unknown / Unclassified** in the new derivatives. Their ipsi/contra classification is withheld and unknown-side lengths remain explicit. Original accepted workbooks are unchanged; these conflicts still require annotation/native/transform reconciliation.

Actual visual inspection covered eleven atlas example/conflict figures and **all seventeen native locator pages / 299 available full-section locators** across the four copied samples. Atlas-L crops appear on viewer-right and atlas-R on viewer-left in these native locators, without obvious relative-side contradiction. **252384/003** has a marked crop in/adjacent to a blank rectangular section area and needs local tissue review. This is locator-level inspection, not high-resolution inspection of every soma/trace or absolute-orientation acceptance.

**Rendering distinction:** the GUI source is unchanged, but its shared toolkit has substantive geometry, spacing/sign, clipping, missing-source and provenance changes. The public soma/wide-field styles remain present; a saved actual 252385/050 pair was rendered through those public methods and visually inspected. The October batch uses custom panels, so its style is not identical to the public toolkit/GUI. Atlas and locator sheets are supplementary checking figures. Existing bulk images were not overwritten during this review. See [visual methods and style](../notes/region_analysis_review_20261004/visual_methods_and_style.md).

**Sixteen region tests pass**, including real XLSX export readback. Seven pre-review production snapshots and the scoped rollback patch are saved; reverse-apply dry-run passes, preserving inherited population/regenerator edits. New reports/modules are separately identifiable. No commit, push, cohort promotion or accepted K was made.

Evidence: [region review](../notes/region_analysis_review_20261004/README.md), `final_actual_region_readback.json` (SHA-256 `0dc02acaaf1a95eeb7db064759ad151217ad89aebecb6862aed614a1cc2e50b7`), `final_boundary_and_manual_cases.json`, `native_contact_sheet_visual_readback.json`, `historical_notes_readback.json`, and `region_unittest_20261004.log`. Native calibration/orientation, registration accuracy, fine region boundaries, membership acceptance and biological cluster count remain scientific follow-up.

### Region and visual laterality audit (2026-10-04 07:01)

**Agent: Codex | Date: 2026-10-04 07:01 (Asia/Shanghai)**

Read-only soma-label verification checked **1,743 rows** in eleven workbooks, including **1,223 rows across all nine new-monkey step-1 tables**. Direct soma labels match the current ARM level-6 lookup at persisted voxel coordinates; five new-monkey rows on rounding boundaries still need full-precision source-root checks. The bundled official ARM and analysis ARM level 6 are voxel-for-voxel equal. The official NMT hemisphere masks and all references share the same grid.

The mask audit checked **1,483 rows** (nine monkey tables plus the regenerated 251637 inferred table): **two refined-label versus mask conflicts**, and **zero stored-side versus mask conflicts**. Actual visual inspection covered **11 corrected figures**: orthogonal L/R/Unknown example slices for each monkey plus soma/all-endpoint panels for 251637 **112.swc / 114.swc**. Both problem-neuron cached atlas-space somata and endpoint projections lie on the **right** side; the refined labels **L-IDM / L-IDD5** conflict. The historical L-to-R drift alone does not prove that R was a bug. Keep this conflict explicit until refined-label and native/transform provenance are reconciled. A first palette error was detected and corrected: the actual NMT mask semantics are **1=R, 2=L**.

Code changes recognize refined side prefixes consistently, remove sample-median side inference, validate optional reference provenance/index alignment, flag reference conflicts, preserve outside-atlas terminal targets, generate missing soma/terminal hierarchy columns and enable isolated local-source population reruns. **11 new regression tests passed**, including actual XLSX export readback. These are additional checks, distinct from the previous visual/clustering test scopes. Production wiring of the official reference and complete real-data export verification remain pending.

Full report and exact source/figure hashes: [region/laterality audit](../notes/region_analysis_review_20261004/README.md). A scoped rollback patch and five pre-review source snapshots are saved; reverse-apply dry-run passed while preserving earlier population edits. Canonical/accepted workbooks remain untouched, and no publication occurred.

### Copied-source and final missing-center gates passed (2026-10-04 06:42)

**Agent: Codex | Date: 2026-10-04 06:42 (Asia/Shanghai)**

`copied_context_source_pixel_readback_20261003.json` passes all 301 copied identities: 299 own-CH1 contexts match all 1,913,600,000 saved voxels, and two own-SWC-unavailable identities remain explicit. The verifier read 13,802,521,121 source bytes and retained TIFF-prefix/compressed-segment hashes with stable source size/mtime and full ROI coverage. It does not claim whole-file source TIFF hashes or anatomical calibration. Source report SHA-256: `35f5c7023c8d368d9f378612082e175f1e689cdb09b11cf2d6d6aeb809b9d130`. Queue and verifier have exited successfully.

`terminal_missing_center_reconciliation_20261004.json` passes all twenty earlier missing Soma centers: seventeen 252385 identities have source-verified copied contexts; three 252718 identities retain their own recorded regional root 404s. No root recovery was observed in the completed regional reports, and no Soma regeneration is required. This is dated local evidence, without a global source re-probe. Report SHA-256: `9ad2a8749b7d4d78630d083706a0c104f6dc5f0c98765c211fd8a7abc94873e2`.

The 06:38 full table/gallery refresh passes all 832 identities, all nine sample pages, 528 regional field exposures, CSV/XLSX equality, all manifest fields, preserved human annotations and five lossless diagnostic sidecars. All 160 staging-origin records match: the scalar harmonized origin is preserved separately from the composite harmonized-plus-earlier-recovery lineage. The existing table content was not flattened. Refresh report SHA-256: `ad2d335a81fd3012e6d2f4763ad15c09e6dde2269be5ee36d938548311ca640a`; CSV SHA-256: `f3897d2e069ae1ce29a90bb6d9cc08371761829316ade504d38dc6f71855840b`; XLSX SHA-256: `f136a57fc0c0118cd51f8bc6fafae5c0cbb4074f0cf3ea3793a9eb303952b716`. Worker exit evidence comes from the actual terminal ledgers/process checks; the older refresh helper retains a conservative worker-may-be-running metadata flag.

`final_verifier_code_bindings_20261004.json` confirms current Soma, local copied-context and copied-source verifier implementations match their passed audit code hashes. The final local integrity worker PID24148 is now rehashing 85,105 bound local files totaling 379,262,869,363 bytes, including cached source cubes, raw SWCs, images/masks, phase audits, tables/gallery, ten staging sources and six clustering-run inputs. Overall software/output completion is not yet claimed. Anatomy, fine cytoarchitecture, accepted cluster count and cohort promotion remain separate scientific gates.

### Full regional scope verified (2026-10-04 06:28)

**Agent: Codex | Date: 2026-10-04 06:28 (Asia/Shanghai)**

Run `d93cc551074743e291f4229543b0d888` is `terminal_scope_attempted` with no budget stop: all 531 selected identities are processed. The producer and watcher have exited, and final watcher verification covers the exact 528 usable UID set. `notes/bulk_visual_review_20261002/terminal_regional_scope_readback_20261004.json` binds current manifest, terminal ledger, final watcher, regional summary and five fresh `terminal_sample_*_regional_readback_20261004.json` reports. These readbacks recheck 6,870 local artifact hashes and phase-audit bindings without source-pixel recomputation or server requests. Earlier dated sample reports are preserved.

| Sample | Selected | Complete-source contexts | Partial-source contexts | Own-root unavailable |
|---|---:|---:|---:|---:|
| 250432 | 108 | 4 | 104 | 0 |
| 251730 | 117 | 47 | 70 | 0 |
| 252383 | 104 | 0 | 104 | 0 |
| 252718 | 89 | 1 | 85 | 3 |
| 252790 | 113 | 8 | 105 | 0 |
| Total | 531 | 60 | 468 | 3 |

Terminal scope report SHA-256: `319ab18e202d8ce6eb7467d7fb86026bffc40708d637cb5f6d0f8b15bc64c6c2`; final regional summary SHA-256: `5d6b3ac34cc1557000e260b87c959e34f7f4bdeebd68fb1351918781cd4388de`. Usable fields retain acquired roots, requested 4 x 4 mm x 30 um fields and zero unattempted tiles. The three 252718 own-root 404 failures retain 323 gated nonroot tiles each and are excluded from image-validation passes. Dated failures do not establish permanent source absence or anatomical acceptance.

Copied-TIFF verifier PID27664 is live: 91/301 identities checked at 06:28, no failures. Full copied-source equivalence, terminal reconciliation of the 20 earlier missing Soma centers and final all-nine component/table/gallery/provenance checks remain open. The full goal is not yet complete.

### Full sample 250432 regional set verified (2026-10-04 02:10)

`notes/bulk_visual_review_20261002/all_250432_regional_milestone_20261004.json` verifies all 108 selected identities against the current manifest, run ledger and passing regional summary. All fields request 4 x 4 mm x 30 um, have acquired roots, and have zero unattempted tiles. Outcomes are four complete-source contexts and 104 partial-source contexts. The readback rehashes 1,404 current local raw/report/image/metadata artifacts and checks all three passing phase-audit bindings per UID. It does not recompute source pixels or make server requests; source, mask and panel validation remains the evidence in those bound phase audits. Partial coverage and missing tiles remain explicit, with no borrowed sample, NMT substitution, anatomical acceptance or cohort promotion.

The source run remains active for the full 531 scope. Current processed counts by sample at 02:07 are 250432 108/108, 251730 84/117, 252383 45/104, 252718 49/89 and 252790 113/113. Remaining production, the queued copied-TIFF source-pixel audit, terminal missing-soma-center reconciliation and final all-component checks remain open.

### Full sample 252383 regional set verified (2026-10-04 04:07)

**Agent: Codex | Date: 2026-10-04 04:07 (Asia/Shanghai)**

`notes/bulk_visual_review_20261002/all_252383_regional_milestone_20261004.json` verifies all 104 selected identities against the current manifest, run ledger and passing regional summary. All 104 contexts have partial source coverage, request 4 x 4 mm x 30 um, have acquired roots and have zero unattempted tiles. The readback rehashes 1,352 current local raw/report/image/metadata artifacts and checks source, mask and panel audit bindings for every UID. Source pixels are not recomputed in this milestone; their existing independent audit evidence is bound to unchanged current artifacts. Network requests are zero. Missing tiles remain explicit, and this does not establish anatomical acceptance or cohort membership.

Milestone SHA-256: `b9b72bc7272560a8bc0037c1b2ef796350a5f073b7f7c80d7b1a6ecb23485299`. At the 04:05 checkpoint, 458/531 fields are processed and 456 usable fields verified. The remaining sample scopes are 251730 (84/117 processed) and 252718 (49/89 processed, including two documented unavailable roots). Copied-server pixel equivalence, terminal missing-soma-center reconciliation and final all-component checks remain open.

### Full sample 252718 regional outcomes reconciled (2026-10-04 05:47)

**Agent: Codex | Date: 2026-10-04 05:47 (Asia/Shanghai)**

`notes/bulk_visual_review_20261002/all_252718_regional_milestone_20261004.json` checks all 89 selected identities against current manifest and ledger outcomes. All 86 usable contexts pass current source/mask/panel bindings: one complete and 85 partial, each requesting 4 x 4 mm x 30 um with an acquired root and zero unattempted tiles. The other three identities (`145.swc`, `169.swc`, `161.swc`) remain `context_unavailable`: each own root cube has a recorded HTTP 404, no acquired pixels, and 323 deliberately unattempted nonroot tiles. Their roots are recomputed from their own raw SWC coordinates; they are not counted as image-validation passes or permanent source absence.

The readback checks 1,124 current artifact hashes and makes no server requests or pixel recomputations. Milestone SHA-256: `5f70b83904b7519b91ed97dc9bb71299103031e8e469b228b2ad1dd8c8350e64`; bound regional summary SHA-256: `df8c53cc85b169427b67e0a4a69a0281633ea6aa4507d403eea6c8d2734c48cc`. The unavailable-root verifier passes three actual source failures and rejects 24 altered-evidence cases (`unavailable_root_milestone_diagnostic_20261004.json`). `reconcile_terminal_missing_centers_20261004.py` is prepared for all 20 earlier missing Soma centers and rejects execution while production is active; it still requires real terminal source evidence. Remaining sample 251730 production, copied-server TIFF pixel equivalence, terminal missing-center reconciliation and final all-component checks remain open. No anatomical acceptance or cohort promotion is implied.

## How we use this file

| Who | What |
|-----|------|
| Human | Science decisions, animal IDs, analysis priorities |
| Agent | Refresh Status + append Changelog after substantive work |

Global rule: `~/.cursor/rules/project-living-note.mdc`.

**Agent authorship:** New agent-written entries include an author stamp, e.g. `Agent: Codex | Date: YYYY-MM-DD (Asia/Shanghai)`. Existing unstamped entries retain their original attribution.

## Source of truth and pipeline

**Agent: Codex | Date: 2026-10-02 (Asia/Shanghai)**

Paths below are relative to `D:/projectome_analysis`.

| Role | Current evidence / path | Interpretation |
|---|---|---|
| Primary recorded labels | `group_analysis/combined/multi_monkey_INS_combined_harmonized.xlsx` | 353 rows; current persisted analysis table, still subject to provenance/anatomical limitations |
| Raw combined input | `group_analysis/combined/multi_monkey_INS_combined.xlsx` | 306 rows; **does not currently match** harmonized membership |
| Candidate refresh | `group_analysis/staging_20260926/combined/` and its README/QC tables | 420 rows; never promoted by this review |
| Curated reference | `neuron_tables_new/251637_INS_HE_inferred.xlsx` | 260 curated somata; Henry layers cover these 260, not the other 160 staging neurons |
| FNT morphology | `group_analysis/fnt/multi_monkey_INS_{joined.fnt,dist.txt}` | 306 neurons, 46,971 complete triangular pairs including self scores; matrix identities come from joined markers |
| Primary analysis path | `group_analysis/R_analysis/v2_combined_primary_pipeline.R` and plan v3 | Existing results remain historical until accepted cohort, matrix and methods are refreshed together |
| Review and methods | [Repository review](../notes/repo_review_20261002.md), [fMOST research](../notes/fmost_methods_research_20261002.md) | Current evidence, primary references, remaining risks and prioritized actions |
| Clustering diagnostics | [Diagnostic review](../notes/clustering_review_20261002/README.md) | Six separate exploratory runs; CSVs, candidate assignments, metadata and standalone figure |

- [x] Folded-X rescue geometry and explicit millimetre padding implemented in prior Phase 0 commits.
- [x] New-monkey atlas `Ig` maps to granular `IG`; `G` remains distinct; curated 251637 labels are retained.
- [x] Receiver rankings separated by BH family; legacy non-harmonized L/R entrypoint gated.
- [x] Staging ingestion and membership diffs available; software changes are not anatomical acceptance.
- [x] Clustering input identity/geometry checks, explicit guided mode, candidate-k and stability diagnostics tested on historical matrices.
- [ ] Review 17 distant rescues, ambiguous atlas mappings, hemisphere evidence, and exact inclusion policy.
- [ ] Freeze a single accepted cohort and reconcile every Summary/projection sheet/FNT identity.
- [ ] Rebuild FNT and run the full R analyses on that freeze with animal/injection-aware inference.
- [ ] Validate useful clusters against tracing completeness, anatomy, projection motifs and independent animals.

**Regeneration risk:** `06_harmonize_atlas_to_manual.py` defaults to the raw 306-row workbook and replaces the harmonized destination. Its internal membership check compares against its input, so it cannot protect the 47 rows currently present only in the 353-row harmonized file. Reconcile inputs and use explicit staging input/output paths before rebuilding; this review did not run harmonization or change cohort files.

## Clustering confidence

**Agent: Codex | Date: 2026-10-02 (Asia/Shanghai)**

The user identified clustering as a key uncertainty. Earlier Python settings combined profile-Spearman/log1p distances, a type penalty, Ward linkage and a fixed final `k=30`; the R analysis path used a fixed `k=9`. Those choices did not independently establish a subtype count. Gou's deposited macaque PFC code also uses a type penalty and fixed cut, so guided taxonomy is a legitimate comparison mode; agreement with labels used in the penalty is circular as an enrichment validation.

The revised Python entrypoint defaults to raw FNT dissimilarity, average linkage and no type penalty. It checks complete pair coverage and exact joined-FNT identity, refuses unsupported Ward geometry, exports all candidate cuts and records requested/realized k, hashes and software versions. Spearman explicitly means similarity of **distance-to-cohort profiles**. Its subsampling diagnostics hold that full-cohort representation fixed.

Fresh diagnostic runs used average linkage, k=2..20, 100 subsamples of 80% of neurons and seed 42. These runs measure conditional clustering robustness on historical inputs; they do not validate new cell types.

| Historical 306-neuron representation | Diagnostic/explicit cut | Cluster sizes at k=2 | Silhouette at k=2 | Mean subset ARI at k=2 |
|---|---|---|---|---|
| Raw FNT, unguided | silhouette suggestion 2 | 3 / 303 | 0.749 | 0.512 |
| log1p FNT, unguided | silhouette suggestion 2 | 1 / 305 | 0.098 | 0.860 |
| Spearman distance profiles, unguided | silhouette suggestion 2 | 147 / 159 | 0.742 | 0.959 |

Raw FNT's high silhouette accompanies a very small high-dissimilarity group; whether these neurons are biological outliers or reflect tracing/measurement differences requires inspection. Profile-Spearman produces a more balanced and conditionally stable coarse division, but changes the biological representation. The k=9 raw versus profile partitions agree poorly (ARI **0.140**); adding the type penalty changes the unguided profile k=9 partition substantially (ARI **0.166**). High guided stability is not independent evidence of biological classes. Singleton Jaccard is unassessed, rather than assigned a perfect score.

The historical single-monkey matrix covers **212**, not all 260 curated neurons; 48 extra annotation rows are explicitly recorded. Its raw k=2 split is 1/211. A profile-Spearman k=9 sensitivity run has mean subset ARI 0.903 and a singleton, while silhouette suggests k=7 within the tested range. Neither 7, 9, 20 nor 30 is accepted as the number of insular subtypes.

Priority: freeze/rebuild first; inspect distance-profile groups and tracing/outlier examples; compare with raw-length projection profiles; test whether groups add information beyond continuous soma position, animal/injection and axon completeness. Group deletion here reclusters the remaining animals; it is not prediction on an unseen animal.

## Measurement and inference limits

**Agent: Codex | Date: 2026-10-02 (Asia/Shanghai)**

- Current branch lengths are computed in NMT **voxel units**, with per-edge rounding, parent-voxel assignment and endpoint-based region filtering. The loader declares NMT physical micrometres before dividing by 250. Neither measurement should be called native physical axon length without calibrated native reconstruction and transform lineage.
- `Terminal_Count` and laterality counts in the population table count unique endpoint-containing **regions**, not individual endpoints or synapses. Compartment-specific axon measurement and edge-crossing allocation need an explicit future specification.
- The R path normalizes `log10(length+1)` strengths; historical shares such as “58% of axonal budget” need re-expression as transformed-strength shares or recomputation from raw axon lengths.
- Pooled neuron counts do not establish independent animal replication. Of staging dysgranular IDD5+IDM n=148 (85 L / 63 R), **139** are from 251637. Staging IAL is 33 L / 147 R and remains strongly imbalanced.
- Software topology checks preserve custom SWC types and dendrite-to-axon transitions; valid trees still require tracing/anatomical QC. Current sample processing skips failed neurons with a detailed error, so review exclusions before accepting a sample.
- VEN morphology, long-range class and molecular identity remain separate evidence. The Liu 2026 atlas leaves actual VEN subtype projection targets unresolved; clustering alone cannot establish VEN identity.

## Open decisions

| ID | Question | Status |
|----|----------|--------|
| C1 | Which exact cohort and image-reviewed rescue set should be frozen? | Open: staging is not promoted |
| C2 | How should ambiguous Iai/Ia/Id mappings, G inclusion and retained curated Ig/IDD5 labels enter sensitivity analyses? | Open: preserve provenance and inspect local anatomy |
| C3 | What is the primary clustering representation: direct FNT morphology, distance profiles, raw-length projection profiles, or a specified joint representation? | Open: compare separately before integration |
| C4 | Which cuts have useful clusterwise stability and independent biological support? | Open: no validated k; inspect singleton/outlier and continuous alternatives |
| C5 | What animal/injection-aware model or blocked permutation is supported by the sampling design? | Open: pooled balance alone is insufficient |
| C6 | Which native/atlas transforms, hemisphere reference and reconstruction-completeness records can be linked to every neuron? | Open: required before strong length/laterality/VEN claims |

## Changelog

### 2026-09-26 — portal audit, code review, plan v3

- ION portal audit → `group_analysis/portal_audit_20260926/`: new samples 252790 (38 insula-atlas), 250432 (8), 252714 (4); 251637 has no new insula IDs; tracker IDs 252383 / 252334 / 252985 inconsistent with portal.
- Code review → `notes/code_review_20260926.md` (parent-verified): BH `pmin` ranking across families; stale non-harmonized strata script; PrCO pad is 0.5 mm not 2 mm (0.25 mm voxels); 251637 bboxes pool L+R so X is non-discriminative.
- Plan v3 → `notes/analysis_plan_v3_20260926.md` (poster-inspired subtype taxonomy + distance-rule / gradient analyses; Phase 0 gates).

### 2026-08-12 — pipeline docs: atlas mesh extraction

- Documented Step 5.3 / `step3.4.mesh_extraction.py` in `README.md` and `main_scripts/PIPELINE_MINDMAP.md`.
- Engine: `subcortex_visualization/monkey_atlas_guide/volume_to_mesh_mz3_MONKEY.py` (local macaque fork of [anniegbryant/subcortex_visualization](https://github.com/anniegbryant/subcortex_visualization)).
- Replaced stale mindmap node `step3.4.region_flatmap.viz.py` (file does not exist). Clustered heatmap is now Step 5.4.

### 2026-07-22 — living note created

- Added `docs/project_note.md` so this repo matches the multimodal_fmri living-note convention.

### 2026-09-29 — PySWCLoader candidate

**Agent: Codex | Date: 2026-09-29 (Asia/Shanghai)**

- At the user's request, keep [PySWCLoader](https://digital-brain.cn/tools/pyswcloader) as a candidate to evaluate for future SWC-related projectome work.
- Capabilities and compatibility with this project's data remain unverified; the web tool could not access the linked page. No installation or adoption decision has been made.
- Added the author-stamp convention above so new agent-written notes can be attributed.

### 2026-10-02 — fMOST research, repository reconciliation and clustering review

**Agent: Codex | Date: 2026-10-02 (Asia/Shanghai)**

- Created local branch `codex/fmost-methods-review-20261002` from `78008cbaab71bf737dc7129c72e5fe284c3ba40f`; preserved existing dirty notes, journals, bytecode and research artifacts. No commit, push, merge or cohort promotion performed.
- Reconciled raw 306 / harmonized 353 / staging 420 membership, historical FNT coverage and stale status/manifest claims. Added explicit scientific gates and refreshed the top snapshot.
- Added primary-source fMOST/MOST, macaque projectome, NMT, VEN and clustering research: 29 annotated references and eight saved Zotero PDF method verifications, with exact provenance in the research note and a selected eight-record bibliography.
- Improved the public clustering entrypoint and added reusable validation/stability helpers. Saved six real-data exploratory runs and a standalone diagnostic overview; original cluster/result workbooks and scientific cohorts were not overwritten.
- Added structural SWC validation before graph traversal/cache writes and clearer sample-load errors. A read-only compatibility audit accepted 358 existing NMT/VEN SWCs containing 4,882,379 nodes; this is software compatibility evidence.
- Validation: focused regression suite, public clustering execution, persisted-output readback and independent code review. See the review report for the final test count and checks. Full FNT regeneration, full R analysis, reconstruction completeness and anatomical acceptance remain pending.

### 2026-10-02 — native review panels for copied samples

**Agent: Cursor (Grok 4.7) | Date: 2026-10-02 (Asia/Shanghai)**

- Identity manifest: **746** review identities. Available copied samples **301** (252384, 252385, 252527, 252714). Source-pending queue **445** (250432, 251730, 252383, 252718, 252790). No images were borrowed across samples.
- Produced native panels: **282 ok**, **17 partial** (252385 context saved, central high-resolution cube unavailable), **2 error** (252385 `d001.swc` and `d002.swc`, raw SWC HTTP 500). Human region/layer/reviewer/date/notes columns are blank.
- Outputs: `group_analysis/visual_review_20261002/` (manifest, correction table, gallery). Canonical harmonized/raw cohort workbooks and the Henry table hashes were unchanged. This is not anatomical acceptance. Nominal spacing remains `[5,5,3]` and `[0.65,0.65,3]` µm; CH1 is not verified as a cytoarchitecture channel.

### 2026-10-03 — native review coverage and orthogonal correction

**Agent: Cursor (Grok 4.7) | Date: 2026-10-03 (Asia/Shanghai)**

- Membership is unchanged: **746** identities, **301** available, **445** source-pending. Historical `CL_area_44` / `CR_area_44` now keep AREA_44; **71** rows gained a `step1_adjacent` reason and no new identity entered. The 8-voxel (2 mm) box audit added **0** identities and is not part of the screen.
- Coverage is now **277 complete**, **5 partial_neighbor** (center crop kept), **17 center_unavailable**, **2 swc_unavailable** (`252385` `d001.swc`, `d002.swc`; raw SWC HTTP 500 on retry; processed SWC and NMT soma were not used). Orthogonal panels were redrawn from existing soma NIfTIs; 252527 `048` XZ is 702 × 810 µm.
- Reviewer columns survive a table rebuild, and verify does not rewrite them. The canonical hash baseline was checked and left in place. Full unittest suite: 66 passed. This is not anatomical acceptance.

### 2026-10-03 — source decoding and exporter provenance continuation

**Agent: Codex | Date: 2026-10-03 (Asia/Shanghai)**

- Independent full-source checks validated one selected raw SWC and decoded one own-sample native cube for each overview-pending monkey: 252790, 250432, 252383, 252718 and 251730. All five passed structure, shape, nominal root-containment and nonconstant-image checks. Exactly 10 full GETs retrieved 45,985,766 bytes within the recorded bounds. [Source hashes and pixel evidence](../notes/bulk_visual_review_20261002/independent_full_source_smoke_20261003/report.json) prove these accessible components, not all-candidate coverage or anatomical acceptance.
- Repaired `Visual_toolkit.export_data`: actual 2D TIFF YX metadata; sample/grid matching before acquisition and coverage propagation; optional explicit acquisition binding; malformed/nonfinite roots rejected before output creation. Unknown or ambiguous acquisition remains unknown. Valid 3D XYZ persistence, micron units and partial-source coverage remain supported.
- Added six meaningful exporter regression checks and completed the existing acquisition fixture with its real sample/grid fields. The entire suite passed **77 tests** with stable checked sources; whitespace validation passed. [Exact source hashes and validation scope](../notes/bulk_visual_review_20261002/independent_root_validation_20261003.md) retain the earlier 66-test snapshot separately. This is not final bulk acceptance.
- Cursor/Grok 4.7 Extra High native soma production and copied-image trace refresh are still active. The full goal retains all nine samples and regional context; soma-only output is a milestone. [Review addendum](../notes/bulk_visual_review_20261002/CURSOR_STAGE2_REVIEW_ADDENDUM.md) records the remaining derived-grid, center-coverage, existing-context preservation and partial-plane label checks before broad context generation and final verification.
- [Expected staging origins](../notes/bulk_visual_review_20261002/expected_staging_origins_20261003.json) preserve 160 identities, 32 coordinate-inferred labels (17 distant), 27 ambiguous mappings, exact source rows and ten input hashes. Harmonized and earlier recovery origins differ on 95 rows and must remain separate.
- At 08:54, all 160 manifest provenance comparisons and ten input hashes passed. The correction CSV is an older artifact missing five lineage fields; current writer code includes them, with final table refresh pending until the bulk worker finishes. [Actual output comparison](../notes/bulk_visual_review_20261002/staging_origin_verification_20261003.json) records this incomplete requirement. Recheck the refreshed CSV and XLSX before accepting the review tables.
- Saved-array comparison raises a possible relative source Z-index convention issue without independent physical calibration. [Alignment evidence](../notes/bulk_visual_review_20261002/independent_relative_alignment_20261003.md) does not justify automatically shifting coordinates. CH1 and physical depth alone do not establish fine subregion or histological layer; see [visual acceptance limits](../notes/bulk_visual_review_20261002/independent_visual_acceptance_20261003.md).

### 2026-10-03 continuation: derived context repair and real-source pilot

Agent: Codex. The regional sampler now uses the exact global source point lattice, including factors that do not divide cube width, and records actual source plane IDs. It rejects missing/invalid root sources and malformed cubes, validates memory/source-volume bounds before allocation, stops further requests at its runtime budget, and preserves copied or unclassified context artifacts. Cube responses are capped at 32 MiB and TIFF shape/dtype are checked before decoding; validated cache writes are atomic. The full suite passed 87 tests; all five saved real-source smoke cubes decoded with the updated reader. Exact source hashes are recorded in `notes/bulk_visual_review_20261002/derived_context_repair_validation_20261003.json`.

A single bounded 252790/014 pilot is running: 324 cubes, nominal 5.2 x 5.2 x 3 um, a 4 mm XY field and 30 um slab, and a 900-second between-request runtime budget. This is global point decimation, not intensity-preserving averaging. It does not calibrate absolute microscopy origin or orientation. Derived trace/stack/orthogonal panels and source-grid sidecars are integrated; unavailable full-section locators remain explicit component gaps. The all-nine goal, final lineage CSV/XLSX readback, human anatomy review and clustering acceptance remain active. The copied trace-refresh worker ended with exit code 0; the soma worker is still active.

### 2026-10-03 continuation: real regional pilot independently verified

Agent: Codex. The 252790/014 pilot ended with exit 0 after 200.516 seconds: 249 of 324 source cubes loaded, 75 HTTP 404 failures, no malformed or unattempted cubes, 76.8143% field coverage, and valid central/root-pixel coverage. It remains `derived_partial`. All 249 source hashes passed readback; six independently sampled pixel values matched the saved TIFFs and three missing-source samples had explicit zero fill. Affine, micron units, shape, raw SWC hash/root and ten source plane IDs passed. The audit is `notes/bulk_visual_review_20261002/derived_pilot_readback_252790_014_20261003.json`; source artifacts were stable while read. Codex viewed the unmarked and trace panels; this does not establish region/layer or physical calibration.

A read-only regional preflight is saved as `notes/bulk_visual_review_20261002/regional_context_resource_preflight_20261003.json`. Completed native records in the first two monkeys imply 16,911 and 15,866 distinct 4 mm source cubes; the partial third-sample plan adds 12,789. Aggregate worst-case compressed response bounds exceed currently free disk space. Future regional production therefore needs an explicit shared-cache budget and a recorded smaller-field fallback; retain actual FOV/spacing/source gaps and do not launch the unrestricted plan. Some 4 mm fields crossing a source Z-block boundary also exceed the 400-cube bound; these require a declared fallback or separately justified resource bound. All-nine soma production is still active; final tables and lineage readback await its terminal outcome.

### 2026-10-03 continuation: terminal soma batch and bounded regional driver

Agent: Codex. Cursor soma worker 307754 ended with exit 0 at 01:46:40 UTC after 4,645.910 seconds. All 746 selected identities have terminal source outcomes: 697 complete soma packages, 27 partial-neighbor packages, 20 unavailable central sources and two unavailable raw SWCs. The refreshed manifest and CSV pass all 160 staging-origin comparisons with ten source files unchanged; the actual XLSX independently passes the same 160 labels/origins/row references, has 746 unique UIDs and was stable while read. See `terminal_soma_and_xlsx_readback_20261003.json` and `staging_origin_verification_20261003.json`. These are software/source outcomes, not anatomical acceptance.

The new `group_analysis/scripts/regional_context_batch_20261003.py` provides sequential, resumable production for all five overview-pending monkeys. It keeps all selected identities, prioritizes INS/G/PrCO/potential-insula/Unknown, preserves copied contexts, bounds shared cache bytes/request attempts/free space/runtime, uses dated expiring own-sample HTTP-404 observations, and records a 2.8 mm field fallback when 4 mm crosses a per-context resource bound. Resource/transient partial results are retried on resume; explicit `--retry-missing` retries observed 404 gaps. A live OS lock prevents duplicate regional batches. Raw-SWC lineage changes cannot relabel existing soma crops. Every derived field includes an intensity-independent coverage PNG/NIfTI and actual requested FOV/spacing.

The complete suite passes 99 tests. A real saved-pilot CLI resume in an isolated workspace made no network requests, preserved intensity bytes and emitted the coverage panel/fraction in its table; the mask agreed with all nine independent source sample checks and the measured 76.8143% coverage. Current source hashes are saved in `regional_driver_validation_20261003.json`. Broad regional production has not yet been dispatched; Cursor stage 2 is still returning its terminal verification/report, then the same chat will review/run this driver. Full-section locators and fine region/layer acceptance remain explicit gaps. The original full goal remains active.

### 2026-10-03 continuation: Cursor regional production active

Agent: Codex. Cursor launched the validated regional driver for 252790 in terminal 307757 (launcher PID 84844; Python PID 812), selecting all 113 candidates and preserving insula-first processing. This is the same active Cursor stage-2 chat; no duplicate batch was launched. The prior all-nine verifier decoded 5,121 PNGs, reported no problems and preserved canonical hashes.

Codex independently read back all 11 newly completed contexts in the captured live ledger: 3,062 source-hash checks and 99 sampled-pixel/missing-source checks, with affine, source-plane, raw-root and stable-artifact checks passing. Evidence is in `live_regional_readback_20261003.json` and the per-UID readback files. These contexts remain honestly partial where HTTP-404 tiles are missing. The live ledger reports no admission stops and remains within its 300-GiB shared-cache and 60,000 request-attempt upper bounds. Other monkeys and final all-nine regional verification remain part of the full active goal. Preserve the exact live process/session rather than restarting on observation timeout.

### 2026-10-03 continuation: regional source and coverage readback

Agent: Codex. At 10:24 local time, 19 of the 113 selected 252790 identities had finished regional fields; Python PID 812 and its Cursor launcher remained live, with no admission stops. Independent source-hash/pixel/geometry readbacks pass for all 19 fields. A separate physical-coordinate calculation checked every coverage-mask voxel, matching acquired cube membership, micron geometry, acquired root coverage, and zero fill only at unavailable locations. The newest two fields, 050 and 051, add 598 source-hash checks and 18 sampled-pixel checks. See `notes/bulk_visual_review_20261002/incremental_regional_readback_20261003.json` and per-identity source and mask audits. Cached audit reuse requires unchanged artifact hashes.

Codex visually inspected 049's unmarked context and coverage panel: the latter exposes peripheral source gaps, while the former provides a nominal native localization field. No fine region, layer, soma identity, calibration, or tracing acceptance follows from this inspection. The original repository and literature reviews now contain dated later-evidence addenda and links to the source inventory, visual methods, and completion audit. Regional production for remaining identities and the other four overview-pending monkeys is still required; the full goal remains active.

### 2026-10-03 continuation: preserve terminal regional run evidence

Agent: Codex. The driver previously reused one current-state ledger across batches. New invocations now preserve each full terminal state under a unique run ID in `manifest/regional_runs`, before gallery refresh. The regression checks two consecutive runs and an injected gallery failure: both terminal records persist and the first record's bytes remain unchanged. All 99 tests pass; the new source hashes and the old source loaded by the still-live producer are recorded separately in `terminal_ledger_validation_20261003.json`. The current 252790 worker is not restarted; its terminal ledger must be captured before the next batch. Independent regional readbacks now cover 21 fields, with no failures. Remaining all-nine scope and scientific acceptance gates are unchanged.

### 2026-10-03 continuation: 252790 priority insula fields verified

Agent: Codex. All 38 selected INS candidates in 252790 now have independently verified regional fields: four have complete source coverage and 34 retain explicit missing-tile coverage. Their audits include 11,101 source-hash checks (shared cubes counted per field), source-pixel/geometry/raw-root checks, and exact acquired-source membership for all 218,838,060 coverage-mask voxels. No readback failures were found. The milestone is `notes/bulk_visual_review_20261002/insula_regional_milestone_252790_20261003.json`; it records each actual field size and coverage fraction. The independent verifier also reconciles all 113 run UIDs to the unchanged source manifest. The eight files in the latest 99-test snapshot remain unchanged.

Python PID 812 remains live. The other 75 selected 252790 candidates (23 Unknown and 52 adjacent) and regional processing for the other four overview-pending monkeys remain in scope. This priority-group milestone does not establish anatomical labels, physical calibration, tracing completeness, or completion of the all-nine goal. Preserve source gaps and smaller resource-fallback fields for human review; final table/gallery, lineage, canonical-hash and complete-scope verification still await regional production.

### 2026-10-03 continuation: regional panel readback

Agent: Codex. The independent verifier now fully decodes the six regional PNG panels for each finished field, checks the unmarked dimensions against the saved native volume, records display extrema, and hashes the PNGs together with their intensity volume and sidecar. At 10:58 local time, all 40 finished fields (38 selected INS and two selected Unknown) pass source/pixel/coverage checks and all 240 panel readbacks. None of the unmarked displays is constant; files were stable during inspection. Per-identity evidence is in `derived_panel_readback_*_20261003.json`. This verifies readable generated panels, not anatomical suitability or label acceptance. The current run remains live and the full remaining scope is unchanged.

### 2026-10-03 continuation: preserve intended regional field

Agent: Codex. The preceding 400-cube/12-GiB bound caused avoidable 2.8 mm reductions when a 4 mm/30 um field crossed a source Z-block boundary. The output canvas and working-memory estimate do not increase at that boundary. The batch now permits 800 streamed cubes and 26 GiB of bounded response volume per field, retaining the 128 MiB working estimate and all shared cache/request/free-space/runtime/payload/retry limits. It requires the preferred 4 mm field for resume reuse. All 445 cached native inputs admit 4 mm plans, with 684 cubes and 121,325,432 working bytes at most; the old bound rejected 59 plans. All 101 tests pass, including complete two-block sampling and preservation of failed replacements. Evidence: `full_field_validation_20261003.json` and `full_field_preflight_20261003.json`.

The live producer still uses its earlier loaded code and is not restarted. Four existing reduced fields were identified at preflight (252790/058, /061, /037, /078); additional ones may be produced before it ends. After its terminal outcome, preserve the ledger and upgrade reduced fields with the updated driver, reusing adequate prior fields. Actual wider acquisition and image readback remain required, along with the other monkeys and final all-nine checks. Planning admission does not establish image availability, physical calibration, or anatomical labels.

### 2026-10-03 continuation: retain accessible blank-metadata candidates

Agent: Codex. All 86 metadata-resolution records have fully validated own-sample
raw SWCs (84 in 251730; 252383/136 and /140): 177,407,210 bytes and 1,906,268
nodes. All 86 own-root central routes return TIFF prefixes, and all 86 nominal
4 mm plans meet the corrected bounds. This does not establish complete TIFF
decoding, calibration, anatomical identity or accepted-cohort membership.

An opt-in extension keeps these as `metadata_unresolved` review candidates,
preserving blank atlas metadata. The isolated preview has 832 unique identities
and preserves every field of all 746 original rows; all 103 tests pass. Evidence
is under `notes/bulk_visual_review_20261002` in
`unresolved_full_source_validation_20261003.json`,
`unresolved_image_preflight_20261003.json`,
`unresolved_manifest_preflight_20261003.json`, and
`unresolved_candidate_validation_snapshot_20261003.json`.

The Cursor/Python producer retains its original manifest. After its terminal
outcome, preserve the ledger, activate the verified extension, retain human
correction fields, and produce the additional soma/regional packages alongside
remaining original candidates and 4 mm upgrades. Current independent readback
passes 63 regional fields with six reduced fields pending upgrade. Concrete
Cursor instructions are in `CURSOR_STAGE2_REVIEW_ADDENDUM.md`. Goal remains active.

The subsequent retention check passes 105 tests. Manifest replacement and regional
production share an OS lock, preventing a candidate rebuild from stopping a live
producer. Default regeneration retains the activated unresolved-source extension;
missing or changed report bytes stop regeneration. The real 832-row preview
survives default regeneration byte-identically, with all original 746 rows and
the live manifest unchanged. Latest evidence is
`manifest_retention_validation_20261003.json` and the refreshed
`unresolved_manifest_preflight_20261003.json`. The 103-test snapshot remains a
historical checkpoint. The original producer is still live; activation and full
remaining production are pending its terminal result.

### 2026-10-03 continuation: expose finished fields for human review

Agent: Codex. The live gallery/table remained at the 09:50 checkpoint and exposed
only the first regional pilot. It has now been refreshed from finished outputs:
76 derived contexts are linked, including all 73 independently audited fields.
All nine sample pages and their image links were checked for existing files and
own-sample lineage. CSV and actual XLSX contain the same 746 unique identities,
preserve all human fields, and match every manifest field. Numeric coordinate
round-trip differences are at most 2.85e-14; nonnumeric fields are exact. The
source/manifest/CSV staging audit passes all 160 origins with ten source hashes
unchanged. Canonical inputs and the live manifest are unchanged.

Evidence: `notes/bulk_visual_review_20261002/review_artifact_refresh_20261003.json`
and `staging_origin_verification_20261003.json`. The gallery is
`group_analysis/visual_review_20261002/gallery/index.html`; the correction
workbook is `group_analysis/visual_review_20261002/tables/correction_table.xlsx`.
Codex viewed 252790/054's unmarked native field and queued its marked panel in
the app. Visible fluorescence structure and source coverage do not establish
fine anatomical labels or calibration. The regional producer remains live;
the additional 86 candidates and remaining fields/upgrades are still pending.

The upcoming regional driver now orders candidates by review category, then
descending sample INS candidate count, then sample/neuron ID. This preserves the
requested preference for monkeys with more insula candidates rather than using
sample ID alone within a category. The real extended queue has 531 unique regional
UIDs and all 86 metadata-unresolved additions; INS review counts are 252790:38,
250432:8, 252383:6, 252718:4 and 251730:0. These counts do not confer anatomical
acceptance. All 106 tests pass; exact source and ordered-queue evidence is in
`insula_priority_validation_20261003.json` and `insula_priority_preflight_20261003.json`.
The currently running single-sample worker keeps its earlier loaded code.

The independent raw-root convention audit covers the expanded 832-candidate
review population: 830 accessible bounded prefixes each contain a reported
type-1 root, and all 830 root coordinates match saved crop or validated-source
provenance. The two previously unavailable 252385 raw SWCs remain explicit
failures. Evidence is `raw_root_convention_audit_20261003.json`. This supports
the root convention used by nominal crops; it does not establish calibration,
biological soma identity, tracing completeness or anatomical labels.

### 2026-10-03 — Agent: Codex — first regional batch terminal

The 252790 regional batch finished at 12:46:50 +08:00. All 113 fields passed
independent final source, intensity, coverage-mask and PNG readback against the
preserved original manifest: 9 have complete source coverage and 104 record
explicit gaps. Sixteen 2.8 mm fields still require preferred 4 mm upgrades.
The terminal ledger and original 746-row input are preserved in
`notes/bulk_visual_review_20261002/`; final evidence is
`terminal_first_regional_readback_20261003.json`.

Cursor then started run `f0a8ad4c5c034ebeb76924873ca1b630` for the remaining
332 original regional candidates across 250432, 251730, 252383 and 252718,
using the tested 106-test snapshot and INS-yield priority. The first four finished
fields pass separate independent readback. The 86 validated blank-metadata
candidates remain staged until producer ownership is released; the intended
review population is 832. Remaining production, wider-field upgrades and final
all-nine artifact checks remain open. No anatomical or clustering acceptance is
implied by image production or software tests.

The 86 staged metadata-unresolved candidates now have their validated raw SWCs
in the production own-sample cache (177,407,210 bytes). The actual loader verifies
all source hashes, graph sizes, URLs and roots with network attempts disabled.
Evidence: `unresolved_raw_cache_preparation_20261003.json`. Their identities match
the isolated preview extension and are absent from the locked live manifest.
This preparation leaves producer inputs and protected cohort files unchanged;
their images still require production after the 832-row extension is activated.

All eight INS review candidates in 250432 now have independently verified
regional fields at the preferred 4 mm width. All eight retain explicit partial
source coverage; this is not region acceptance. Exact per-field evidence is
`insula_regional_milestone_250432_20261003.json`. The gallery and CSV/XLSX refresh
passes for the union of 121 audited fields across the two run scopes, with
annotations and protected inputs preserved. Cursor's remaining batch stays live.

Regional marked/trace captions now explicitly distinguish requested, acquired,
missing, invalid and unattempted cubes and show coverage percentage. The existing
106 tests pass; current source/test hashes are in `caption_validation_20261003.json`.
Two representative fields were regenerated from persisted volumes without
downloads, changing only marked/trace PNGs; raw intensities, coverage masks,
provenance and trace slab semantics remain exact. Codex visually inspected the
updated 250432/116 marked and trace panels. The active producer retains its
previous loaded caption code; a final saved-volume caption refresh and independent
readback remain required for completed derived fields after batch production.

The complete 113-field 252790 batch now has refreshed acquisition-count captions
in its marked and trace PNGs. All intensities, coverage masks, source metadata and
trace slabs remain exact; no source downloads were made. Independent readback
again passes all 113 fields against their preserved input and terminal ledger.
Evidence: `first_batch_caption_refresh_20261003.json` and refreshed
`terminal_first_regional_readback_20261003.json`. Sixteen wider-field upgrades
remain pending, and the live successor still needs its final caption refresh.

All six 252383 INS review candidates now have independently verified 4 mm
regional fields. Per-field source coverage and hashes are in
`insula_regional_milestone_252383_20261003.json`. Along with 250432's eight
candidates, this completes these two priority groups as image checkpoints.
The current gallery and CSV/XLSX readback exposes 127 audited fields while
preserving human annotations and protected inputs. Source gaps stay explicit;
remaining regional candidates, the 86 additions and wider-field upgrades remain
open, with no anatomical acceptance inferred.

The 252718 INS priority group now also passes: all four candidates have
independently verified 4 mm regional fields with explicit partial source coverage.
Evidence is `insula_regional_milestone_252718_20261003.json`. Together with the
eight 250432 and six 252383 fields, all eighteen INS candidates in those three
samples have reached this image checkpoint. The gallery/table audit exposes
131 verified fields with annotations and protected inputs preserved. The original
832-candidate scope, sixteen wider-field upgrades and remaining regional/source
work remain open; this does not establish anatomical membership.

All nine G review candidates in the 332-row successor now have independently
verified 4 mm regional fields, each with explicit partial source coverage.
Evidence: `g_regional_milestone_20261003.json`. This scope excludes copied-source
G fields handled in the earlier batch. Current artifact readback exposes 140
audited fields with annotations and protected inputs preserved. The successor's
83 Unknown and 222 adjacent candidates remain in scope, along with the 86
validated additions, sixteen wider-field upgrades and final all-nine checks.

### 2026-10-03 17:04 Asia/Shanghai - Codex: lossless diagnostic export recovery

The independent checkpoint watcher stopped on a real CSV/XLSX discrepancy: Excel truncated a 34,956-character regional source-error list to 32,767 characters. The Python exporter now retains oversized lists in content-hashed JSON sidecars referenced identically in both tables. Short lists remain inline. Other oversized text, including reviewer notes, raises before replacing either review table. Full source provenance is unchanged. Added regression tests cover lossless list readback and preservation of oversized reviewer input; the current suite passes 108 tests.

Live refresh independently checks sidecar hashes, complete payloads against each own-sample provenance, CSV/XLSX equality, gallery links, human fields and canonical hashes. The failed watcher record is preserved as `regional_checkpoint_watcher_before_excel_fix_20261003.json`; replacement watcher PID 85564 watches the same run and producer PID 117764. Its first checkpoint passed for 64 successor fields / 177 across both regional scopes. No source producer was restarted. Evidence: `excel_limit_validation_20261003.json` and `excel_limit_tests_20261003.log`. The 832-identity scope, 86 additions and sixteen field upgrades remain required; this export fix does not constitute scientific acceptance or overall completion.

### 2026-10-03 - Codex: Unknown regional contexts for 250432 and 252383

All 47 original Unknown-labelled candidates in these two samples have independently verified regional contexts: 19 in 250432 and 28 in 252383. Each requested field is 4 x 4 mm x 30 um. Four fields have complete source coverage and 43 have partial coverage; missing tiles remain explicit. `notes/bulk_visual_review_20261002/unknown_regional_milestone_250432_252383_20261003.json` records every UID, field status, coverage fraction, report hash and the passing independent readback hash. This covers the original labelled subset only; the 86 validated metadata-unresolved additions remain required.

Direct inspection of 252383/117 shows branching soma fluorescence around the raw-root marker and regional acquisition gaps matching the source mask (57.7% sampled-field coverage). `visual_panel_qa_unknown_252383_117_20261003.json` retains the three inspected panel hashes. Human anatomical correction, nominal-orientation confirmation, and scientific acceptance remain separate. The current producer remains active; final caption refresh and full-scope validation are still required.

### 2026-10-03 - Codex: unavailable raw-root regional source for 252718/145

At the 88-attempt successor checkpoint, 87 fields in that run have passing image readback (200 across both regional scopes). `252718|145.swc` instead records `context_unavailable`: its own-sample raw-root cube `[195, 84, 96]` returned HTTP 404. This matches its previously recorded `center_unavailable` soma outcome. The requested regional field is 4 x 4 mm x 30 um, with one missing root tile and 323 tiles left unattempted because the raw-root coverage gate stopped construction. No usable regional image is counted for this identity.

The exact source outcome is retained in `group_analysis/visual_review_20261002/manifest/derived_context_pilot_252718_145.json` and the live UUID ledger. Treat the HTTP 404 as a dated source observation; it does not establish anatomical absence or confirm permanent unavailability. Include this UID in the final unavailable-source audit and retry review after the current producer finishes, respecting the existing negative-cache TTL or explicit retry option. Preserve the original candidate scope. No other sample, processed SWC or NMT coordinate fallback is authorized for a native image.

### Interrupted regional production recovery

**Agent: Codex | Date: 2026-10-03 (Asia/Shanghai)**

At 19:30, producer PID 117764 exited without a terminal ledger; the watcher completed final readback and stopped. Cursor CLI returned exit code 1 without a final report. Cause is unconfirmed. Exact interrupted ledger and matching audit/checkpoint copies are preserved under `notes/bulk_visual_review_20261002/`; its recorded `running` state does not mean the process remains live. The run finished 99 of 332 attempts: 98 independently verified usable fields, one unavailable raw-root source, and 233 unattempted identities.

The no-download recovery refreshed all 98 saved marked/trace captions, preserved protected image/source artifacts, and passed independent image and gallery/CSV/XLSX readback with human fields and canonical inputs unchanged. Evidence is `interrupted_regional_recovery_20261003.json`, `interrupted_successor_caption_refresh_20261003.json`, and `interrupted_successor_final_readback_20261003.json`. There are now 211 verified regional fields across both scopes. The same Cursor chat has been resumed with Grok 4.7 Ultra and `CURSOR_RECOVERY_20261003.md`; it must retain the full 832-identity scope, produce 86 missing soma packages, finish remaining regional fields and sixteen upgrades, and launch the next producer detached with persistent logs. Final all-nine-source verification, anatomical review and clustering acceptance remain pending. No commits or publication were performed.

### 2026-10-03 — resumed soma packages and detached regional producer

**Agent: Cursor (Grok 4.7) | Date: 2026-10-03 (Asia/Shanghai)**

Producer PID 117764 and watcher PID 85564 were absent. The stale `running` ledger was not treated as a live process and was not edited into a false terminal state. Checkpoint `interrupted_regional_checkpoint_f0a8ad4c5c034ebeb76924873ca1b630.json` still hashes to `7ee071b4de8b2d79d748c7d5ba8c3af7102d53c485ded096f7b6d09837399d19`. Repair state `saved_volume_refresh_and_readback_passed` was confirmed before new writes. The interruption cause remains unknown.

The live manifest is now **832** identities: the original **746** rows match the frozen pre-extension table on every shared field, plus **86** `metadata_unresolved` rows (84 in 251730, `252383/136` and `252383/140`). Blank portal labels stay blank. All 86 own-sample raw SWC hashes match the validation report. Canonical and Henry hashes are unchanged. Human fields remain blank.

Soma production for those 86 identities exited 0: **85** `soma_only`/`complete` and **1** `partial`/`partial_neighbor` (`252383|136.swc`, 6 missing neighbor cubes). Logs are `group_analysis/visual_review_20261002/logs/soma_unresolved_20261003.stdout.log`.

One hidden regional producer is detached: PID **114580**, run `d93cc551074743e291f4229543b0d888`, 531 pending identities, manifest SHA256 `7a3b3b77f413220993716dfaab07cfdff2840ab8ccf03fb972348854966659de`. Bounds are 500 GiB cache, 200000 requests, 57600 seconds, and 50 GiB free space. `--retry-missing` was not used. Adequate 4 mm fields are being reused; sixteen 2800 µm 252790 fields remain to be upgraded. Only the dated 404 for `252718` cube `195,84,96` was cleared so `252718|145.swc` can be retried. Stdout/stderr are `logs/regional_resume_20261003.stdout.log` and `.stderr.log`. The 233 previously unattempted identities, the 86 new regional fields, final all-nine validation, and clustering/anatomical acceptance are still open.

### Independent verification of additions and resumed regional checkpoint

**Agent: Codex | Date: 2026-10-03 (Asia/Shanghai)**

Cursor's recovery CLI returned success and a concrete report; `cursor_recovery_terminal_result_20261003.json` preserves that result. Independent activation readback proves 832 unique UIDs, unchanged fields for all original 746 rows, and exactly 86 validated metadata-unresolved additions. `added_soma_package_readback_20261003.json` verifies all 86 new own-sample raw hashes/roots, saved NIfTI nominal geometry and axis orders, coverage accounting and center-cube acquisition; all 430 new soma PNGs fully decode. Outcomes are 85 complete and one partial-neighbor package. This audit does not establish source-pixel equivalence or anatomical acceptance. Direct inspection of 252383/136 is recorded separately.

Independent watcher PID 63568 is bound to detached regional producer PID 114580 and run `d93cc551074743e291f4229543b0d888`. Its first checkpoint at 19:53 passed all 832 review-table rows, gallery links, diagnostic sidecars, human fields and canonical hashes. It retains both passing historical regional scopes and counts overlapping UIDs once: 211 unique verified fields at that checkpoint, including 25 reused fields processed by the new run. Final 531-identity regional outcomes, sixteen wider-field upgrades and full all-nine source/image verification remain required. Prior Zotero methods/clustering review notes remain the research evidence; no accepted k or cohort promotion follows from bulk production.

### Original Unknown-labelled regional candidates in overview-pending samples

**Agent: Codex | Date: 2026-10-03 (Asia/Shanghai)**

All 106 original Unknown-labelled candidates in the overview-pending samples have explicit 4 x 4 mm x 30 um regional outcomes: 23 in 252790, 19 in 250432, 28 in 252383, and 36 in 252718; 251730 has no original Unknown-labelled rows. Independent readback passes 104 usable fields: eight complete coverage and 96 partial coverage, with acquired roots and no unattempted tiles. Two own-root cubes returned HTTP 404: 252718/145 `[195,84,96]` and /169 `[178,93,142]`. Both match prior center-unavailable soma outcomes and are excluded from usable image counts. The explicit single-cube retry for /145 again returned 404; neither observation establishes anatomical absence or permanent source unavailability.

`unknown_regional_milestone_all_pending_20261003.json` records all UIDs, actual requested fields, coverage, source outcomes, report hashes and passing independent audit hash. This milestone excludes the copied-overview Unknown subset and the 86 metadata-unresolved additions. The detached producer and watcher remain live, with 221 unique regional fields verified at the milestone checkpoint. Remaining metadata-unresolved and adjacent contexts, wider-field upgrades and final full-scope verification remain required. Human labels and scientific acceptance are unchanged.


### Full-scope soma source-pixel readback started

**Agent: Codex | Date: 2026-10-03 21:17 (Asia/Shanghai)**

`notes/bulk_visual_review_20261002/verify_all_soma_pixels_20261003.py` audits all 832 activated identities without downloads. It compares every saved soma voxel with its own cached uint16 TIFF cube, checks all missing-cube voxels are zero, reconstructs the unmarked root-plane display independently, fully decodes all five soma panels, and checks raw-root/hash, nominal geometry, source URLs and complete cube partitioning. Unavailable raw SWCs and centers must retain explicit own-source failures and have no usable soma package. Nominal axes do not establish physical orientation or anatomical acceptance.

The initial local audit was stopped after exposing a verifier schema assumption: older copied-overview provenance omits `soma_complete`. Its checkpoint, launch and stdout are preserved with the `all_soma_source_pixel_schema_` prefix; these assertions are not image failures. The corrected audit checks explicit loaded/missing lists and sidecar acquisition completeness, plus the optional newer flag when present. Five real diagnostic identities cover both provenance formats and all four outcomes; all pass, including 944,784,000 saved voxels and 15 decoded PNGs (`soma_source_pixel_diagnostic_20261003.json`). This subset does not establish all-nine completion.

Corrected full audit PID 57032 is confirmed live. `all_soma_source_pixel_launch_20261003.json` records its executable, script/input hashes and persistent stdout/stderr. Initial observation: 11 identities pass, no failures. Regional producer PID 114580 and watcher PID 63568 remain live: 185/531 processed and 234 unique fields independently verified at that observation. The watcher remains the sole gallery/table checkpoint writer. Full terminal audits, wider-field upgrades and final research/code/documentation reconciliation remain required.


### Soma audit checkpoint write recovery

**Agent: Codex | Date: 2026-10-03 21:38 (Asia/Shanghai)**

The actual local audit PID 57032 exited after 648 passing identities and zero image failures. Its stderr establishes `PermissionError: [WinError 5]` during atomic replacement of the JSON checkpoint. This is a checkpoint write failure, not a completed audit or a source-image mismatch. Exact checkpoint, launch and logs are preserved with the `all_soma_source_pixel_write_error_` prefix. Regional producer PID 114580 and watcher PID 63568 remained live.

The verifier now retries permission-denied replacement at most 20 times with 0.25-second intervals. Persistent failure still raises and preserves the previous checkpoint. `soma_checkpoint_retry_diagnostic_20261003.json` confirms both transient recovery and persistent-failure preservation. `--resume` validates input hash and selected UID scope, then reuses a pixel result only after every recorded soma artifact and cached source cube rehashes identically; changed inputs require full pixel verification again. Unavailable-source records are checked again. The five real-package diagnostic passes, with three matching image packages reused after hash validation.

Resumed local audit PID 41292 is confirmed live for all 832 identities, with updated executable/script/input hashes in `all_soma_source_pixel_launch_20261003.json`. Initial resumed observation: 138 passing identities, including 119 hash-revalidated image results, no failures. The live output starts its count afresh while revalidating the saved scope; it does not add the old 648 to the resumed count. Final full-cohort audit and remaining regional production still prevent goal completion.


### Full nine-sample soma/source-pixel audit passed

**Agent: Codex | Date: 2026-10-03 21:47 (Asia/Shanghai)**

The resumed audit reached a true terminal `passed` result at 21:45:45 and its process exited. `terminal_all_soma_source_pixel_readback_20261003.json` independently matches all 832 unique UIDs in live manifest order, manifest/script hashes, per-record accounting, terminal stdout and empty stderr. The full audit SHA-256 is `bd3d68e63cb3ffb3879f687b617b8e9cdb190eaf16af8b95af01af2921816fc2`.

All nine samples are covered: 250432:108, 251730:117, 252383:104, 252384:80, 252385:103, 252527:36, 252714:82, 252718:89 and 252790:113. Outcomes are 782 complete soma crops, 28 partial-neighbor crops, 20 unavailable centers and two unavailable raw SWCs. All 810 saved soma packages have passing full source-pixel lineage and gap checks, nominal geometry/root/source agreement, full PNG decode and independently reconstructed unmarked plane checks: 104,066,208,000 saved voxels and 4,050 PNGs. The resume revalidated every recorded artifact/source hash for 629 earlier image results; the other packages received fresh voxel checks. Unavailable outcomes were checked again. No downloads or source substitutions were made.

This closes the full-cohort soma source-pixel gate. It does not close regional production, all-context image validation, sixteen wider-field upgrades, final correction-table/gallery/provenance reconciliation or scientific acceptance. Regional producer PID 114580 and watcher PID 63568 remain live; at the latest checkpoint, 215/531 identities were processed and 264 unique regional fields were independently verified. The review branch remains `codex/fmost-methods-review-20261002` at base HEAD `78008cbaab71bf737dc7129c72e5fe284c3ba40f`, with local changes retained and no publication.


### Copied-overview context packages passed local readback

**Agent: Codex | Date: 2026-10-03 22:10 (Asia/Shanghai)**

`verify_copied_context_packages_20261003.py` completed successfully for all 301 copied-CH1 identities across 252384, 252385, 252527 and 252714. `terminal_copied_context_readback_20261003.json` matches the exact live-manifest UID order, input and verifier/helper hashes, record accounting, terminal stdout and empty stderr. There are 299 usable contexts and two explicit missing-raw-SWC outcomes (252385/d001 and /d002); unavailable soma centers do not invalidate their independently available overview contexts.

For every usable context, local readback checks its own raw hash/root, saved nominal XYZ NIfTI affine/units, source ZYX declaration, own-sample recorded TIFF directory/filenames, acquired central section, complete section partitioning, raw-root central-plane mapping, five-section trace/stack labels and slab accounting. All actual sampled extents are 4 x 4 mm x 30 um, with no missing sections or clipping. It fully decodes 1,495 context/locator PNGs and independently reconstructs all 191,360,000 unmarked display pixels from the saved volumes. Artifacts remain byte-stable during their checks. Full audit SHA-256: `dd25d9284b65016a11f675aa8ccaec46daea2fcff112e40db238343f2e161c6f`.

This audit performs zero network reads and explicitly does not establish server-TIFF pixel equivalence, calibration, physical orientation or anatomical acceptance. Source-pixel verification of copied overviews remains a separate final check; only one source acquisition client is active. Regional PID 114580 and independent watcher PID 63568 remain live, with 243/531 identities processed and 293 unique fields verified at the 22:09 observation. Remaining metadata-unresolved/adjacent contexts, wider-field upgrades and final table/gallery/provenance/research reconciliation remain open.


### Metadata-unresolved regional additions verified in full

**Agent: Codex | Date: 2026-10-03 22:43 (Asia/Shanghai)**

All 86 validated metadata-unresolved additions now have passing regional contexts: 84 in 251730 and two in 252383. `metadata_unresolved_regional_milestone_20261003.json` records every UID, source-coverage outcome, own raw hash, field/report hash and separate source-pixel, mask and panel audit hashes. Outcome counts are 44 complete source fields and 42 partial source fields. Every requested field is 4 x 4 mm x 30 um, with an acquired root/central cube and zero unattempted tiles.

The milestone binds the unchanged 832-row manifest to the passing 531-scope independent audit, verifies the original full raw-source validation lineage for all 86, and rehashes 1,376 current local artifacts to their passing phase audits. NMT/other-sample fallback is false. All portal base labels remain blank and the selection reason remains `metadata_unresolved_raw_source`; these identities are not reassigned to atlas Unknown or an accepted anatomical cohort. Source coverage and display verification do not establish cytoarchitecture, physical orientation or biological cluster identity.

Regional producer PID 114580 and watcher PID 63568 remain live. At the 22:43 observation, 270/531 identities are processed and 307 unique regional fields are independently verified. INS:56, G:9, original Unknown:106 and metadata-unresolved:86 all have completed source outcomes in the pending-overview scope. The remaining work is the adjacent-region group (13/274 processed; 261 pending at that observation), including still-required wider-field upgrades, followed by final full-scope source/image/table/gallery/provenance and research reconciliation. No goal completion or publication is claimed.


### All sixteen field expansions and current 252790 contexts passed

**Agent: Codex | Date: 2026-10-03 23:06 (Asia/Shanghai)**

`wider_field_upgrades_and_252790_readback_20261003.json` closes the planned wider-field gate: all sixteen former 2.8 x 2.8 mm fields now request 4 x 4 mm x 30 um and pass current independent source, mask and panel audits. Expanded UIDs are 252790/002, /008, /029, /037, /058, /061, /069, /071, /075, /078, /084, /091, /093, /094, /098 and /109. All sixteen retain explicit partial source coverage, acquired roots and zero unattempted tiles. Missing source is not filled or substituted.

The same readback verifies the entire current 252790 group: 113 selected identities, eight complete-source contexts and 105 partial-source contexts, all at the preferred 4 mm field with acquired roots. It binds the original sixteen smaller-field records, unchanged manifest/current ledger and passing audit UID scope, and rehashes 1,809 current local inputs/audit artifacts. Current own raw hashes, report hashes, mask/source agreement and full panel audit bindings match. This audit uses no downloads and does not establish anatomical acceptance or physical calibration. Historical 2.8 mm/first-batch outcome counts remain historical; current counts are the ones above.

At the latest observation, regional producer PID 114580 and watcher PID 63568 remain live: 310/531 identities processed and 307 unique fields independently verified across audit scopes. The adjacent category is 53/274 processed, leaving 221 identities in that category; all other pending-overview categories have completed outcomes. The wider-field gate is closed, while remaining adjacent production, copied-overview source-pixel comparison and final full-scope source/image/table/gallery/provenance/research reconciliation stay open. No publication or overall completion is claimed.

### Copied-overview source readback prepared; server gate remains open

**Agent: Codex | Date: 2026-10-03 23:25 (Asia/Shanghai)**

`verify_copied_context_source_pixels_20261003.py` prepares full voxel comparison for the 299 usable copied-overview contexts, retaining the two own-SWC failures in the 301-identity scope. It binds the passing local package audit and current manifest, rechecks package hashes before and after comparison, and reads only intersecting lossless TIFF strips/tiles from each identity's recorded own CH1 sections. Compressed-segment hashes, TIFF-prefix hashes and source file size/mtime are recorded; these are not whole-file hashes. Nominal geometry and anatomical acceptance remain separate.

`copied_source_roi_diagnostic_20261003.json` passes 20 independent known-array pixel comparisons covering uncompressed/LZW strips, predictor decoding, deflate/LZW tiles and image edges, plus five out-of-bounds rejections. The active-producer guard also passes: real source verification refuses to run before the regional producer exits and its final watcher verification finishes. The verifier admits at most 64 MiB per segment and 256 MiB of compressed segments per section, with a default 256 GiB read budget and six-hour admission budget. Diagnostics performed zero server reads. Server-source pixel equivalence remains pending; this preparation does not close that gate.

### Copied-source audit queued behind the bound regional run

**Agent: Codex | Date: 2026-10-03 23:34 (Asia/Shanghai)**

Hidden queue PID **118764** is verified live in `waiting_regional`, with no source-audit PID and empty stderr. `copied_source_audit_queue_20261003.json` and `copied_source_queue_launch_20261003.json` bind run `d93cc551074743e291f4229543b0d888`, producer PID 114580 and its creation time, manifest SHA-256, and the prepared verifier's code hash. The queue waits for the bound producer to exit with a terminal ledger and for the same run's watcher to report `terminal_verified`, then launches the full 301-identity copied-source audit once. Changed run/manifest/code, PID reuse, failed verification or bounded wait expiry are explicit failures rather than reasons to start another source client.

At the live readback, regional production is **331/531 processed**, with **327 unique fields** independently verified at the 23:33 checkpoint. Only the regional producer currently acquires source images; the queue performs local state checks. Copied-server source equivalence is not yet established. The future audit has separate persistent stdout/stderr and will record full terminal scope, outcome counts and actual source-pixel evidence before that gate can close.

### Full native raw-SWC structural and source-lineage audit passed

**Agent: Codex | Date: 2026-10-04 00:27 (Asia/Shanghai)**

`all_raw_swc_graph_readback_20261004.json` covers all 832 current manifest identities in exact UID order: **830 structurally valid own-source raw SWCs**, **16,929,320 nodes**, and the same **two unavailable own-SWC outcomes**. The project's strict, tested parser checks integer/unique positive node IDs, valid node types, finite coordinates/radii, nonnegative radii, existing parents, a single root, cycles and root reachability. Every available raw hash matches its production provenance and the completed full-soma source audit; node counts and nominal native root coordinates also match. Raw bytes are stable across each check. No server reads, graph repairs, type reclassification or cohort changes were performed.

`terminal_all_raw_swc_graph_readback_20261004.json` confirms exact full manifest order, terminal worker exit, empty stderr, accounting totals and current hashes of the manifest, full soma audit, graph auditor and strict parser. Graph report SHA-256 is `cc08bbcb90cd561de033f746f8414c85b63a96d87306a1d4a25d61c1dda75acc`. The audit uses the existing production parser; it is a full corpus readback, not an independent graph algorithm. Structural validity does not establish tracing completeness, image-neuron correspondence, physical registration, region/layer identity or an accepted cluster count. The 20 center-unavailable soma outcomes remain unavailable despite valid raw graphs.

Regional producer PID 114580 and verifier PID 63568 remain live: 361/531 processed at this observation, with 356 fields verified at the 00:24 checkpoint. Copied-source queue PID 118764 remains live in `waiting_regional`, with no source-audit process and no errors. Remaining regional production, copied-server source pixels and final image/table/gallery/provenance/research reconciliation remain open. No overall completion or publication is claimed.

### Earlier missing soma centers reconciled with regional progress

**Agent: Codex | Date: 2026-10-04 (Asia/Shanghai)**

`center_unavailable_reconciliation_20261004.json` checks all 20 earlier missing soma centers against current regional scope/reports and the passing local copied-context audit. Seventeen belong to 252385 and have verified usable copied-CH1 contexts, despite missing high-resolution soma centers. The current regional reports for 252718/145 and /169 still show their own central cube unloaded and root pixel uncovered. The remaining 252718/161 root is in the regional scope but has not yet been attempted; no regional report exists for it. No regional root recovery is yet observed. This local check performs no source requests and is not a global availability re-probe.

Final reconciliation must reassess these outcomes against terminal production. If a regional field acquires a previously missing root, its affected soma component must be regenerated and validated before the final component counts are accepted. Copied-context availability remains distinct from high-resolution soma availability. At this observation production is 366/531 processed, with 364 regional fields verified at 00:36; the live source run and remaining final gates continue.

## 2026-10-10 | Agent Codex | Soma-origin maps and historical count reconciliation

The July tracker reports 353 selected neurons; exact local older-workbook comparison retains all 353 and adds 109 in the current 462. September staging contains 420: 412 current mapped identities plus eight 250432 entries with unverified monkey identity; 50 further identities yield 462. Current named ARM-insula roots are 301 (258 retained +43 added), with 48 additional Henry coarse INS-supported conflicts/unassigned cases and 113 other candidates. These are evidence classifications, not anatomical acceptance.

Fresh all-234 source hashes/direct ARM root lookups for 250432 confirm eight named INS roots and 21 other spatial candidates. Alias ION2508004 has no verified registry monkey ID or explicit INS injection evidence; sources remain in dataset-level inventory. The sole added 251637 identity is 115.swc, an unconfirmed spatial candidate near Henry-reviewed 114, with origin-policy sensitivity and no recorded native pair/visual annotation.

Nine clearly titled soma-origin mosaics and six all-462 evidence views deliver 30 local NIfTIs and 15 figures. Solid soma diamonds and yellow arrows target actual source coordinates; independent full-SWC/full-voxel checks pass on all 462 sources/75,625 graph ends and all 30 new maps. Six focused and nine publication-tool regressions pass. All sixteen final figures including the historical distribution were actually viewed. Existing six ARM target hierarchies and original sources remain unchanged. Scale formula, logarithmic display, common percentile cap and actual saturation are documented; no t-map/synaptic-strength/terminal-field acceptance. Only own unpublished drafts were archived with exact old/new mappings; unrelated data/work preserved.

Evidence and reproduction: [origin-map index](../notes/projection_maps_by_origin/README.md), [scale](../notes/projection_maps_by_origin/map_scale.md), [receipt](../notes/projection_maps_by_origin/delivery_receipt.json). The subsequently requested literature-based target-parcel strength mapping is a separate authorized incremental follow-up. CM032/CM033 remains deferred.


## 2026-10-10 | Codex | Legacy strength on ARM receiving parcels

The user recalled input-based target subdivision and clarified that legacy projection strength already exists. Local Gao2022 PDF p17/figure3f-g verifies neuron-by-target-cube axonal lengths followed by Spearman/Ward clustering for striatal and mediodorsal-thalamic subdomains. Gao2023, Gou2025 and Yan2022 methods were checked for length, arbor and fluorescence-density distinctions. Exact local PDF/page hashes are saved in notes/projection_maps_by_origin/legacy_target_strength_literature.json; private PDFs are not redistributed.

The additive map_legacy_strength_to_arm_parcels.py preserves the legacy all-compartment proximal whole-edge, per-edge three-decimal rounding and region-wide graph-leaf filter, then per-neuron round(log10(retained voxel length+1),4). It evaluates that same rule at six actual ARM volumes; this extension is distinct from historical parent pooling. All 462 source identities retain measures/QC, while nine named ARM insula-source views contain 301 atlas-assigned neurons. Group means weight contributing monkeys equally after within-monkey per-neuron logged-strength averaging; absent animals are not zeros. Fifty-four NIfTIs colour complete receiving parcels, with zero-labelled background missing and no trace overlay, smoothing, MIP or t-test. See notes/projection_maps_by_origin/legacy_target_strength_methods.md for procedures and scientific limits.

These maps are unit-dependent regional reconstruction summaries, not calibrated native axon length or verified terminal-field strength. Independent API/source/parcel checks and visual review must pass before delivery; their saved receipts record the outcome. Anatomical acceptance and the unavailable authoritative transform/export-origin evidence remain unresolved. Existing sources/derivatives are preserved and CM032/CM033 remain deferred. This entry precedes the exact staged-byte and live remote checks recorded in the publication log.


## 2026-10-10 | Codex | Development-history audit walkthrough

The user requested a step-by-step audit to follow the development history. Added docs/insula_pipeline_development_audit_20261010.md: 14 review stages with substantive commit anchors, source/evidence links, specific actions, expected comparisons and separate computational/anatomical decisions. The guide covers baseline/literature, inventory and the 251637 screen, source classification, software/table repairs, ARM maps and six hierarchy levels, exploratory clustering, native terminal evidence and end-branches, legacy monkey overview, second map inspection, historical count/source-case reconciliation, legacy receiving-parcel strength, and publication. CM032/CM033 history is an optional deferred appendix. The frozen evidence snapshot is 1eba0fd5e5aca1b24ed959664e553af8b44cc85e; later documentation commits do not change that scientific snapshot.

Read-only checks resolved all 58 local guide links and 16 Git commit anchors, and rehashed all ten bound receipts in the origin/legacy-parcel delivery receipts. No analysis, numerical map, source, classification or scientific acceptance was changed. README now exposes the guide. This documentation follows the standing request to log and publish updates on the feature branch; unrelated work remains preserved.
