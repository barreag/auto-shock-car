# Graph coverage and evidence gaps

Updated 2026-12-27 (second sparse pass). Run `auto-shock-car graph-coverage` for live counts.
All 17 catalog shocks now have a point-in-time graph snapshot. Coverage of shocks is complete;
coverage of *firms within* each sparse graph is deliberately incomplete — only firms with
public evidence dated strictly before the shock are coded as exposed. Absence of an edge means
"no defensible pre-event evidence found", never "proven unexposed".

The catalog has 58 scored firms (16 OEMs, 21 Tier-1, 21 Tier-2+). GM (General Motors Company,
NYSE, HQ Detroit, trading from its 2010-11-18 IPO) is a scored firm in every snapshot, so the
S16 UAW exposure edge for GM is scored, not a non-scored node.

## Available graphs
- Anchor supply graphs: S03, S05, S07, S09, S10.
- Sparse exposure graphs: S01, S02, S04, S06, S08, S11, S12, S13, S14, S15, S16, S17.
  - S01 Tohoku production (4 exposure edges): Toyota, Nissan (Iwaki, Fukushima), DENSO
    (Fukushima), Renesas (Yamagata/Tsuruoka). Not coded: Aisin (parent chain to 7259.T not
    shown on the opened source), Panasonic (only stale 2004 factory list found pre-event),
    Honda/Subaru/Suzuki (Japan production verified, but plants are outside Tohoku).
  - S02 Thailand production (5): Toyota, Honda (Ayutthaya car plant, higher weight), Nissan,
    DENSO, Aisin. Not coded: Suzuki (Rayong plant not producing until planned Mar 2012),
    Panasonic (non-automotive Ayutthaya products, establishment-date evidence only).
  - S04 Texas/Gulf Coast production (6): LyondellBasell, BASF, Goodyear (Beaumont chemical),
    Toyota (San Antonio), GM (Arlington, sole producer of its large SUVs), Texas Instruments
    (Dallas/Sherman fabs). Not coded: Tesla (Austin plant under construction only, no Texas
    output before Uri), DuPont (La Porte closed 2016; no defensible pre-event Texas edge),
    Ford/Stellantis/onsemi (no Texas production found).
  - S06 Tohoku/northern-Japan production (6): Toyota (Iwate/Miyagi), Nissan (Iwaki),
    DENSO (Fukushima), Aisin (Iwate), plus lower-weight northern-Kanto Subaru (Gunma) and
    Honda (Tochigi), which are adjacent to Tohoku, not in it. Not coded: Suzuki (Shizuoka
    plants only), Renesas/Panasonic (candidate sources could not be opened/verified).
  - S08 Suez route dependence (3): Tesla (Shanghai-built Model 3s shipped to Zeebrugge through
    Suez), Toyota (CKD ocean lane via Suez to Antwerp for Kolin; lower weight because a
    sea-rail alternative launched in Dec 2020), and Panasonic (Tesla Form 10-K for 2020 names
    Panasonic cell supply into the Shanghai export flow). Post-event (2021-03-25/26) impact
    statements were not used.
  - S11: Tesla route edge plus CATL and Panasonic cell-supplier links from Tesla's Form 10-K
    filed 2023-01-31, before the Red Sea pause.
  - S12: CATL/Ford plus Tesla, whose Form 10-K filed 2024-01-29 names CATL as a cell supplier.
  - S13: weighted Mexico-production and import-share exposure; anticipation/confounding caveat.
  - S14 Malaysia production (8): ON Semiconductor, STMicroelectronics (Muar), NXP, Infineon
    (Kulim), Texas Instruments, Analog Devices (Penang test), Amphenol (Penang connectors),
    Goodyear (Malaysian tyre factory). Not coded: Microchip (Malaysia exposure is
    subcontractor-only), TE Connectivity (Penang came via an acquisition agreed after the event).
  - S15 Shanghai production (9): Tesla (measured weight: Gigafactory Shanghai was 51.7% of
    2021 global deliveries), Volkswagen (SAIC-VW Shanghai plants), GM (SAIC-GM Ultium Center),
    CATL (Lin-gang module assembly; Shanghai cell factory still under construction), BASF
    (Caojing/Pudong), Magna, Visteon, Lear, Aptiv (Anting, medium confidence). Not coded:
    Ford (Chongqing production), BMW (Shenyang), Mercedes-Benz (Beijing), Adient (exited its
    Shanghai-linked seating JV in Sep 2021), Autoliv/BorgWarner (only old/indirect evidence).
  - S16: Ford/Stellantis/GM direct UAW exposure plus Adient/Magna supplier links; GM is scored.
  - S17: documented Baltimore/Charleston/Gulf port users; no inferred Hyundai/Kia/Toyota port edges.

## Missing graphs
None. Remaining gaps are within-graph firm breadth (above) and real leverage/size/liquidity
data, which remain hooks only. Do not fabricate supplier edges to fill breadth. Each new edge
needs dated pre-event public evidence and validation via `auto-shock-car validate-data`.

## Schema
Exposure edges use `EXPOSED_TO`, `DEPENDS_ON_ROUTE`, or `SUBJECT_TO_POLICY`, with `exposure_weight`, optional `supplier_share`, `substitutability`, `inventory_buffer_days`, `capacity_share`, and signed `sign` (-1 harmed, +1 beneficiary, 0 neutral/HQ).
Exposure weights in the sparse graphs are judgmental tiers (labelled as such in each citation)
unless the citation states a measured share (S13 import/Mexico shares; S15 Tesla 51.7%).
HQ_IN edges follow the catalog convention: evidence_date is the firm's listing_start when it
predates the shock, otherwise 2010-01-04 for firms listed after the shock (their headquarters
country predates their listing); GM's HQ edge cites its 2010-11-17 offering release.
