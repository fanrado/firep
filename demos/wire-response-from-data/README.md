# Wire response from data (demo)

Closed-loop test of learning a field response from laser data on ProtoDUNE-HD's
"bad APA" (WCT anode 0, floating W plane): simulate laser ADC data with the
Garfield best model of that APA, then recover it starting from a deliberately
perturbed model.  See `design.md` for the plan and status.

    source env.sh && bash scripts/check-env.sh   # environment report
    snakemake -c4 -n                             # what would run
    snakemake -c1 note                           # build note/wrfd.pdf

`unpaired/` is a separate tech note (`make -C unpaired`) exploring fits that
need no shot-by-shot pairing, so that cosmic muons can be the source.
`subpitch/` (`make -C subpitch`) examines the bad APA's sub-pitch FR structure
(landing boundaries between the six Garfield impacts) and what it means for
WCT simulation and signal processing.
`quasi3d/` (`snakemake -c64 q3d_note`) solves the wire stack with U/V crossing
W: 2D phase slices and a 3D crossed-plane field (`src/firep/crossed.py`).
