# Garfield and the MCMC-tuned bad-APA response (garfield/ tech note).
#
# Included from the Snakefile.  Reproduces X. Ning's PDHD-APA1 recipe
# (reference/wirecell-field-sim/PDHD-APA1), runs Garfield on our own cells
# (scripts/garfield_run.py), and compares the MCMC tune with averages of
# continuous responses over the neighbourhood of each Garfield impact.
#
#     snakemake -c64 gf_note

GFREF = "../../reference/wirecell-field-sim/PDHD-APA1"
GF = f"{R}/garfield"
GFFIGS = "garfield/figs"
GFC = dict(
    # wire-cell-python to patch with X. Ning's -w option, and a python with numpy + click
    wcpy_src=X("~/dune/xerosere/python/wire-cell-python"),
    wcpy_python=X("~/.local/share/uv/tools/wirecell/bin/python3"),
    sif=X("~/tmp/garfield-sl7.sif"),
    jobs=48,
)
GFENV = f"{ENV}; export GARFIELD_SIF={GFC['sif']}; export PYTHONPATH=scripts${{PYTHONPATH:+:$PYTHONPATH}}"


def q3d_vfloat(model="full3d", mesh="4.71"):
    """A floating V_W from the quasi3d note's bisections (read, not a rule
    input, so these rules never trigger the expensive 3D solves)."""
    return json.load(open(f"{R}/q3d/vfloat4/bisect-{model}-m{mesh}.json"))["vfloat"]


# wire-cell-python with wire-cell-python-weight.patch applied.
rule gf_wcpy:
    input:
        patch=f"{GFREF}/2_convert/wire-cell-python-weight.patch",
    output:
        directory(f"{GF}/wcpy"),
    shell:
        "git clone -q {GFC[wcpy_src]} {output} && git -C {output} apply $PWD/{input.patch}"


# Step 1 again, from our own deck writer: X. Ning's six paths at V_W = 0.
rule gf_ning6:
    input:
        script="scripts/garfield_run.py",
    output:
        npz=f"{GF}/ning6.npz",
        tgz=f"{GF}/ning6.tar.gz",
    threads: 6
    shell:
        "{GFENV}; {PY} {input.script} {output.npz} --tarball {output.tgz} --jobs {threads}"


# Steps 1 and 2 checked against the repository: .dat files, convert-garfield
# with the best-fit tune, and garfield_tools.tune on our table.
rule gf_repro:
    input:
        npz=rules.gf_ning6.output.npz,
        tgz=rules.gf_ning6.output.tgz,
        wcpy=rules.gf_wcpy.output,
        ref_tgz=f"{GFREF}/1_garfield/dune_0_rightv.tar.gz",
        ref_fr=f"{GFREF}/field_response/np04hd-garfield-6paths-mcmc-bestfit.json.bz2",
        script="scripts/garfield_repro.py",
    output:
        json=f"{GF}/repro.json",
        fr=f"{GF}/ning6-bestfit.json.bz2",
    shell:
        "{GFENV}; PYTHONPATH={input.wcpy} {GFC[wcpy_python]} -m wirecell.sigproc convert-garfield"
        " -s '1.565*mm/us' -d 37 -n 0.49549801 -w -0.04 2.10 1.00 2.50 650"
        " {input.tgz} {output.fr} > {output.json}.log 2>&1;"
        " {PY} {input.script} {input.npz} {input.ref_tgz} {output.fr} {input.ref_fr} {output.json}"


# Garfield's own floating equilibrium (aligned 2D cell).
rule gf_vfloat:
    input:
        script="scripts/garfield_vfloat.py",
    output:
        f"{GF}/vfloat.json",
    threads: 48
    shell:
        "{GFENV}; {PY} {input.script} {output} --jobs {threads} > {output}.log 2>&1"


def gf_vw(tag):
    """V_W for a table tag: a number, 'gf' (Garfield's float) or 'q3' (full 3D's)."""
    if tag == "gf":
        return f"$(python3 -c 'import json; print(json.load(open(\"{GF}/vfloat.json\"))[\"vfloat\"])')"
    if tag == "q3":
        return str(q3d_vfloat())
    return tag


# Dense aligned-2D tables: 0.005 mm impact steps (0.001 p).
rule gf_dense:
    wildcard_constraints:
        vw=r"gf|q3|-?\d+(\.\d+)?",
    input:
        script="scripts/garfield_run.py",
        vf=lambda w: [f"{GF}/vfloat.json"] if w.vw == "gf" else [],
    output:
        f"{GF}/dense-vw{{vw}}.npz",
    threads: 48
    params:
        vw=lambda w: gf_vw(w.vw),
    shell:
        "{GFENV}; {PY} {input.script} {output} --vw {params.vw} --impact-step 0.005"
        " --jobs {threads} > {output}.log 2>&1"


# Phase slices averaged along W: 8 x 8 (delta_U, delta_V) slices, 0.02 mm steps.
rule gf_slices:
    wildcard_constraints:
        vw=r"gf|q3|-?\d+(\.\d+)?",
    input:
        script="scripts/garfield_slices.py",
        helper="scripts/garfield_run.py",
        vf=lambda w: [f"{GF}/vfloat.json"] if w.vw == "gf" else [],
    output:
        f"{GF}/slices-vw{{vw}}.npz",
    threads: 48
    params:
        vw=lambda w: gf_vw(w.vw),
    shell:
        "{GFENV}; {PY} {input.script} {output} --vw {params.vw} --grid 8 --step 0.02"
        " --jobs {threads} > {output}.log 2>&1"


GF_TABLES = ["dense-vw0", "dense-vwgf", "dense-vwq3", "slices-vw0", "slices-vwq3"]


# Neighbourhood averages against the tune, and the tune form fitted to them.
rule gf_average:
    input:
        ning=rules.gf_ning6.output.npz,
        tables=expand(f"{GF}/{{t}}.npz", t=GF_TABLES),
        vf=f"{GF}/vfloat.json",
        repro=rules.gf_repro.output.json,
        script="scripts/garfield_average.py",
        helper="scripts/garfield_tools.py",
    output:
        tex=f"{GFFIGS}/gf.tex",
        json=f"{GF}/average.json",
    shell:
        "{GFENV}; {PY} {input.script} {GF} {GFFIGS} {output.json}"


rule gf_note:
    input:
        glob.glob("garfield/sections/*.tex"), "garfield/garfield.tex",
        rules.gf_average.output.tex,
    output:
        "garfield/garfield.pdf",
    shell:
        "make -C garfield"
