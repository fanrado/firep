#!/usr/bin/env bash
# Report whether the pieces the demo needs are present.  Run after `source env.sh`.
# Exits non-zero if something required is missing.

status=0
ok()   { printf 'ok    %s\n' "$*"; }
bad()  { printf 'MISS  %s\n' "$*"; status=1; }
warn() { printf 'warn  %s\n' "$*"; }

command -v wire-cell >/dev/null && wire-cell --help >/dev/null 2>&1 \
    && ok "wire-cell: $(command -v wire-cell)" || bad "wire-cell does not run"

[ -x "$DEMO_PYTHON" ] && ok "python: $DEMO_PYTHON" || bad "python: $DEMO_PYTHON"
"$DEMO_PYTHON" -c 'import wirecell' 2>/dev/null \
    && ok "wire-cell-python importable: $("$DEMO_PYTHON" -c 'import wirecell,os;print(os.path.dirname(wirecell.__file__))')" \
    || warn "wire-cell-python not importable from DEMO_PYTHON"
"$DEMO_PYTHON" -c 'import firep' 2>/dev/null && ok "firep importable" || bad "firep not importable"

for f in dune-garfield-1d565.json.bz2 np04hd-garfield-6paths-mcmc-bestfit.json.bz2 \
         protodunehd-wires-larsoft-v1.json.bz2 pgrapher/experiment/pdhd/params.jsonnet; do
    found=""
    IFS=: read -ra dirs <<< "$WIRECELL_PATH"
    for d in "${dirs[@]}"; do [ -f "$d/$f" ] && found="$d/$f" && break; done
    [ -n "$found" ] && ok "$found" || warn "not on WIRECELL_PATH: $f"
done

[ -w "$XEROSERE_TOP" ] && ok "writable: $XEROSERE_TOP" \
    || warn "read-only: $XEROSERE_TOP (cannot build WCT or edit wire-cell-python)"

command -v snakemake >/dev/null && ok "snakemake: $(snakemake --version)" || bad "snakemake"
command -v pdflatex >/dev/null && ok "pdflatex" || bad "pdflatex"
exit $status
