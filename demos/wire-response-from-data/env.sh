# Run-time environment for the demo.  Source from bash:
#
#     source env.sh            # defaults below
#     XEROSERE_VARIANT=gcc15-wctfrdata source env.sh
#
# This mirrors what direnv does in ~/dune/xerosere/runs/envs/<variant>/ so the
# recipes do not depend on direnv or on the caller's shell.

demo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export XEROSERE_TOP="${XEROSERE_TOP:-$HOME/dune/xerosere}"
export XEROSERE_EXTERN="${XEROSERE_EXTERN:-gcc15}"
# gcc15-wctmaster is built from the same commit wctfrdata branched from;
# switch to gcc15-wctfrdata once that variant is built (C++ changes).
export XEROSERE_VARIANT="${XEROSERE_VARIANT:-gcc15-wctmaster}"

view="$XEROSERE_TOP/extern/envs/$XEROSERE_EXTERN/view"
inst="$XEROSERE_TOP/installs/envs/$XEROSERE_VARIANT"

export PATH="$inst/bin:$view/bin:$PATH"
export LD_LIBRARY_PATH="$inst/lib:$view/lib:$view/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Demo configuration first, then WCT's own, then data files.  The WCT source
# tree's cfg/ is used (not an installed copy) so config edits need no rebuild.
wct_src="${WCT_SRC:-$XEROSERE_TOP/worktrees/wctfrdata/wire-cell-toolkit}"
export WIRECELL_PATH="$demo_dir/cfg:$wct_src/cfg:$XEROSERE_TOP/reference/wire-cell-data"

# Python: firep's venv; wire-cell-python is expected to be installed into it
# editable (design.md, "Environment").
export DEMO_PYTHON="${DEMO_PYTHON:-$demo_dir/../../.venv/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$demo_dir/.mplconfig}"
export DEMO_FIREP="${DEMO_FIREP:-$(dirname "$DEMO_PYTHON")/firep}"
