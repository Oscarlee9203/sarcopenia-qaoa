#!/usr/bin/env bash
# R environment for the RMA re-processing of GSE1428. Everything goes under $RMA_TOOLS (default /mlsteam/lab/tools);
# nothing is installed system-wide and the Python environment of the project is not touched.
#   bash examples/setup_rma_env.sh
set -u
T=${RMA_TOOLS:-/mlsteam/lab/tools}; ENV=$T/rma_env; export MAMBA_ROOT_PREFIX=$T/mamba_root
mkdir -p "$T"
case "$(uname -m)" in x86_64) a=linux-64;; aarch64) a=linux-aarch64;; *) echo "unsupported architecture $(uname -m)"; exit 1;; esac
[ -x "$T/micromamba" ] || { curl -sL -o "$T/micromamba" "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-$a" && chmod +x "$T/micromamba"; }
"$T/micromamba" --version >/dev/null 2>&1 || { echo "micromamba could not be downloaded"; exit 1; }
echo "micromamba $("$T/micromamba" --version)"
if [ ! -x "$ENV/bin/Rscript" ]; then
  echo "creating the R environment (a few minutes) ..."
  "$T/micromamba" create -y -q -p "$ENV" -c conda-forge -c bioconda r-base bioconductor-affy bioconductor-annotationdbi bioconductor-hgu133acdf 2>&1 | grep -v "^+" | tail -6
fi
[ -x "$ENV/bin/Rscript" ] || { echo "the R environment was not created"; exit 1; }
run() { "$T/micromamba" run -p "$ENV" "$@"; }
check='suppressPackageStartupMessages(library(preprocessCore)); x <- matrix(2^rnorm(6000, 8), ncol = 6); invisible(rma.background.correct(x)); invisible(normalize.quantiles(x)); cat("ok\n")'
if ! run Rscript -e "$check" 2>/dev/null | grep -q "^ok"; then
  echo "preprocessCore fails with threads in this container; rebuilding it without threading ..."
  rm -rf "$T/preprocessCore_src"
  timeout 120 git clone -q --depth 1 -b RELEASE_3_22 https://git.bioconductor.org/packages/preprocessCore "$T/preprocessCore_src" 2>/dev/null \
    || timeout 120 git clone -q --depth 1 https://github.com/bmbolstad/preprocessCore "$T/preprocessCore_src"
  run R CMD INSTALL --configure-args="--disable-threading" "$T/preprocessCore_src" > "$T/preprocessCore_install.log" 2>&1 || tail -15 "$T/preprocessCore_install.log"
fi
if run Rscript -e "$check" 2>/dev/null | grep -q "^ok"; then
  run Rscript -e 'suppressPackageStartupMessages(library(affy)); cat("R", as.character(getRversion()), "| affy", as.character(packageVersion("affy")), "| preprocessCore", as.character(packageVersion("preprocessCore")), "| hgu133acdf installed:", requireNamespace("hgu133acdf", quietly = TRUE), "\n")'
  echo "R environment ready"
else
  echo "R environment NOT ready: background correction and normalisation do not run"; exit 1
fi
