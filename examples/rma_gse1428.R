# GSE1428 re-processed from the CEL files. Exploratory sensitivity analysis; not part of either frozen plan.
#   Rscript examples/rma_gse1428.R <directory with the unpacked CEL files> <output directory>
# Writes, with probe sets in rows and samples (GSM accession) in columns:
#   GSE1428_rma.tsv                    RMA (background correction, quantile normalisation, median polish), log2
#   GSE1428_rma_no_normalisation.tsv   the same without the quantile-normalisation step, log2
#   GSE1428_mas5.tsv                   MAS 5.0 signal scaled to a target of 500, linear
#   GSE1428_cel_qc.tsv                 per array: scan date and median log2 intensity of the PM and MM probes
#   GSE1428_rma_sessionInfo.txt        versions
suppressPackageStartupMessages(library(affy))

if (!requireNamespace("hgu133acdf", quietly = TRUE)) {      # chip definition; a data package without compiled code
  for (u in c("https://bioconductor.org/packages/3.22/data/annotation/src/contrib/hgu133acdf_2.18.0.tar.gz",
              "https://bioconductor.org/packages/release/data/annotation/src/contrib/hgu133acdf_2.18.0.tar.gz")) {
    try(install.packages(u, repos = NULL, type = "source", quiet = TRUE), silent = TRUE)
    if (requireNamespace("hgu133acdf", quietly = TRUE)) break
  }
}

write_matrix <- function(e, gsm, file) {
  colnames(e) <- gsm
  write.table(data.frame(ID_REF = rownames(e), round(e, 5), check.names = FALSE), file, sep = "\t", quote = FALSE, row.names = FALSE)
  cat("  written", file, "|", nrow(e), "probe sets x", ncol(e), "arrays\n")
}

process <- function(ab, gsm, out) {
  scan <- tryCatch(as.character(protocolData(ab)$ScanDate), error = function(e) character(0))
  if (length(scan) != length(gsm)) scan <- rep(NA_character_, length(gsm))
  qc <- data.frame(sample = gsm, scan_date = scan,
                   log2_pm_median = round(apply(log2(pm(ab)), 2, median), 4),
                   log2_mm_median = round(apply(log2(mm(ab)), 2, median), 4))
  write.table(qc, file.path(out, "GSE1428_cel_qc.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  write_matrix(exprs(rma(ab, verbose = FALSE)), gsm, file.path(out, "GSE1428_rma.tsv"))
  write_matrix(exprs(rma(ab, normalize = FALSE, verbose = FALSE)), gsm, file.path(out, "GSE1428_rma_no_normalisation.tsv"))
  m5 <- tryCatch(exprs(mas5(ab, verbose = FALSE)), error = function(e) { cat("  MAS5 not computed:", conditionMessage(e), "\n"); NULL })
  if (!is.null(m5)) write_matrix(m5, gsm, file.path(out, "GSE1428_mas5.tsv"))
  writeLines(capture.output(sessionInfo()), file.path(out, "GSE1428_rma_sessionInfo.txt"))
}

if (!identical(Sys.getenv("RMA_SOURCE_ONLY"), "1")) {
  a <- commandArgs(TRUE)
  if (length(a) < 2) stop("usage: Rscript rma_gse1428.R <CEL directory> <output directory>")
  celdir <- a[1]; out <- a[2]; dir.create(out, showWarnings = FALSE, recursive = TRUE)
  files <- sort(list.files(celdir, pattern = "\\.cel$", ignore.case = TRUE, full.names = TRUE))
  cat("CEL files:", length(files), "\n")
  if (!length(files)) stop("no CEL files in ", celdir)
  gsm <- sub("[._].*$", "", basename(files))
  if (anyDuplicated(gsm)) stop("sample names are not unique: ", paste(gsm[duplicated(gsm)], collapse = " "))
  ab <- ReadAffy(filenames = files)
  cat("chip:", cdfName(ab), "| arrays:", length(ab), "| R", as.character(getRversion()), "| affy", as.character(packageVersion("affy")), "\n")
  process(ab, gsm, out)
  cat("done\n")
}
