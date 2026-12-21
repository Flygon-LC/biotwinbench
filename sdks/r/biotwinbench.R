# BioTwinBench R / Bioconductor Client Helper (zero non-base dependencies beyond jsonlite)
# Allows R / Bioconductor workflows to load blind packets, validate submissions against
# the BioTwinBench claim-scope taxonomy, and invoke the canonical containerized/CLI grader.

ALLOWED_CLAIM_SCOPES <- c(
  "biochemical-in-vitro",
  "cellular-model",
  "organoid-ex-vivo",
  "animal-model-mouse",
  "comparative-species-scaling",
  "human-observational-cohort",
  "human-genetic-association",
  "human-interventional-trial",
  "mathematical-model-property",
  "synthetic-benchmark-data",
  "not-replicated",
  "predictive-not-surrogate"
)

btb_load_blind_packet <- function(packet_dir) {
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("Install jsonlite: install.packages('jsonlite')")
  }
  jsonlite::fromJSON(file.path(packet_dir, "blind_tasks.json"), simplifyVector = FALSE)
}

btb_read_tsv <- function(packet_dir, rel_path) {
  utils::read.delim(file.path(packet_dir, rel_path), stringsAsFactors = FALSE, check.names = FALSE)
}

btb_write_submission <- function(suite_id, submission_name, answers, out_path, language = "R") {
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("Install jsonlite: install.packages('jsonlite')")
  }
  for (tid in names(answers)) {
    ans <- answers[[tid]]
    if (!is.null(ans$claim_scope) && !(ans$claim_scope %in% ALLOWED_CLAIM_SCOPES)) {
      stop(sprintf("Task %s has invalid claim_scope '%s'", tid, ans$claim_scope))
    }
    if (is.null(ans$rationale) || !nzchar(ans$rationale)) {
      stop(sprintf("Task %s missing non-empty rationale", tid))
    }
  }
  payload <- list(
    suite_id = suite_id,
    submission_name = submission_name,
    metadata = list(language = language, track = "agentic-r"),
    answers = answers
  )
  jsonlite::write_json(payload, out_path, auto_unbox = TRUE, pretty = TRUE, digits = NA)
  invisible(out_path)
}

btb_grade_via_cli <- function(suite_id, submission_path) {
  out <- system2("biotwinbench", c("grade", suite_id, submission_path, "--json"), stdout = TRUE, stderr = TRUE)
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    jsonlite::fromJSON(paste(out, collapse = "\n"))
  } else {
    paste(out, collapse = "\n")
  }
}
