# Local missMDA runner. Factor positions are one-based, values are zero-based codes.
suppressPackageStartupMessages(library(missMDA))
args <- commandArgs(trailingOnly = TRUE)
seed <- as.integer(args[[4]])
set.seed(seed)
message("GRAPH02_R_STAGE:READ")
x <- read.csv(args[[1]], check.names = FALSE)
method <- args[[3]]
kmax <- min(8L, nrow(x) - 2L, ncol(x) - 1L)
rank_retries <- 0L
if (kmax < 1L) stop("Insufficient factorial support")
if (method == "PCA") {
    message("GRAPH02_R_STAGE:TUNE")
    tuning <- estim_ncpPCA(x, ncp.min = 1, ncp.max = kmax, scale = FALSE, method.cv = "Kfold", nbsim = 10, verbose = FALSE)
    message("GRAPH02_R_STAGE:IMPUTE")
    result <- imputePCA(x, ncp = tuning$ncp, scale = FALSE, method = "Regularized")$completeObs
} else if (method == "FAMD") {
    indices <- scan(args[[5]], quiet = TRUE)
    codebooks <- vector("list", ncol(x))
    # missMDA may rename factor levels shared by different columns. Use
    # globally unique tokens and a reversible, observed-only codebook.
    for (j in indices) {
        codes <- sort(unique(x[[j]][!is.na(x[[j]])]))
        if (length(codes) < 2L || any(!is.finite(codes)) || any(codes != floor(codes)))
            stop("GRAPH02_FACTOR_CODE_INVALID")
        labels <- paste0("g", j, "c", codes)
        codebooks[[j]] <- setNames(codes, labels)
        x[[j]] <- factor(x[[j]], levels = codes, labels = labels)
    }
    expanded <- ncol(x) - length(indices) + sum(vapply(x[indices], nlevels, integer(1)))
    kmax <- min(kmax, nrow(x) - 3L, expanded - 2L)
    if (kmax < 1L) stop("Insufficient factorial support")
    # Only retry documented numerical/rank failures; keep the same tuning seed.
    # The selected rank must still be chosen by the regularized CV criterion.
    retryable <- function(err) {
        grepl("fails to converge|ncp is too large", conditionMessage(err), ignore.case = TRUE)
    }
    repeat {
        set.seed(seed)
        message("GRAPH02_R_STAGE:TUNE")
        tuning <- tryCatch(estim_ncpFAMD(x, ncp.min = 1, ncp.max = kmax, method.cv = "Kfold", nbsim = 10, verbose = FALSE),
                           error = function(e) e)
        if (inherits(tuning, "error")) {
            if (kmax <= 1L || !retryable(tuning)) stop(tuning)
            kmax <- kmax - 1L
            rank_retries <- rank_retries + 1L
            next
        }
        if (length(tuning$ncp) != 1L || !is.finite(tuning$ncp) || tuning$ncp < 1L || tuning$ncp > kmax)
            stop("Insufficient factorial support")
        message("GRAPH02_R_STAGE:IMPUTE")
        result <- tryCatch(imputeFAMD(x, ncp = tuning$ncp, method = "Regularized")$completeObs,
                           error = function(e) e)
        if (!inherits(result, "error")) break
        if (tuning$ncp <= 1L || !retryable(result)) stop(result)
        kmax <- tuning$ncp - 1L
        rank_retries <- rank_retries + 1L
    }
    message("GRAPH02_R_STAGE:DECODE")
    for (j in indices) {
        decoded <- unname(codebooks[[j]][as.character(result[[j]])])
        if (anyNA(decoded)) stop("GRAPH02_FACTOR_CODE_INVALID")
        result[[j]] <- decoded
    }
} else {
    stop("Unsupported factorial method")
}
message("GRAPH02_R_STAGE:WRITE")
write.csv(result, args[[2]], row.names = FALSE)
cat(tuning$ncp, as.character(packageVersion("missMDA")), kmax, rank_retries)
