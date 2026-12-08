# Local missMDA runner. Columns are numeric, with zero-based nominal indices.
suppressPackageStartupMessages(library(missMDA))
args <- commandArgs(trailingOnly = TRUE)
set.seed(as.integer(args[[4]]))
x <- read.csv(args[[1]], check.names = FALSE)
method <- args[[3]]
kmax <- min(8, nrow(x) - 2, ncol(x) - 1)
if (kmax < 1) stop("Insufficient factorial support")
if (method == "PCA") {
    tuning <- estim_ncpPCA(x, ncp.min = 1, ncp.max = kmax, scale = FALSE, method.cv = "Kfold", nbsim = 10, verbose = FALSE)
    result <- imputePCA(x, ncp = tuning$ncp, scale = FALSE, method = "Regularized")$completeObs
} else if (method == "FAMD") {
    indices <- scan(args[[5]], quiet = TRUE)
    for (j in indices) x[[j]] <- factor(x[[j]])
    tuning <- estim_ncpFAMD(x, ncp.min = 1, ncp.max = kmax, method.cv = "Kfold", nbsim = 10, verbose = FALSE)
    result <- imputeFAMD(x, ncp = tuning$ncp, method = "Regularized")$completeObs
    for (j in indices) result[[j]] <- as.numeric(as.character(result[[j]]))
} else {
    stop("Unsupported factorial method")
}
write.csv(result, args[[2]], row.names = FALSE)
cat(tuning$ncp, as.character(packageVersion("missMDA")))
