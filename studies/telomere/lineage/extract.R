# Export only the published tree edges and leaf labels to the local Python process.
# Input files are verified against the pinned digests before this script runs.
options(digits=17)
for (path in commandArgs(trailingOnly=TRUE)) {
  for (item in readRDS(path)) {
    tree <- item$pdx$tree_ml
    cfg <- item$pdx$cfg
    n <- length(tree$tip.label)
    leaf <- cfg$LABEL[match(tree$tip.label,cfg$SHORT_LABEL)]
    stopifnot(length(unique(leaf))==n, sum(is.na(leaf))<=1)
    leaf[is.na(leaf)] <- ""
    edge <- tree$edge
    label <- rep("",nrow(edge))
    tip <- edge[,2]<=n
    label[tip] <- as.character(leaf[edge[tip,2]])
    stopifnot(sum(tip)==n,all(is.finite(tree$edge.length)),all(tree$edge.length>=0))
    cat("TREE\n")
    write.table(data.frame(edge,tree$edge.length,label),file="",sep="\t",
                row.names=FALSE,col.names=FALSE,quote=FALSE)
  }
}
