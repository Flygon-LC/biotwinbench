# Independent fit of the Texas comparison from extracted inputs.
# Use design rows and each inner split explicitly, separate from the NumPy scorer.
args <- commandArgs(TRUE)
path <- function(file) file.path(args[1],file)
genes <- readLines(path("genes"))
panels <- strsplit(readLines(path("panels"))[1:6]," ",fixed=TRUE)
rows <- read.table(path("early"),sep="\t",colClasses="character")
load_matrix <- function(name) matrix(readBin(path(name),"double",nrow(rows)*length(genes),endian="little"),nrow(rows),byrow=TRUE)
level <- load_matrix("start")+load_matrix("delta")
scale0 <- function(x){
  v <- x-mean(x)
  if(mean(v*v)<1e-20) v*0 else v/sqrt(mean(v*v))
}
ranks <- function(s) {
  x <- do.call(rbind,lapply(strsplit(s,",",fixed=TRUE),as.numeric))
  (apply(x,2,rank)-0.5)/nrow(x)
}
data <- list()
for (k in c("SDY1119","SDY269","SDY270","SDY56","SDY400","SDY404","SDY520","SDY63","SDY640","SDY1276")){
  sel <- rows[,1]==k
  a <- rows[sel,]
  age <- as.numeric(a[,2])
  sex <- as.numeric(a[,3])
  pre <- ranks(a[,6])
  y <- rowMeans(ranks(a[,7]))-0.5
  clinical <- cbind(age,age^2,sex,rowMeans(pre),apply(pre,1,min),apply(pre,1,max),rowMeans(pre)^2)
  modules <- sapply(panels,function(p) {
    expr <- level[sel,match(p,genes),drop=FALSE]
    expr <- expr[,colSums(!is.finite(expr))==0,drop=FALSE]
    scale0(rowMeans(apply(expr,2,scale0)))
  })
  data[[k]] <- list(x=cbind(scale(clinical,scale=FALSE),modules),y=y,sex=sex)
}
train <- data[1:9]
test <- data[[10]]
for(width in c(7,13)) {
  fit <- function(source,lambda) {
    a <- do.call(rbind,lapply(source,function(d)d$x[,1:width]/sqrt(nrow(d$x)*length(source))))
    b <- unlist(lapply(source,function(d)d$y/sqrt(length(d$y)*length(source))))
    qr.solve(rbind(a,diag(sqrt(lambda*colSums(a*a)))),c(b,rep(0,width)))
  }
  grid <- 10^(-4:1)
  cv <- sapply(grid,function(l)mean(sapply(1:9,function(j){
    held <- train[[j]]
    mean((held$y-held$x[,1:width]%*%fit(train[-j],l))^2)
  })))
  l <- grid[which.min(cv)]
  res <- test$y-as.numeric(test$x[,1:width]%*%fit(train,l))
  cat(sprintf("%d %.6f %.14f %.14f\n",width,l,mean(res^2),mean((res-ave(res,test$sex))^2)))
}
