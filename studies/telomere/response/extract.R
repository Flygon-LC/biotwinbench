# Base R reads three pinned public HIPC-II files. Write derived inputs in a private temp directory only.
args <- commandArgs(TRUE)
load_table <- function(name) readRDS(file.path(args[1],paste0(name,".rds")))
m <- load_table("btm_list_2020_12_23")
imm <- load_table("immdata_all")
h <- imm$hai
external <- c("SDY1260","SDY984","SDY1364")
e <- load_table("all_noNorm_withResponse_eset")
p <- attr(attr(e,"phenoData"),"data")
g <- attr(e,"assayData")$exprs
stopifnot(all(colnames(g)==p$uid),!anyDuplicated(p$uid),!anyDuplicated(rownames(g)))
p$index <- seq_len(nrow(p))
p <- subset(p,(assay=="hai"&pathogen=="Influenza"&vaccine_type=="Inactivated") | study_accession %in% external)
el <- subset(imm$elisa, study_accession %in% external & analyte %in% c("IgG","IgG_serotype_A","IgG_serotype_C"))
el$virus <- el$analyte
h <- subset(h,pathogen=="Influenza"&vaccine_type=="Inactivated")
fields <- intersect(names(h),names(el))
h <- rbind(h[,fields],el[,fields])
stopifnot(all(p$age_imputed[p$assay=="hai"]==p$age_reported[p$assay=="hai"]))
stopifnot(all(p$study_time_collected_unit=="Days"),all(h$study_time_collected_unit=="Days"))
p$t <- as.numeric(as.character(p$study_time_collected))
h$t <- as.numeric(as.character(h$study_time_collected))
h$value <- as.numeric(as.character(h$value_preferred))
out <- function(name) file.path(args[2],name)
pan <- list(
 tcell=c("CD28","ICOS","LCK","ITK"),
 myeloid=c("CD14","LST1","S100A8","S100A9"),
 cycling=c("MKI67","TOP2A","MCM2","MCM5"),
 repair=c("MSH2","MSH6","MLH1","RAD51","BRCA1","XRCC1"),
 senescence=c("CDKN1A","CDKN2A","SERPINE1","IL6","LMNB1"),
 plasma=m[[grep("M156.1)",names(m),fixed=TRUE)]],
 shelterin=c("TERF1","TERF2","POT1","TINF2","ACD"),
 polymerase=c("POLE","POLE2","POLD1","POLD2","POLD3","POLD4"))
sets <- c(pan,m[!grepl("M156.1)",names(m),fixed=TRUE)])
allgenes <- intersect(unique(unlist(sets)),rownames(g))
stopifnot(length(allgenes)>1000,length(pan$plasma)==26)
writeLines(vapply(sets,function(x) paste(intersect(x,allgenes),collapse=" "),character(1)),out("panels"))
writeLines(names(sets),out("names"))
writeLines(allgenes,out("genes"))
g <- g[allgenes,,drop=FALSE]
stopifnot(all(is.finite(p$age_imputed)),all(p$gender %in% c("Female","Male","Not Specified")))
stopifnot(all(tapply(p$study_accession,p$participant_id,function(x)length(unique(x)))==1))
vis <- list()
keep <- c()
for (s in sort(unique(p$study_accession))) {
 a <- p[p$study_accession==s & p$age_imputed>=18,]
 b <- h[h$study_accession==s,]
 viruses <- sort(unique(b$virus[b$t==0]))
 for (id in sort(unique(a$participant_id))) {
  d <- a[a$participant_id==id,]
  i <- b[b$participant_id==id,]
  window <- switch(s,SDY67=3,SDY1276=14,if (s %in% external) 7 else 6:8)
  if(!any(d$t==0) || !any(d$t %in% window)) next
  stopifnot(nrow(i)>0,length(unique(d$arm_accession))==1,all(i$arm_accession==d$arm_accession[1]),
            all(i$gender==d$gender[1]),all(d$age_imputed==d$age_imputed[1]),
            all(i$vaccine==d$vaccine[1]),all(i$age_imputed==d$age_imputed[1]))
  sel <- function(days,goal) days[order(abs(days-goal),days)][1]
  week <- sel(d$t[d$t %in% window],7)
  late <- sel(i$t[i$t %in% 21:46],28)
  if (is.na(late)) next
  titres <- function(t) vapply(viruses,function(v) median(i$value[i$virus==v & i$t==t]),numeric(1))
  pre <- titres(0)
  post <- titres(late)
  if(any(!is.finite(c(pre,post))))next
  if(s=="SDY1276")stopifnot(all(d$geBatchName==ifelse(d$gender=="Male","SDY1276_ARM4428","SDY1276_ARM4431")))
  if(!(s %in% external)) stopifnot(all(c(pre,post)>0))
  if(s %in% external)stopifnot(late %in% 28:30)
  same <- if (s %in% c("SDY984","SDY1260")) titres(7) else NA_real_
  measure <- function(t) rowMeans(g[,d$index[d$t==t],drop=FALSE])
  start <- measure(0)
  delta <- measure(week)-start
  keep <- c(keep,id)
  vis[[length(vis)+1]] <- list(s=s,a=d$age_imputed[1],female=as.integer(d$gender[1]=="Female"),week=week,late=late,same=same,pre=pre,post=post,start=start,delta=delta)
 }
 cat(s,length(unique(a$participant_id)),sum(keep %in% a$participant_id),"\n")
}
stopifnot(!anyDuplicated(keep))
writeLines(vapply(vis,function(z)paste(z$s,z$a,z$female,z$week,z$late,paste(z$pre,collapse=","),paste(z$post,collapse=","),paste(z$same,collapse=","),sep="\t"),character(1)),out("early"))
for(k in c("start","delta"))writeBin(unlist(lapply(vis,function(z)z[[k]]),use.names=FALSE),out(k),size=8,endian="little")

# A separate pass for complete visit histories. Keep identical people across days.
timed <- list()
for(s in c("SDY1276","SDY67")) {
 a <- p[p$study_accession==s,]
 b <- h[h$study_accession==s,]
 days <- if(s=="SDY67") c(0,3) else c(0,1,3,14)
 viruses <- sort(unique(b$virus[b$t==0]))
 for(id in sort(unique(a$participant_id))) {
  d <- a[a$participant_id==id,]
  i <- b[b$participant_id==id,]
  if(!all(days %in% d$t)) next
  stopifnot(all(d$t==as.numeric(as.character(d$time_post_last_vax))),
            all(i$arm_accession==d$arm_accession[1]),all(i$gender==d$gender[1]))
  titres <- function(t) vapply(viruses,function(v) median(i$value[i$virus==v & i$t==t]),numeric(1))
  antigens <- unlist(lapply(c(0,max(days),28),titres),use.names=FALSE)
  if(any(!is.finite(antigens))) next
  measure <- function(t) rowMeans(g[,d$index[d$t==t],drop=FALSE])
  timed[[length(timed)+1]] <- list(k=d$geBatchName[1],age=d$age_imputed[1],
    female=as.integer(d$gender[1]=="Female"),ab=antigens,
    levels=unlist(lapply(days,measure),use.names=FALSE))
 }
}
writeLines(vapply(timed,function(z)paste(z$k,z$age,z$female,paste(z$ab,collapse=","),sep="\t"),character(1)),out("timing"))
writeBin(unlist(lapply(timed,function(z)z$levels),use.names=FALSE),out("levels"),size=8,endian="little")
