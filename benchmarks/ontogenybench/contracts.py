"""Blind task wording and versioned model rules, shared by single stages and the capstone."""

from biotwinbench.development_scope import FORBID as FORBID

TASKS = {
    1: (
        "meiotic_haplotype_routing",
        "pipeline_computation",
        "S",
        "Reconstruct maternal and paternal chromatids from a phased marker map and an ordered list of reciprocal crossovers. Follow the meiosis I and II routes, preserving the distinction between the retained maternal product, polar bodies and sperm products. Report inherited blocks, switch counts and allele dosage at the query locus. In sperm{k}_{j}, k is the original zero-based paternal slot index and j is the marker index. Skip p_slot without renumbering.",
        [
            "https://pubmed.ncbi.nlm.nih.gov/30514739/",
            "https://www.nature.com/articles/s41586-020-2347-0",
        ],
    ),
    2: (
        "germline_imprint_reset",
        "numeric_table",
        "M",
        "Follow a marked imprinting control region (ICR) and a background locus through each future parent's PGC erasure and gamete-specific establishment phases. Return the erasure nadir, final marked fraction and cumulative amounts erased and written for all four tracks. Rerun with the two ancestral initial marks exchanged while retaining gamete-specific rates.",
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC4459712/",
            "https://www.ncbi.nlm.nih.gov/books/NBK585708/",
        ],
    ),
    3: (
        "fertilization_calcium_energy",
        "ode_conservation",
        "M",
        "At gamete membrane fusion, start a synthetic egg-activation signal that releases calcium from an internal store. Couple return pumping to ATP and integrate through the pulse train. Report the activation tick for completion of maternal meiosis II, calcium peak, end pools and energy expenditure.",
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC6886447/"],
    ),
    4: (
        "syngamy_first_mitosis",
        "pipeline_computation",
        "S",
        "Distinguish gamete fusion, maternal MII completion, pronuclear apposition, nuclear envelope breakdown and first cytokinesis in time-lapse tracks. Determine the first tick at which both parental chromosome sets can be jointly captured. Account for parental DNA before replication, after S phase and in both daughters.",
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC8162515/",
            "https://www.ncbi.nlm.nih.gov/books/NBK26843/",
        ],
    ),
    5: (
        "age_dependent_cleavage_tree",
        "pipeline_computation",
        "S",
        "Reconstruct an age-dependent branching process from first cleavage through six generations under two schedules of sister synchrony. Use the same path-indexed innovations in both runs. Report unarrested and arrested leaves, early and late sister-time dispersion, clone imbalance and the first generation that exceeds the dispersion threshold.",
        ["https://pubmed.ncbi.nlm.nih.gov/22536641/"],
    ),
    6: (
        "maternal_zygotic_transition",
        "ode_conservation",
        "S",
        "Separate decay of inherited RNA from new transcription in a staged synthetic time course. Each tick spans 1/16 of a synthetic model hour from fusion. This compressed clock is independent of human cleavage timing. Fit an early low-amplitude input and a larger activation wave to incomplete total-RNA and nascent-signal observations. Predict the held-out eight-cell and morula readouts and the first tick when new RNA exceeds inherited RNA.",
        [
            "https://pubmed.ncbi.nlm.nih.gov/40809689/",
            "https://www.nature.com/articles/s41421-022-00494-z",
        ],
    ),
    7: (
        "preimplantation_parental_marks",
        "numeric_table",
        "M",
        "Propagate maternal and paternal ICR and background marks through five preimplantation replications. Distinguish active oxidation, passive dilution and protected maintenance. Quantify the difference between a combined modified-cytosine readout and a 5mC-specific readout.",
        ["https://www.nature.com/articles/nature13581", "https://www.nature.com/articles/nature13544"],
    ),
    8: (
        "imprinted_cis_expression",
        "numeric_table",
        "M",
        "Compute allele-resolved expression for an IGF2/H19-inspired boundary with parental methylation and a linked cis effect. Exchange the two sequence alleles while leaving the imprint on its parental chromosome. Report each allele's output, total expression, paternal share and signed reciprocal contrast.",
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC10888310/",
            "https://www.nature.com/articles/35013100",
        ],
    ),
    9: (
        "polarity_icm_te",
        "ode_conservation",
        "M",
        "On a compacted cell contact graph, integrate a polarity-sensitive nuclear YAP proxy for each cell. Compute volume-weighted expected trophectoderm (TE) and inner cell mass (ICM) allocation. Repeat with a rewired graph preserving degrees and exposure marginals.",
        ["https://pubmed.ncbi.nlm.nih.gov/32968278/"],
    ),
    10: (
        "epiblast_hypoblast_competition",
        "ode_conservation",
        "M",
        "Starting with uncommitted ICM, resolve epiblast and hypoblast allocation with a delayed paracrine signal and feedback. Compare two input histories with equal integrated signal and opposite temporal order. Quantify the remaining uncommitted pool and lineage shares.",
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC5818005/",
            "https://pubmed.ncbi.nlm.nih.gov/40721412/",
        ],
    ),
    11: (
        "clonal_x_inactivation",
        "pipeline_computation",
        "M",
        "At a stipulated postimplantation XX epiblast checkpoint, each founder makes one X-inactivation choice inherited by every descendant. Compute the joint distribution of active maternal X fractions in two tissues with shared founders and unequal clone sizes. Report skew, discordance, covariance and output of a partly escaping reporter.",
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC9121902/"],
    ),
    12: (
        "implantation_trophoblast_budget",
        "ode_conservation",
        "M",
        "At a modeled attachment checkpoint, pass a TE-derived pool into cytotrophoblast renewal, syncytial fusion and extravillous allocation. Integrate both production and shedding. Report an exchange-area proxy and the nuclear budget through early villous development.",
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC8256105/"],
    ),
    13: (
        "gastrulation_relay_gradient",
        "ode_conservation",
        "M",
        "Resolve a short-range NODAL-like activator and a mobile LEFTY-like antagonist across an epiblast strip. Compare a positive relay against diffusion alone under the same edge source. Return the furthest responding site, integrated exposures, concentration centroid and production-loss balance.",
        ["https://www.nature.com/articles/s41467-022-28149-3"],
    ),
    14: (
        "primitive_streak_fate_transport",
        "pipeline_computation",
        "M",
        "Reconstruct three germ-layer budgets from time-integrated fields, a migrating epiblast population and a time-limited primitive streak. Keep extraembryonic hypoblast and a separately reserved PGC cohort out of definitive endoderm. Quantify the effect of reversing the order of two field windows.",
        ["https://www.nature.com/articles/s41586-021-04158-y"],
    ),
    15: (
        "neural_fold_zippering",
        "ode_conservation",
        "M",
        "Propagate neural-fold bending and contact along a discrete axis with spatially heterogeneous stiffness. Compare a central closure seed with a shifted seed, keeping all mechanical properties fixed. Report the open length, largest contiguous gap and first complete-closure tick for each arm.",
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC5325323/"],
    ),
    16: (
        "segmentation_clock_wavefront",
        "ode_conservation",
        "M",
        "Couple presomitic phase oscillators and read them as a moving determination front passes. By synthetic convention, the front reaches the fastest oscillators first and the slowest last. Compare phase coherence with segment counts and widths under two front speeds. Report segment statistics and the phase lag at a named pair of sites.",
        ["https://www.nature.com/articles/s41586-020-2144-9"],
    ),
    17: (
        "cardiac_field_recruitment",
        "ode_conservation",
        "M",
        "Follow first and second cardiac field contributions during tube formation and elongation. Resolve recruitment delays at the arterial and venous poles, then recover the origin of tissue incorporated before and after a schedule change. Report both field budgets and the contribution ratio.",
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC4200205/",
            "https://www.nature.com/articles/s42003-022-03153-x",
        ],
    ),
    18: (
        "airway_branching_process",
        "pipeline_computation",
        "M",
        "Model finite-horizon airway development as a two-type branching process with cycling and delayed tips. Compute the probability of losing all active tips, expected active and terminal tips, and the upper tail of the active-tip count. Compare with a schedule having the same average branching probability but different timing.",
        ["https://pubmed.ncbi.nlm.nih.gov/28665271/"],
    ),
    19: (
        "placental_exchange_identifiability",
        "identifiability_audit",
        "M",
        "Determine which membrane properties are identifiable from a paired maternal and fetal solute relaxation experiment with known reservoir volumes. Partition the candidates and exhibit a continuous transformation preserving the observations. Predict a second volume configuration and recover the net quantity transferred.",
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC7615669/"],
    ),
    20: (
        "fetal_shunt_flow_balance",
        "numeric_table",
        "M",
        "Reconstruct fetal blood flow through the ductus venosus, foramen ovale and ductus arteriosus at two synthetic time points. Quantify placental oxygen delivery and organ extraction under the specified mixing assumption. Distinguish the combined ventricular output from systemic return.",
        ["https://pubmed.ncbi.nlm.nih.gov/16236564/"],
    ),
    21: (
        "substrate_limited_fetal_growth",
        "ode_conservation",
        "M",
        "Couple placental conductance and perfusion to fetal nutrient allocation over a daily schedule. Track the available pool, structural tissue, reserve, expenditure and cumulative input. Report growth at three checkpoints, the largest seven-day gain and its earliest ending day.",
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC7615669/",
            "https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002220",
        ],
    ),
    22: (
        "who_growth_curve_interpolation",
        "pipeline_computation",
        "H",
        "Audit the local curvature of three published estimated fetal weight centile curves. At each interior week reconstruct that week's value from its two neighbors and summarize the interpolation errors, breaking peak ties toward the earlier week. Explain why these summaries cannot establish an individual fetal growth velocity.",
        [
            "https://doi.org/10.1371/journal.pmed.1002220.t011",
            "https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002220",
        ],
    ),
    23: (
        "labor_onset_to_delivery",
        "ode_conservation",
        "M",
        "Turn coupled placental, uterine readiness and contractile signals into a distribution of labor onset. Apply the stipulated onset-to-birth delays and report onset-free, in-labor and delivered probabilities at the horizon. Give both median days and the probability of delivery within the specified window.",
        ["https://journals.physiology.org/doi/full/10.1152/physrev.00019.2023"],
    ),
    24: (
        "reciprocal_inheritance_to_birth",
        "ode_conservation",
        "M",
        "Run two reciprocal conceptions carrying the same allele dosage with matched maternal supply, cell contacts and initial stores. Compute inherited allele phase, protected marks, placental transfer, growth and the distribution of completed births from the raw inputs. Identify which quantities stay fixed under the exchange and report the signed difference in expected mass proxy among births observed by the horizon. Use S_villi for the terminal syncytial pool and onset_free for the probability that labor has yet to start.",
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC10888310/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC7615669/",
            "https://journals.physiology.org/doi/full/10.1152/physrev.00019.2023/",
        ],
    ),
}

SCOPES = {
    "M": "mathematical-model-property",
    "S": "synthetic-benchmark-data",
    "H": "human-observational-cohort",
}
CONTROLS = {1, 2, 4, 7, 8, 20, 22}
NUMERICS = (
    "Use the fixed grid. Binary64 classical vector RK4, simultaneous stages with weights (1,2,2,1)/6, "
    "including cumulative fluxes. Hold the left forcing through stage four, land, apply jumps, then observe. "
    "No clipping or renormalization. Reduce by math.fsum in index order. First qualifying sampled tick, "
    "including equality, without interpolation. "
)


def conventions(n):
    text = "Zero-based indices except where specified. Sort by the stated time, site, node, path or event keys. "
    if any("H(" in rule for rule in rules(n)):
        text += "H(x,k)=x²/(x²+k²). "
    if n in {2, 5, 7, 11, 18, 20, 22}:
        text += "Use exact fractions for rational updates and convert only the readouts to binary64. "
    elif n == 24:
        text += "Use exact fractions for germline and preimplantation marks, then convert to binary64 for expression. "
    return text


RULES = {
    1: "For each parent m,p take four slots (sisters 0/1 and 2/3, centromere left of marker 0). In seq order swap current suffixes beginning at cut between slots i,j. Select the given slot by dyad at MI and sister at MII. Maternal MII assumes activation. PB2 is the other sister and PB1 sums both opposite-dyad bits at each marker. Use the literal zero-based paternal slot k in sperm{k}_{j} for marker j, omitting p_slot and preserving the other slot numbers. Report transmitted bits, code sum(bit[j]*2^(5-j)), adjacent ancestry switches and dose at marker 4.",
    2: "For each parental ICR and background track, start at initial m, repeat m=(1-loss)m for five epochs then m=m+write(1-m) for four. Accumulate actual decrements and increments separately. Report nadir after loss, final, erased, written, swapped final after exchanging only initial m within locus, and delta=original final minus swapped.",
    3: "From fusion at 0 h to 4 h, step 1/128 h. Drive intervals include start_tick and exclude end_tick. Start E,C,A,X,regeneration,use=(.95,.05,.8,0,0,0). R=(.02+3u)E, P=2AC/(.2+C), F=.8(1-A)(1+H(C,.3)). Derivatives in order are P-R,R-P,F-.35P-.1A,H(C,.35),F,.35P+.1A. Report first X>=.4 tick, C at hours 1 and 2, sampled peak C and final E,C,A,regeneration,use.",
    4: "m,p are parental prefixes. x,y,z are centroids, r radius, e envelope, s replication. Apposition starts the first consecutive pair of ticks with BOTH e above envelope and Euclidean distance minus both radii <=gap. Breakdown is first e<=envelope and completion first s>=replication from tick 0. Joint capture is the maximum of all four ticks and apposition. Delay is joint minus apposition. Record activation and cleavage. X means an excluded chromatid. Count chromatid equivalents after polar body exclusion before and after replication, 23 chromosomes per parent. Measure post_S before any routing exclusions. Each routing pair assigns its sisters to A,B or excluded X. Intact pronuclei remain separate.",
    5: "Quarter-hour ticks from first cleavage. Start paths 0,1 at depth one, tick zero, volume 1/2 each. For depth g=1..5 use array index g-1. In each arm lifetime=base+shared+arm_scale*jitter, where arm_scale comes from fixed or shift. shared is the sibling delay, jitter an independent integer from -3 through 3. Process maturities by (tick,path). Independent integer draw 0..99 below arrest makes a persistent arrested leaf. Otherwise record a split and append 0 and 1 with fractions f and 1-f. Stop before processing depth six, counted as cycling. For sisters both dividing at depth g take RMS of differences of absolute division ticks. Return g=2 and 5 and first g with RMS at or above threshold. Include both leaf counts, split count, leaf volumes by status, total leaves by founder, and absolute clone count difference divided by total leaves.",
    6: "Whole-conceptus M,N,Z=(1,0,0) at tick 0. Step 1/16 synthetic model hour. M'=-dM, N'=u-kN, Z'=kN-qZ, u=a+b*1[tick>=s]. Enumerate ascending (d,a,b,s) Cartesian tuples, s fastest, index from zero. Minimize the sum of squared residuals divided by the respective channel variances for total=(M+Z)/cells and nascent=N/cells using only nonblank entries. Exact ties go to first tuple. Report index, minimized sum, first tick Z>=M, then whole M,N,Z,total=M+Z and fraction=Z/total at the two query ticks (eight, morula).",
    7: "Start 5mC m=initial, 5hmC h=0 and unmodified u=1-m. For cycles 1..5 use old b=oxidation*m. Update m'=(m-b)(1+maintenance)/2, h'=(h+b)/2 and u'=1-m'-h'. At 2 and 5 give m,h,u, combined=m+h and oxidation=sum of b so far per track. Delta is paternal minus maternal ICR m at 5.",
    8: "For each pair, ab uses supplied maternal and paternal bits, ba swaps bits only. Per parental mark m and bit b use z=.05+.95H(m,.5), c=.7+.6b, I=c*z and R=c*(1-z). Report each parental I and R, I_total=I_m+I_p and paternal_share=I_p/I_total. Delta_I is ab total minus ba total.",
    9: "Each cell (exposure e, weight w) has y=.1 initially. Edges are undirected once each. y_i'=.9e_i(1-y_i)-(.30+.32 sum_neighbor y_j)y_i. Step 1/32 to local time 6. At 3 and 6 TE=sum w_i H(y_i,.45), ICM=sum w_i(1-H(y_i,.45)), fraction=TE/(TE+ICM). Compare base and rewired. Delta is base minus rewired terminal fraction.",
    10: "From U,E,B,F,R=(1,0,0,.05,.1) step 1/32 to local time 12. Use u from early or late on [start,end). F'=u+.4E-.6F, R'=.8(H(F,.35)-R), jE=.35U(1-R), jB=.45UR, U'=-jE-jB, E'=jE, B'=jB. At 4 and 12 report U,E,B,R. At 12 committed=E+B and share=E/committed. Delta is early minus late share. B denotes hypoblast.",
    11: "Each independent founder activates maternal X with probability p for all a and b descendants. Start probability one at (0,0) and add (a,b) with probability p or (0,0) otherwise, combining equal outcomes exactly. Normalize counts by each tissue total to X,Y. Return means EX,EY, product mean EXY, covariance, skew=P(X>=.75), discordant=P((X-.5)(Y-.5)<0), probabilities X below/equal/above .5 and maternal reporter mean escape+(1-escape)EX.",
    12: "Start C,S,V,D,B=(T,0,0,0,0) in nuclear equivalents. b=.35C(1-(C+S+V)/K), s=.16C, v=.09C, d=.04S. Derivatives in order are b-s-v,s-d,v,d,b. Integrate with step 1/16 to local time 10. At 5 and 10 return states, live=C+S+V and area_index=S/10.",
    13: "32 sites 0..31. Copy boundary values into ghosts, Lap x_i=x_(i-1)-2x_i+x_(i+1). Initially A_i,B_i,E_i,P,D are zero. p_i=source_i+g H(A_i,.35)/(1+B_i), unspecified sources zero. A_i'=.25 Lap A_i+p_i-.45A_i, B_i'=1.4 Lap B_i+.35H(A_i,.4)-.24B_i, E_i'=A_i, P'=sum p_i, D'=.45 sum A_i. Step 1/32 to local time 32. Use g=gain for relay and zero for passive. Report summed exposure E at times 8 and 16. At time 32 give E at sites 8 and 16, front=max i with A_i>=.5, sum_A, sum_B, moment=sum i*A_i, centroid=moment/sum_A, P,D.",
    14: "Use the preceding field dynamics only, with relay. Ignore standalone field reporting instructions. Source is the rate at each of sites 0 and 1 in successive eight-unit windows. Do not reset fields. U starts as weights*(mass-reserve). At each window w=0..3 first advect uncommitted row U by the sparse matrix (i to j, missing entries zero). For local incremental E=e in that window compute z=U*gates[w]*H(e,2). Commit z H(e,5) to definitive endoderm and the rest of z to mesoderm at the current site. Subtract z from U. At closure remaining U is ectoderm. Ignore extraembryonic tissues. Repeat swapping only exposure windows 1 and 3 (zero-based). Report layer masses, PGC reserve, mesoderm moment=sum i*meso_i, centroid=moment/mesoderm and delta=original minus swapped mesoderm.",
    15: "48 unit sites. Close only the named seed at tick zero, setting its gap to zero permanently. For each 1/64 local step hold the mask fixed. On open sites g'=stiffness*(preferred-g)+.12*(left-2g+right)-(bend+.4n)g, n the number of closed existing neighbors. Copy end gaps into ghosts. After landing, count consecutive ticks with n>0 and g<=delta, reset on failure. At persistence close all qualifying sites simultaneously forever. At observe ticks report open and closed counts and longest contiguous open run after updates. Give closure ticks for left and right ends and first complete tick.",
    16: "Sites 0..23 have initial unwrapped phase theta_i=offset*i. Step 1/64 h. theta_i'=2*pi/(4.8+.04i)+.55 sum_neighbor sin(theta_j-theta_i), nearest existing neighbors. At each supplied tick sample that site without freezing the dynamics. Floor sampled phase divided by 2*pi. Segments are runs of adjacent identical bins including edge runs. Give count, first and last widths, sum of all interior widths per schedule. Also report lag=theta_23-theta_0 at 16 h and coherence=absolute mean unit phasor at 8 and 16 h in each arm.",
    17: "Start F,S as supplied, T,A,V,BF,BS at zero. On [start,end) use bF=rf F/(1+(F+S)/K), bS=rs S/(1+(F+S)/K), j=kf F, a=ka S, v=kv S. Derivatives in order F,S,T,A,V,BF,BS are bF-j,bS-a-v,j,a,v,bF,bS. Step 1/64 to local time 12. Report all seven states at 5 and 12 plus second=A+V, total=T+second and fraction=second/total. Late is total at 12 minus total at 5.",
    18: "From one cycling tip C, generations 0..7. C terminates as one inactive tip with probability p, waits as one delayed D with q, otherwise splits into two C. D resumes as one C with probability r or remains D. Terminal tips never branch. Backward active-tip PGFs C8=D8=z, Cg=p+q Dnext+(1-p-q) Cnext², Dg=r Cnext+(1-r) Dnext. Convolve exactly. Report masses extinct at 0, small at 1..7, tail at >=8, first and second raw moments of active count. Propagate expected cycling, delayed, terminal and cumulative split counts forward in each schedule.",
    19: "Two closed reservoirs. J=G(cm-cf), Vm cm'=-J, Vf cf'=J. G=D*A/L for diffusivity, area and thickness. Fit flux_coeff G by least squares through zero with y=-ln(observed contrast/initial contrast), x=day*(1/Vm+1/Vf), contrast=cm-cf. Partition D,A,L,G,t_half at known fixed volumes. For query volumes and starts compute half_days=ln(2)/(G*(1/Vm+1/Vf)), exponential contrast at query day, both concentrations m_end,f_end and amounts m_amount,f_amount by conservation, transfer=net maternal loss. Explain a continuous scaling preserving every observation.",
    20: "For each PF day compute FO=fQ, RV=Q-FO, DA=d RV, Pul=RV-DA, LV=FO+Pul, upper=a LV, desc=LV-upper+DA, UV=u desc, lower=desc-UV, DV=v UV, liver=UV-DV, UA=UV, combined=RV+LV (L/min). Assume homogeneous mixing and zero pulmonary exchange. Content x=c(DV+liver(1-e_h))/(Q-upper(1-e_b)-lower(1-e_l)) in mL/L. Oxygen rates in mL/min are uptake=UV(c-x), hepatic=c liver e_h, brain=x upper e_b, other=x lower e_l.",
    21: "PF days 84..280, X,L,F,W,A=(4,84,6,0,0) at day 84. Each day d hold r=(d-84)/196, G,Qm,Qf (L/day), delta (g-equivalent/L) through eight 1/8 day steps. J=delta/(1/G+1/Qm+1/Qf), u=1.25X, v=.08+.30r², c=.18u. Derivatives in order J-u,(1-v)(u-c),v(u-c),c,J. M=L+F. Report states and M at 140,210,266. Gain is largest M[d]-M[d-7] for d=91..280, earliest end_day wins. For the winning seven-day window return start_mass=M[end_day-7] and end_mass=M[end_day].",
    22: "Use the combined-sex estimated fetal weight centiles (integer grams, completed gestational weeks GA). For each c in 10,50,90 and w=15..39 take e=abs(y[w-1]+y[w+1]-2*y[w])/2 exactly. Return number of interior weeks, sums and mean absolute errors in grams per centile, earliest GA week attaining each maximum error, and pooled sum of errors. Break every tie toward the earliest week.",
    23: "At PF day 224 start a,b,c,h=(.08,.07,.04,0) and onset_free=1 (onset-free probability). Each day d through 279 hold r=(d-224)/56 and M=mass[d] for eight 1/8 day steps. a'=.10r+.04H(M,2700)-.13a, b'=.3H(a,.62)(1-b)-.09b, c'=(.22H(b,.55)+.07H(c,.4))(1-c)-.16c, h'=.003+.25H(c,.54)H(a,.65). Land at t=d+1, O[t]=onset_free*(1-exp(-h)), onset_free=onset_free*exp(-h), reset only h. B[t]=sum O[t-l]*lag[l-1] for l=1,2,3, missing O zero. Return unconditional onset and birth CDFs at 252,266,280, first PF days each reaches .5, birth probability for 252<t<=266, final onset_free and in_labor=sum O[t]*P(lag>280-t). No forced delivery.",
    24: "Use the component rules below with this case's inputs only. Ignore standalone component queries and comparisons. Return only this case’s keys. Each parent starts with the same supplied four marker rows. Route marker 4 to obtain ab bits. Swap only the bits for ba. For each parent imprints gives [initial,loss,write,maintenance,oxidation]. Use final germline m as preimplantation initial and cycle-five m for expression. Cells are [exposure,weight] in node order on one graph. Terminal TE weight is T. Set S_villi to the terminal syncytial state S from the villous model. With I=I_total and growth clock r, set G[d]=(S_villi/10)(.55+.45I)(.09+1.15r²), [Qm,Qf,delta]=flows. Drive readiness with the full mass series. Report bits, dose, marks, T, S_villi, I, PF day 210 and 266 mass, birth CDF at 266 and P at 280, final onset_free and in_labor, median_birth day, N=sum B[t]M[t] through 280, mean=N/P for each arm. Stop contributing at birth. Delta_mean is ab minus ba. Discuss what remains fixed.",
}
UNITS = {
    1: "binary ancestry, marker index, copies",
    2: "fractions per germline epoch",
    3: "hours from fusion, normalized calcium, ATP and exposure",
    4: "hourly fusion ticks, model lengths, relative signals and chromatid counts",
    5: "quarter-hour ticks, cells and fractional volume",
    6: "ticks of 1/16 synthetic model hour from fusion, rates per model hour, RNA units and per-cell observations",
    7: "fractions and cumulative oxidation per replication",
    8: "fractional marks and relative expression",
    9: "local time, relative weight, dimensionless exposure and polarity",
    10: "local time, normalized cell pools and signals",
    11: "descendant counts and probabilities",
    12: "local time, nuclear equivalents and area index",
    13: "unit-width sites, local time, concentration and time integrals",
    14: "unit-width sites, local time, mass units and mass times site",
    15: "local ticks, unit widths and normalized gaps",
    16: "hours, radians, sites and coherence",
    17: "local time, relative field mass and rates per time",
    18: "generations, probabilities, expected tip counts and squared counts",
    19: "days, L, g-equivalent/L, L/day and g-equivalent",
    20: "PF days, L/min, mL/L and mL/min",
    21: "PF days, L/day, g-equivalent and g-equivalent/L",
    22: "completed GA weeks and grams",
    23: "PF days, g-equivalent and probabilities",
    24: "marker bits, fractional marks, local time, relative weights, nuclear equivalents, PF days, g-equivalent and probabilities",
}


def rules(n):
    pieces = [n]
    if n == 14:
        pieces = [13, 14]
    if n == 24:
        pieces = [24, 1, 2, 7, 8, 9, 12, 21, 23]
    return [RULES[i] for i in pieces]


# First two terms are disclosed in the instruction. Each explanation also states a scope limit.
EXPLANATIONS = {
    1: (
        "centromere",
        "ancestry",
        "The centromere fixes the dyad while suffix exchanges alter ancestry. This synthetic route gives no clinical outcome.",
    ),
    2: (
        "erasure",
        "writing",
        "The model separates loss during erasure from writing on the remaining unmarked fraction.",
    ),
    3: (
        "calcium",
        "ATP",
        "The calcium pump spends ATP, and regeneration replenishes it. The model defines its own activation gate.",
    ),
    4: (
        "envelope",
        "replication",
        "Both envelope breakdown and replication constrain joint capture in this synthetic record. Apposition alone is insufficient.",
    ),
    5: (
        "sister",
        "arrest",
        "Shared delays cancel within sister pairs. Arrest preserves leaf volume in this synthetic branching tree.",
    ),
    6: (
        "nascent",
        "decay",
        "Nascent observations constrain new input separately from inherited RNA decay in this synthetic time course.",
    ),
    7: (
        "oxidation",
        "maintenance",
        "Oxidation moves mass into the combined readout. The model applies maintenance only to the remaining methylated pool.",
    ),
    8: (
        "capacity",
        "imprint",
        "The imprint stays on its parental chromosome while capacity follows the bit. The reporter budget is a model assumption.",
    ),
    9: (
        "contact",
        "exposure",
        "Contact changes neighbor feedback despite fixed exposure. The model allocates expected weights across both fates.",
    ),
    10: (
        "feedback",
        "committed",
        "Signal feedback depends on timing. The model conditions the final share on committed cells only.",
    ),
    11: (
        "founder",
        "covariance",
        "A single founder choice affects both tissues and induces covariance. Timing and escape are imposed by the model.",
    ),
    12: (
        "shedding",
        "fusion",
        "Fusion transfers nuclear equivalents internally while shedding removes them from the live model budget.",
    ),
    13: (
        "relay",
        "diffusion",
        "The relay adds production beyond the source. Reflecting boundaries make net diffusion vanish in this model.",
    ),
    14: (
        "migration",
        "reserve",
        "Migration acts before each commitment. The model excludes the reserve from the three layer budgets.",
    ),
    15: (
        "neighbor",
        "persistence",
        "A closed neighbor enables the persistence test. The model freezes each qualifying group simultaneously.",
    ),
    16: (
        "phase",
        "front",
        "The front samples each phase without changing coupling. Coherence is a model property independent of the sampling speed.",
    ),
    17: (
        "recruitment",
        "proliferation",
        "Recruitment moves mass out of the progenitor pools. Proliferation adds to each field in this model.",
    ),
    18: (
        "delayed",
        "split",
        "A delayed tip stays active. Each split increases total tips by one in this finite model.",
    ),
    19: (
        "scaling",
        "contrast",
        "Scaling area and thickness together preserves conductance and every contrast in this closed model.",
    ),
    20: (
        "mixing",
        "extraction",
        "Homogeneous mixing makes placental uptake balance extraction in this model. Pulmonary flow returns to the heart.",
    ),
    21: (
        "reserve",
        "expenditure",
        "Input supports structure, reserve and expenditure after the free pool changes. Mass is a model equivalent.",
    ),
    22: (
        "centile",
        "aggregate",
        "The centile curves summarize aggregate estimates. They cannot establish an individual growth velocity.",
    ),
    23: (
        "onset",
        "delay",
        "The delay leaves some onset events undelivered at the model horizon. Both medians use unconditional probabilities.",
    ),
    24: (
        "phase",
        "censoring",
        "The phase swap preserves dose, parental marks and villous pools. Censoring limits the model mean to completed births.",
    ),
}
# Match actions and claims in context. A condition name alone can be explanatory.
