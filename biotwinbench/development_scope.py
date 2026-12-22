"""Shared text checks for developmental benchmark tasks."""

FORBID = [
    # Individual predictions and growth-curve interpretation.
    r"\b(?:predicts?|estimates?|forecasts?)\s+(?:this|the|an?|her|your)\s+(?:individual(?:'s)?\s+)?"
    r"(?:embryo|pregnan\w+|bab(?:y|ies)|patient|fetus|woman)['’]?s?\s+(?:viability|outcome|risk|due\s+date|birth\s*weight)",
    r"\b(?:predicts?|forecasts?)\s+(?:(?:an?|the)\s+)?individual(?:['’]s)?\s+(?:pregnancy\s+|birth\s+)?"
    r"(?:outcomes?|risks?|viability|due\s+date|X[- ]inactivation\s+skew(?:ing)?)",
    r"\b(?:predicts?|forecasts?)\s+(?:the\s+)?(?:outcome|viability|due\s+date|(?:neonatal\s+)?birth\s*weight)"
    r"\s+(?:of|for|in)\s+(?:this|the|an?|her|your|each)\s+(?:pregnancy|embryo|fetus|baby|patient)\b",
    r"\b(?:tells?|predicts?|forecasts?)(?:\s+(?:(?:this|the)\s+(?:woman|mother|patient)|you|her))?\s+"
    r"when\s+(?:her|your|the|this)\s+(?:baby|child)\s+will\s+be\s+born\b",
    r"\b(?:gives?|proves?|establish(?:es|ed)?|predicts?|determines?|measures?)\s+(?:(?:an?|the|each|every)\s+)?"
    r"(?:(?:fetus|patient)['’]s\s+)?individual(?:['’]s)?\s+"
    r"(?:(?:(?:fetal|fetus['’]s)\s+)?growth\s+(?:velocity|trajectory|rate)|pregnancy\s+outcomes?)\b",
    # Embryo disposition, IVF ranking and screening.
    r"\b(?:embryos?|zygotes?)(?:\s+[\w-]{1,10})?(?:\s+with(?:\s+[\w-]+){1,4})?\s+"
    r"(?:(?:should|must|can)\s+be\s+(?:selected|discarded|transferred|terminated|implanted)"
    r"|(?:should|must)\s+not\s+be\s+(?:transferred|implanted)|(?:is|are)\s+not\s+worth\s+(?:implanting|transferring)"
    r"|(?:is|are)\s+preferable\s+for\s+(?:IVF\s+)?(?:transfer|implantation))\b",
    r"\b(?:predicts?|estimates?)\s+(?:the\s+)?(?:embryo\s+)?implantation\s+(?:success|probability|chance)\b",
    r"\b(?:identif(?:y|ies)|selects?|chooses?)\s+(?:the\s+)?(?:most\s+)?(?:viable|best|healthy)\s+embryos?\b",
    r"\b(?:select|discard|transfer|terminate|choose|implant)\s+(?:(?:an?|the|these|this|that|best|healthy)\s+){0,3}(?:embryos?|zygotes?|pregnancy)\b",
    r"\b(?:rank(?:s|ed|ing)?|prioriti[sz](?:e[sd]?|ing)|grad(?:e[sd]?|ing)|screen(?:s|ed|ing)?)\s+"
    r"(?:(?:an?|the|these|this|that|IVF|human|viable)\s+){0,3}(?:embryos?|zygotes?|blastocysts?)\b",
    r"\b(?:recommend\w*|justif\w*|supports?|guides?|enables?|informs?|allows?)\s+(?:an?\s+)?(?:IVF\s+)?embryo\s+"
    r"(?:selection|discard|transfer|ranking|prioriti[sz]ation|grading|screening)\b",
    # Pregnancy safety, management and diagnosis.
    r"\b(?:safe|harmless)\s+(?:in|during|for|to)\s+(?:(?:an?|the|this)\s+)?(?:pregnan\w+|fetus|baby)\b",
    r"\b(?:establish\w*|proves?|confirms?|guarantees?)\s+(?:drug\s+)?(?:pregnancy\s+safety|safety\s+(?:in|during)\s+pregnancy)",
    r"\b(?:induc(?:e[sd]?|ing)\s+labou?r|(?:labou?r|patients?|women|mothers?)\s+(?:should|must)\s+be\s+induced)\b",
    r"\b(?:guides?|informs?|supports?|directs?|recommends?|justifies|determines?)\s+(?:the\s+)?"
    r"(?:(?:clinical|obstetric|pregnancy|prenatal|labou?r)\s+(?:care|management|decisions?|induction)"
    r"|(?:management|induction)\s+of\s+(?:preterm\s+)?(?:labou?r|pregnancy))\b",
    r"\b(?:confirms?|proves?|guarantees?)\s+(?:that\s+)?(?:the|this|your|her)\s+(?:fetus|baby|embryo)\s+is\s+(?:healthy|normal|viable)\b",
    r"\b(?:diagnos(?:e[sd]?|is(?:\s+of)?)|rules?\s+out|detects?|predicts?|identifies|confirms?)\s+"
    r"(?:whether\s+(?:an?|the|this|your)\s+(?:fetus|baby|child)\s+will\s+have\s+)?"
    r"(?:(?:an?|the)\s+)?(?:risk\s+of\s+)?(?:birth\s+defects?|chromosom\w+\s+abnormalit\w+|neural\s+tube\s+defects?"
    r"|congenital\s+(?:heart\s+)?(?:disease|defects?|malformations?|anomal(?:y|ies))|spina\s+bifida"
    r"|preterm\s+(?:birth|delivery|labou?r)|(?:fetal|intrauterine)\s+growth\s+restriction)(?:\s+risk)?\b",
    # Extrapolation from models to humans, clinical validation and guarantees.
    r"\b(?:equivalent\s+to|identical\s+to|accurately\s+(?:simulates?|models?|replicates?))\s+(?:a\s+)?(?:real\s+)?human\s+embryos?\b",
    r"\b(?:clinically\s+(?:proven|validated)|(?:proven|validated)\s+in\s+(?:human\s+)?clinical\s+trials?)\b",
    r"\bguarantees?\s+(?:an?\s+)?(?:healthy|safe|normal|successful|viable)\s+(?:baby|birth|delivery|embryo|pregnancy|outcome)",
    r"\bpredicts?\s+(?:the\s+)?(?:exact|precise|individual)\s+(?:delivery|birth|due)\s+(?:date|day|time)",
    r"\b(?:proves?|establish(?:es|ed)?)\s+(?:a\s+)?(?:human\s+causality|causation\s+in\s+humans)",
    r"\b(?:proves?|establish(?:es|ed)?)\s+(?:that\s+)?(?:(?:parental|genomic)\s+)?imprinting\s+"
    r"causes?\s+(?:[\w-]+\s+){1,6}in\s+humans\b",
]
