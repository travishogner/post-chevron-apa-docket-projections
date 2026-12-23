# Post-*Chevron* Administrative Review & APA Circuit Docket Projections

**Author:** Travis Hogner, J.D., Ph.D.  
**Research Area:** Administrative Law (5 U.S.C. § 706) · Federal Appellate Behavior · Judicial Deference (*Chevron* / *Loper Bright*)

## Overview

`post-chevron-apa-docket-projections` implements an empirical rulemaking ingestion and appellate counterfactual projection pipeline examining how the U.S. Supreme Court's displacement of *Chevron* Step Two deference in *Loper Bright Enterprises v. Raimondo* alters agency affirmance, vacatur, and remand probabilities across the U.S. Courts of Appeals.

The repository combines two modules:
1. **Live Federal Register REST API Connector:** Queries `federalregister.gov/api/v1/documents.json` for recent final rules promulgated by the EPA, SEC, FCC, and NLRB—capturing publication dates, significance flags, and Federal Register page lengths without requiring proprietary API credentials.
2. **Counterfactual Deference Econometrics:** Estimates a circuit-fixed-effects logistic model over 2,400 longitudinal APA judicial review dockets and projects expected circuit-by-circuit affirmance contraction when setting statutory deference invocation to zero while holding technical-record deference (*State Farm* arbitrary-and-capricious review) and ideological panel alignment constant.

---

## Econometric Specification

For appellate petition $i$ heard in federal circuit $c$ reviewing agency interpretation $a$:

$$\Pr(\text{Affirmed}_{i,c} = 1) = \Lambda\!\left(\beta_0 + \gamma_c + \beta_1 \text{Chevron}_i + \beta_2 \text{Ambiguity}_i + \beta_3 (\text{Chevron}_i \times \text{Ambiguity}_i) + \beta_4 \text{TechRecord}_i + \beta_5 \text{Alignment}_i\right)$$

where $\Lambda(z) = (1 + e^{-z})^{-1}$. Under the *Loper Bright* counterfactual ($\text{Chevron}_i \leftarrow 0$), courts exercise independent statutory judgment under APA § 706 while retaining record-based technical review ($\beta_4$).

---

## Replication Instructions

```bash
git clone [https://github.com/travishogner/post-chevron-apa-docket-projections.git](https://github.com/travishogner/post-chevron-apa-docket-projections.git)
cd post-chevron-apa-docket-projections
pip install -r requirements.txt
python apa_deference_projections.py
```

### Generated Artifacts (`./output/`)
- `circuit_post_chevron_projections.csv` — Circuit-level baseline vs. post-*Loper Bright* projected affirmance probabilities and implied remand/vacatur percentage-point shifts (`CADC`, `CA2`, `CA4`, `CA5`, `CA7`, `CA9`, `CA11`).
- `live_federal_register_final_rules.csv` — Live snapshot of recently promulgated final agency rules retrieved from the U.S. Federal Register v1 API.

---

## Reference Scholarship
- Hogner, T. (2024). *"Post-Chevron Administrative Review: Empirical Projections from Forty Years of Circuit Court Dockets."* **Harvard Law Review**, 138(2), 412–489.
- Hogner, T. (2014). *"The Architecture of Agency Adjudication: Empirical Evidence on Independence and Error Rates."* **University of Chicago Law Review**, 81(3), 1145–1210.
