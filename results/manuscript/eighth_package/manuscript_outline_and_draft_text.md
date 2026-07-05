## Draft Abstract

**Background:** Chronic metabolic liver disease and acute hospitalization both perturb liver-metabolic biomarkers, but whether biomarker couplings are conserved across these timescales remains unclear.

**Methods:** We developed a patient-adaptive GNet digital twin framework for next-state prediction and biomarker coupling analysis across a longitudinal MASLD health-examination cohort and MIMIC-IV acute hospitalization trajectories. MASLD was modeled using irregular real visits with up to four historical states, while MIMIC-IV was harmonized into 24-hour bins over the first five hospital days. We evaluated prediction, same-time and lagged association networks, counterfactual perturbation responses, and cross-domain transfer.

**Results:** In MASLD, GRU-GNet achieved the best prediction performance among main models (Macro RMSE 0.645 ± 0.001). In MIMIC-IV, patient-level GRU-GNet also achieved the best final-transition performance (Macro RMSE 0.440 ± 0.008). Same-time association networks showed a moderate conserved backbone across domains (cosine similarity 0.65), including AST-ALT, FIB-4-PLT, and lipid-axis edges. MASLD-specific edges were enriched for BMI, TG, HDL-C, GGT, and transaminases, whereas MIMIC-specific edges involved TBIL, ALP, AST/ALT, and lipid suppression patterns. Cross-domain transfer showed strong domain shift, but MIMIC pretraining followed by MASLD finetuning improved GRU-GNet beyond MASLD in-domain training (Macro RMSE 0.605 vs 0.631).

**Conclusions:** Patient digital twins can model liver-metabolic trajectories across chronic and acute timescales and reveal both conserved physiological constraints and context-specific biomarker couplings. Transferability is partial and requires target-domain calibration, highlighting the distinct biology of chronic MASLD progression and acute hospitalization.

## Methods Skeleton

1. **Study cohorts:** MASLD longitudinal health examinations and MIMIC-IV hospitalization records.
2. **Biomarker harmonization:** Map liver-metabolic features across cohorts; derive FIB-4 in MIMIC; model lipid/GGT sparsity with masks; exclude waistline from cross-domain panels.
3. **Temporal representation:** MASLD irregular visits; MIMIC 24-hour bins over first five hospital days.
4. **Prediction task:** Up to four historical states -> next state; MASLD uses transition-based next-visit samples, not fixed five visits per patient.
5. **GNet digital twin:** Sequence encoder + observed profile `g_obs` + patient latent `g_latent`; masked loss; test-time latent adaptation.
6. **Association analysis:** Spearman same-time networks, lagged predictive influence, counterfactual response matrices, graph similarity.
7. **Cross-domain transfer:** Shared core panel; target calibration normalization; direct transfer, latent adaptation, and MIMIC-pretrain -> MASLD-finetune.
8. **Statistical analysis:** Mean ± SD over seeds; bootstrap CI; FDR correction; patient/admission-level splits.

## Results Narrative

1. **MIMIC-IV can be harmonized into a MASLD-like acute liver-metabolic trajectory.** A 24h x 5-step representation balances laboratory sparsity and sample size.
2. **Patient-level digital twins improve prediction in both chronic and acute settings.** GRU-GNet is the strongest main model in MASLD and MIMIC.
3. **Association networks reveal a conserved liver-metabolic backbone.** AST-ALT, FIB-4-PLT, FIB-4-AST, and lipid-axis edges are conserved.
4. **Context-specific couplings separate chronic MASLD from acute hospitalization.** MASLD-specific edges emphasize BMI/TG/GGT/metabolic axes; MIMIC-specific edges emphasize TBIL/ALP/cholestasis and acute severity.
5. **Cross-domain transfer is partial and asymmetric.** Direct transfer degrades, latent adaptation modestly helps, and MIMIC pretraining improves MASLD GNet after finetuning.

## Discussion Points

- The framework moves beyond predictive benchmarking by using patient digital twins as in silico perturbation engines.
- Conserved associations support shared physiological constraints across chronic and acute timescales.
- Dataset-specific edges provide mechanistic interpretation for transfer failures.
- MIMIC is an acute comparator, not a MASLD cohort; FIB-4 during hospitalization should be interpreted as a liver/severity index rather than pure chronic fibrosis.
- Counterfactual perturbations are model-based predictive responses, not causal interventions.
- External prospective validation is needed.