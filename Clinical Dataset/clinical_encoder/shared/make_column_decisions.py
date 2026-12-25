"""Writes column_decisions.csv: every column in the five GDC tables, kept or ignored, with the reason."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = {
    "cases.submitter_id": "Patient ID: joins the tables and modalities, never a model input",
    "demographic.vital_status": "LABEL: died or alive",
    "demographic.days_to_death": "LABEL: survival time for patients who died",
    "follow_ups.days_to_follow_up": "LABEL: survival time (last contact) for survivors",
    "diagnoses.classification_of_tumor": "FILTER: selects the primary tumour row",
    "diagnoses.diagnosis_is_primary_disease": "FILTER: selects the primary tumour row",
    "demographic.age_at_index": "INPUT: age",
    "diagnoses.ajcc_pathologic_t": "INPUT: tumour size/extent, grouped T1-T4",
    "diagnoses.ajcc_pathologic_n": "INPUT: lymph-node stage, grouped N0-N3",
    "diagnoses.ajcc_pathologic_m": "INPUT: distant metastasis, MX treated as unknown",
    "diagnoses.primary_diagnosis": "INPUT: histology, grouped ductal / lobular / other",
    "pathology_details.lymph_nodes_positive": "INPUT: number of positive nodes",
    "pathology_details.lymph_nodes_tested": "INPUT: number of nodes examined (used by MMsurv)",
    "molecular_tests.gene_symbol": "INPUT: identifies ER, PR and HER2 tests",
    "molecular_tests.test_result": "INPUT: ER, PR and HER2 status",
    "molecular_tests.molecular_analysis_method": "INPUT: lets FISH override IHC for HER2",
}
IGNORE = {
    "LEAKAGE": ("Recorded after diagnosis or reveals the outcome", [
        "cases.lost_to_followup", "follow_ups.days_to_progression", "follow_ups.days_to_recurrence",
        "follow_ups.disease_response", "follow_ups.progression_or_recurrence",
        "follow_ups.progression_or_recurrence_anatomic_site", "follow_ups.progression_or_recurrence_type",
        "follow_ups.timepoint_category", "diagnoses.days_to_diagnosis", "diagnoses.tumor_of_origin",
        "diagnoses.last_known_disease_status", "diagnoses.progression_or_recurrence",
        "diagnoses.days_to_last_follow_up", "cases.consent_type", "cases.days_to_consent"]),
    "REDUNDANT": ("Same information as a kept column", [
        "demographic.days_to_birth", "demographic.year_of_birth", "diagnoses.age_at_diagnosis",
        "diagnoses.ajcc_pathologic_stage", "diagnoses.metastasis_at_diagnosis", "diagnoses.morphology",
        "cases.disease_type", "pathology_details.micrometastasis_present", "diagnoses.icd_10_code",
        "diagnoses.tissue_or_organ_of_origin", "diagnoses.site_of_resection_or_biopsy"]),
    "CONSTANT": ("Same or nearly the same value for everyone, so nothing to learn", [
        "project.project_id", "cases.primary_site", "cases.index_date", "demographic.sex_at_birth",
        "demographic.age_is_obfuscated", "diagnoses.prior_treatment", "diagnoses.synchronous_malignancy",
        "diagnoses.prior_malignancy", "pathology_details.consistent_pathology_review",
        "other_clinical_attributes.timepoint_category", "molecular_tests.chromosome",
        "molecular_tests.variant_type", "molecular_tests.specialized_molecular_test"]),
    "SHORTCUT": ("Missing values mark two hospitals with high death counts, so models learn the hospital; age covers the biology", [
        "other_clinical_attributes.menopause_status"]),
    "ADMINISTRATIVE": ("Describes the hospital, era or paperwork rather than the tumour", [
        "demographic.country_of_residence_at_enrollment", "diagnoses.ajcc_staging_system_edition",
        "diagnoses.method_of_diagnosis", "diagnoses.year_of_diagnosis"]),
    "SOCIAL": ("Social category: confounded with hospital and access to care, and a fairness risk", [
        "demographic.race", "demographic.ethnicity"]),
    "NOT PROGNOSTIC": ("Little established link with survival", [
        "diagnoses.laterality", "diagnoses.sites_of_involvement"]),
    "TEST DETAIL": ("Raw detail behind the ER/PR/HER2 result already kept; missing for many patients", [
        "molecular_tests.cell_count", "molecular_tests.copy_number", "molecular_tests.staining_intensity_scale",
        "molecular_tests.staining_intensity_value", "molecular_tests.test_value", "molecular_tests.test_value_range"]),
}
REASON = {c: (k, r) for k, (r, cols) in IGNORE.items() for c in cols}

rows = []
for t in ["clinical", "exposure", "family_history", "follow_up", "pathology_detail"]:
    d = pd.read_csv(os.path.join(HERE, "..", "..", t + ".tsv"), sep="\t", dtype=str, na_values=["'--"], keep_default_na=False)
    for c in d:
        pts = d.loc[d[c].notna(), "cases.submitter_id"].nunique()
        if pts == 0:
            v = ("IGNORED", "EMPTY", "No value for any patient")
        elif t == "exposure":
            v = ("IGNORED", "NEARLY EMPTY", "The table covers 1 of 1,098 patients")
        elif c in KEEP:
            v = ("KEPT", KEEP[c].split(":")[0], KEEP[c])
        elif c in REASON:
            v = ("IGNORED", *REASON[c])
        elif pts <= 5:
            v = ("IGNORED", "NEARLY EMPTY", f"Only {pts} patient(s) have a value")
        elif c.startswith("treatments."):
            v = ("IGNORED", "LEAKAGE", "Treatment is given after diagnosis and chosen by risk, so it would bias a prediction made at diagnosis")
        elif c.endswith("_id"):
            v = ("IGNORED", "IDENTIFIER", "Database ID with no clinical meaning")
        else:
            raise SystemExit(f"No decision for {t}: {c}")
        rows.append((t, c, pts, *v))
out = pd.DataFrame(rows, columns=["table", "column", "patients_with_value", "decision", "category", "reason"])
out.to_csv(os.path.join(HERE, "column_decisions.csv"), index=False)
print(len(out), "columns"); print(out.groupby(["decision", "category"]).size())
