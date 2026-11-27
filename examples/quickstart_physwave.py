"""Run from the repository root after installing PhysWave with pip install -e ."""

import numpy as np
import pandas as pd
import physwave as pw


def main():
    # Two groups of four independent patients, with two sections per patient.
    cohort = pw.simulate_cohort(
        "micro_scale_aggregation",
        patients=8,
        sections_per_patient=2,
        shape=(9, 9),
        genes=6,
        seed=42,
    )

    # Estimate physical-band energies and remove the high-frequency nugget.
    sections = []
    for section in cohort.sections:
        energies = pw.analyze_section(
            section,
            cohort.wavelengths,
            nugget_power=2,
            reference="none",
        )
        sections.append(energies)

    # Combine sections within patients before permuting patient group labels.
    result = pw.analyze_cohort(pd.concat(sections, ignore_index=True))
    summary = result["omnibus"].sort_values(["p", "gene"])
    summary = summary.rename(columns={
        "n_patients": "patients",
        "statistic": "max_abs_t",
        "p": "omnibus_p",
        "bh": "BH_q",
    })
    # Fit a separate moderated group contrast at the prespecified fine wavelength.
    patients = result["patients"]
    fine = patients.loc[patients.wavelength == 40].pivot(
        index=["patient_id", "group"], columns="gene", values="debiased"
    )
    design = np.column_stack([np.ones(len(fine)), fine.index.get_level_values("group")])
    eb = pw.moderated_model(fine.to_numpy(), design, contrast=[0, 1])
    summary["EB_q_40um"] = summary.gene.map(pd.Series(eb["bh"], index=fine.columns))
    columns = ["gene", "patients", "assignments", "max_abs_t", "omnibus_p", "BH_q", "EB_q_40um"]
    print("Patient-level omnibus tests across wavelengths (micrometres):",
          ", ".join(f"{w:g}" for w in cohort.wavelengths))
    print(summary[columns].to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
