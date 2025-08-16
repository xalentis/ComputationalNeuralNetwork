import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.formula.api import ols

df = pd.read_csv('RCT_Emulator_Analysis/rct_simulation_results.csv')
df_pathology = df[df['Condition'] != 'Healthy_AGHE'].copy()
df_pathology['Pathology'] = df_pathology['Condition'].apply(lambda x: x.split('_')[0])
df_pathology['Diet'] = df_pathology['Condition'].apply(lambda x: x.split('_')[1])

outcomes = {
    "Mean_ATP": "Metabolic Level (ATP)",
    "Mean_Recovery_Rate": "Network Stability (Recovery Rate)",
    "Memory_Score_20_Noise": "Cognitive Performance (Recall Score at 20% Noise)"
}


print("STATISTICAL ANALYSIS OF RCT SIMULATION RESULTS")

for col, name in outcomes.items():
    print(f"\n{'='*60}\nANALYSIS FOR: {name}\n{'='*60}")

    # 1. Two-Way ANOVA
    print("\n--- Two-Way ANOVA Results ---")
    formula = f"Q('{col}') ~ C(Pathology) + C(Diet) + C(Pathology):C(Diet)"
    model = ols(formula, data=df_pathology).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    print(anova_table)

    # 2. Paired T-tests for the KD Intervention
    print("\n--- Paired T-test Results (AGHE vs. KD Intervention) ---")

    # Bipolar Condition
    bipolar_aghe = df[df['Condition'] == 'Bipolar_AGHE'][col]
    bipolar_kd = df[df['Condition'] == 'Bipolar_KD'][col]
    t_stat_bipolar, p_val_bipolar = stats.ttest_rel(bipolar_aghe, bipolar_kd)
    print(f"Bipolar Disorder:\n  - P-value: {p_val_bipolar:.4f}")
    if p_val_bipolar < 0.05:
        print("  - Result: The difference is statistically significant.")
    else:
        print("  - Result: The difference is not statistically significant.")

    # Schizophrenia Condition
    schizo_aghe = df[df['Condition'] == 'Schizophrenia_AGHE'][col]
    schizo_kd = df[df['Condition'] == 'Schizophrenia_KD'][col]
    t_stat_schizo, p_val_schizo = stats.ttest_rel(schizo_aghe, schizo_kd)
    print(f"\nSchizophrenia:\n  - P-value: {p_val_schizo:.4f}")
    if p_val_schizo < 0.05:
        print("  - Result: The difference is statistically significant.")
    else:
        print("  - Result: The difference is not statistically significant.")
