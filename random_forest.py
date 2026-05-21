import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from datetime import datetime


# ── Configuración ──────────────────────────────────────────────────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(DATA_DIR, "models")
REPORT_PATH = os.path.join(DATA_DIR, "training_report.txt")
RANDOM_STATE = 42
N_FOLDS = 5

BLOOD_CSV = os.path.join(DATA_DIR, "Clean_Diagnosis-Blood.csv")
LCR_CSV = os.path.join(DATA_DIR, "Clean_Diagnosis-LCR.csv")

BLOOD_FEATURES = ["pT217_F", "AB42_F", "AB40_F", "AB42_AB40_F",
                   "pT217_AB42_F", "NfL_Q", "GFAP_Q"]
LCR_FEATURES = ["ABETA42", "TAU", "PTAU"]

os.makedirs(MODEL_DIR, exist_ok=True)


# ── Carga y preparación de datos ───────────────────────────────────
def load_data():
    blood = pd.read_csv(BLOOD_CSV)
    lcr = pd.read_csv(LCR_CSV)
    return blood, lcr


def prepare_dataset(df, feature_cols, name):
    """Limpia y prepara un dataframe para entrenamiento."""
    df = df[["PTID", "DX"] + feature_cols].copy()
    df = df.dropna(subset=feature_cols + ["DX"])
    # Eliminar filas con DX inválido
    df = df[df["DX"].isin(["NC", "MCI", "AD"])]
    print(f"[{name}] Filas válidas: {len(df)} | Clases: {df['DX'].value_counts().to_dict()}")
    return df


def merge_datasets(blood, lcr):
    """Une Blood y LCR por PTID, verificando paridad de DX."""
    merged = pd.merge(blood[["PTID", "DX"] + BLOOD_FEATURES],
                      lcr[["PTID", "DX"] + LCR_FEATURES],
                      on="PTID", suffixes=("_blood", "_lcr"))

    # Verificar paridad de DX entre las dos bases
    mismatch = merged[merged["DX_blood"] != merged["DX_lcr"]]
    if len(mismatch) > 0:
        print(f"[COMBINADO] ADVERTENCIA: {len(mismatch)} PTIDs con DX diferente entre Blood y LCR:")
        print(mismatch[["PTID", "DX_blood", "DX_lcr"]].to_string(index=False))
        # Eliminar registros con discrepancia
        merged = merged[merged["DX_blood"] == merged["DX_lcr"]]
        print(f"[COMBINADO] Se eliminaron registros con DX inconsistente.")

    merged["DX"] = merged["DX_blood"]
    merged = merged.drop(columns=["DX_blood", "DX_lcr"])

    combined_features = BLOOD_FEATURES + LCR_FEATURES
    merged = merged.dropna(subset=combined_features)
    merged = merged[merged["DX"].isin(["NC", "MCI", "AD"])]
    print(f"[COMBINADO] Filas válidas: {len(merged)} | Clases: {merged['DX'].value_counts().to_dict()}")
    return merged, combined_features


# ── Entrenamiento y evaluación ─────────────────────────────────────
def train_and_evaluate(X, y, model_name, feature_names):
    """Entrena un Random Forest con validación cruzada estratificada y retorna métricas."""
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # Validación cruzada estratificada
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
    cv_results = cross_validate(rf, X, y_encoded, cv=skf, scoring=scoring,
                                return_train_score=True)

    # Entrenamiento final con todos los datos
    rf.fit(X, y_encoded)

    # Predicciones sobre el set completo (para reporte)
    y_pred = rf.predict(X)
    full_report = classification_report(y, le.inverse_transform(y_pred),
                                        target_names=class_names, output_dict=True)
    cm = confusion_matrix(y, le.inverse_transform(y_pred), labels=class_names)

    # Importancia de features
    importances = dict(zip(feature_names, rf.feature_importances_))
    importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    metrics = {
        "model_name": model_name,
        "n_samples": len(y),
        "n_features": len(feature_names),
        "class_distribution": pd.Series(y).value_counts().to_dict(),
        "cv_train_accuracy": f"{cv_results['train_accuracy'].mean():.4f} ± {cv_results['train_accuracy'].std():.4f}",
        "cv_test_accuracy": f"{cv_results['test_accuracy'].mean():.4f} ± {cv_results['test_accuracy'].std():.4f}",
        "cv_test_f1_macro": f"{cv_results['test_f1_macro'].mean():.4f} ± {cv_results['test_f1_macro'].std():.4f}",
        "cv_test_precision_macro": f"{cv_results['test_precision_macro'].mean():.4f} ± {cv_results['test_precision_macro'].std():.4f}",
        "cv_test_recall_macro": f"{cv_results['test_recall_macro'].mean():.4f} ± {cv_results['test_recall_macro'].std():.4f}",
        "full_data_accuracy": accuracy_score(y, le.inverse_transform(y_pred)),
        "classification_report": full_report,
        "confusion_matrix": cm,
        "class_names": class_names,
        "feature_importances": importances,
        "cv_fold_accuracies": cv_results["test_accuracy"].tolist(),
    }

    return rf, le, metrics


def save_model(rf, le, model_name):
    """Guarda el modelo y el label encoder."""
    model_path = os.path.join(MODEL_DIR, f"{model_name}_rf.joblib")
    encoder_path = os.path.join(MODEL_DIR, f"{model_name}_label_encoder.joblib")
    joblib.dump(rf, model_path)
    joblib.dump(le, encoder_path)
    print(f"[{model_name}] Modelo guardado en: {model_path}")
    return model_path


def load_model(model_name):
    """Carga un modelo previamente guardado."""
    model_path = os.path.join(MODEL_DIR, f"{model_name}_rf.joblib")
    encoder_path = os.path.join(MODEL_DIR, f"{model_name}_label_encoder.joblib")
    if os.path.exists(model_path) and os.path.exists(encoder_path):
        rf = joblib.load(model_path)
        le = joblib.load(encoder_path)
        print(f"[{model_name}] Modelo cargado desde: {model_path}")
        return rf, le
    return None, None


# ── Generación de reporte ──────────────────────────────────────────
def generate_report(all_metrics):
    """Genera un reporte de texto con los resultados de los tres modelos."""
    lines = []
    lines.append("=" * 80)
    lines.append("REPORTE DE ENTRENAMIENTO Y VALIDACIÓN - RANDOM FOREST")
    lines.append(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Validación cruzada estratificada: {N_FOLDS} folds")
    lines.append("=" * 80)

    for m in all_metrics:
        lines.append("")
        lines.append("-" * 80)
        lines.append(f"MODELO: {m['model_name']}")
        lines.append("-" * 80)
        lines.append(f"  Muestras totales: {m['n_samples']}")
        lines.append(f"  Número de features: {m['n_features']}")
        lines.append(f"  Distribución de clases: {m['class_distribution']}")
        lines.append("")
        lines.append("  VALIDACIÓN CRUZADA ({}-fold):".format(N_FOLDS))
        lines.append(f"    Accuracy entrenamiento:  {m['cv_train_accuracy']}")
        lines.append(f"    Accuracy validación:     {m['cv_test_accuracy']}")
        lines.append(f"    F1-score (macro):        {m['cv_test_f1_macro']}")
        lines.append(f"    Precision (macro):       {m['cv_test_precision_macro']}")
        lines.append(f"    Recall (macro):          {m['cv_test_recall_macro']}")
        lines.append(f"    Accuracy por fold:       {[f'{a:.4f}' for a in m['cv_fold_accuracies']]}")
        lines.append("")
        lines.append(f"  ENTRENAMIENTO COMPLETO (todos los datos):")
        lines.append(f"    Accuracy: {m['full_data_accuracy']:.4f}")
        lines.append("")
        lines.append("  MATRIZ DE CONFUSION:")
        lines.append(f"    {'':>8} " + "  ".join(f"{c:>6}" for c in m["class_names"]))
        for i, row in enumerate(m["confusion_matrix"]):
            lines.append(f"    {m['class_names'][i]:>8} " + "  ".join(f"{v:>6}" for v in row))
        lines.append("")
        lines.append("  REPORTE POR CLASE:")
        for cls in m["class_names"]:
            r = m["classification_report"][cls]
            lines.append(f"    {cls:>5}: precision={r['precision']:.3f}  "
                         f"recall={r['recall']:.3f}  f1={r['f1-score']:.3f}  "
                         f"support={int(r['support'])}")
        lines.append("")
        lines.append("  IMPORTANCIA DE FEATURES:")
        for feat, imp in m["feature_importances"].items():
            bar = "#" * int(imp * 50)
            lines.append(f"    {feat:>20}: {imp:.4f}  {bar}")

    lines.append("")
    lines.append("=" * 80)
    lines.append("FIN DEL REPORTE")
    lines.append("=" * 80)

    report_text = "\n".join(lines)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\nReporte guardado en: {REPORT_PATH}")
    return report_text


# ── Main ───────────────────────────────────────────────────────────
def main():
    print("Cargando datos...")
    blood_raw, lcr_raw = load_data()

    # Preparar datasets individuales
    blood = prepare_dataset(blood_raw, BLOOD_FEATURES, "BLOOD")
    lcr = prepare_dataset(lcr_raw, LCR_FEATURES, "LCR")

    # Preparar dataset combinado
    combined, combined_features = merge_datasets(blood, lcr)

    all_metrics = []

    # ── Modelo 1: Blood ──
    print("\n" + "=" * 40)
    print("Entrenando modelo BLOOD...")
    X_blood = blood[BLOOD_FEATURES].values
    y_blood = blood["DX"].values
    rf_blood, le_blood, metrics_blood = train_and_evaluate(
        X_blood, y_blood, "BLOOD", BLOOD_FEATURES)
    save_model(rf_blood, le_blood, "BLOOD")
    all_metrics.append(metrics_blood)

    # ── Modelo 2: LCR ──
    print("\n" + "=" * 40)
    print("Entrenando modelo LCR...")
    X_lcr = lcr[LCR_FEATURES].values
    y_lcr = lcr["DX"].values
    rf_lcr, le_lcr, metrics_lcr = train_and_evaluate(
        X_lcr, y_lcr, "LCR", LCR_FEATURES)
    save_model(rf_lcr, le_lcr, "LCR")
    all_metrics.append(metrics_lcr)

    # ── Modelo 3: Combinado ──
    print("\n" + "=" * 40)
    print("Entrenando modelo COMBINADO...")
    X_combined = combined[combined_features].values
    y_combined = combined["DX"].values
    rf_combined, le_combined, metrics_combined = train_and_evaluate(
        X_combined, y_combined, "COMBINADO", combined_features)
    save_model(rf_combined, le_combined, "COMBINADO")
    all_metrics.append(metrics_combined)

    # ── Reporte ──
    report = generate_report(all_metrics)
    print("\n" + report)


if __name__ == "__main__":
    main()
