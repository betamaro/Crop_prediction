"""YOUR EXPERIMENT (MLP). Run:  python my_experiment.py     Check:  python -m pytest tests/test_8_my_experiment.py"""
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# =====================================================================================================
# PART 1 - YOUR OWN CHOICES.  Only edit the lines marked  <-- TYPE YOURS.  Nothing else in the file.
# The defaults of MLP are 100, 0.0001, 0.001 and "standard", so YOUR values must be different from those.
# =====================================================================================================

# v2: size of the ONE hidden layer (how many neurons). Type a whole number, not 100.  e.g. MY_LAYER_SIZE = 25
MY_LAYER_SIZE = 120         # <-- TYPE YOURS

# v4: alpha = penalty on big weights (bigger = simpler network). A small decimal, not 0.0001.
MY_ALPHA = 0.001               # <-- TYPE YOURS

# v5: learning_rate_init = size of each learning step. A small decimal, not 0.001.
MY_LEARNING_RATE = 0.002         # <-- TYPE YOURS

# v6: how the inputs are scaled. Type exactly "minmax" or exactly "none" (with the quote marks).
MY_SCALER = "minmax"            # <-- TYPE YOURS



# =====================================================================================================
# PART 2 - already filled in. Leave as it is.
# =====================================================================================================
MODEL_LABEL = "MLP"

VERSIONS: dict = {
    "v1 default": {},
    "v2 one layer, new size": {"hidden_layer_sizes": (MY_LAYER_SIZE,)},
    "v3 two layers": {"hidden_layer_sizes": (100, 50)},
    "v4 new alpha": {"alpha": MY_ALPHA},
    "v5 new learning rate": {"learning_rate_init": MY_LEARNING_RATE},
    "v6 new scaler": {"scaler": MY_SCALER or "standard"},
}



# ---- READY (plumbing, nothing to change) --------------------------------------------------------------
MODELS = {"kNN": KNeighborsClassifier, "MLP": MLPClassifier, "Naive Bayes": GaussianNB}
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "none": None}
MLP_DEFAULTS = {"layer": 100, "alpha": 0.0001, "lr": 0.001, "scaler": "standard"}


def make_model(**settings):
    """Build ONE untrained version: a Pipeline of [scaler, your model made with the settings]."""
    settings = dict(settings)
    scaler_name = settings.pop("scaler", "standard")
    if scaler_name not in SCALERS:
        raise ValueError(f"scaler must be one of {list(SCALERS)}, not '{scaler_name}'")
    if MODEL_LABEL not in MODELS:
        raise ValueError(f"MODEL_LABEL must be one of {list(MODELS)}")
    if MODEL_LABEL == "MLP":
        settings.setdefault("random_state", 0)           # so a version gives the same answer every run
    scaler = SCALERS[scaler_name]() if SCALERS[scaler_name] else "passthrough"
    return Pipeline([("scale", scaler), ("model", MODELS[MODEL_LABEL](**settings))])


def check_my_choices() -> None:
    """Stop with a plain message (not a scary error) if something in PART 1 is not filled in yet."""
    todo = []
    if not isinstance(MY_LAYER_SIZE, int) or MY_LAYER_SIZE < 1 or MY_LAYER_SIZE == MLP_DEFAULTS["layer"]:
        todo.append("MY_LAYER_SIZE   -> a whole number, not 100")
    if not isinstance(MY_ALPHA, (int, float)) or MY_ALPHA <= 0 or MY_ALPHA == MLP_DEFAULTS["alpha"]:
        todo.append("MY_ALPHA        -> a small decimal, not 0.0001")
    if not isinstance(MY_LEARNING_RATE, (int, float)) or MY_LEARNING_RATE <= 0 \
            or MY_LEARNING_RATE == MLP_DEFAULTS["lr"]:
        todo.append("MY_LEARNING_RATE-> a small decimal, not 0.001")
    if MY_SCALER not in ("minmax", "none"):
        todo.append('MY_SCALER       -> exactly "minmax" or "none" (with quote marks)')
    if todo:
        raise SystemExit("Not finished yet. In PART 1 at the top of my_experiment.py, still to type:\n  "
                         + "\n  ".join(todo))


# ====================================================================================== GIVEN below
def main() -> None:
    from src.crop_rec import experiments
    from src.crop_rec.config import FIGURES_DIR, METRICS_DIR
    from src.crop_rec.data import CropDataset

    

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dataset = CropDataset().load()
    experiment = experiments.VersionExperiment(make_model, VERSIONS, dataset)

    print(f"Testing {len(VERSIONS)} versions of {MODEL_LABEL} on {len(dataset.df)} rows, 5 runs each ...")
    runs = experiment.run()
    summary = experiment.summary()
    best, baseline = experiment.best_version(), next(iter(VERSIONS))

    runs.to_csv(METRICS_DIR / "versions_per_run.csv", index=False)
    summary.to_csv(METRICS_DIR / "versions_summary.csv")
    fig = experiments.versions_chart(summary, best, MODEL_LABEL)
    fig.savefig(FIGURES_DIR / "model_versions.png", dpi=150)

    print("\nResults (mean +/- std over 5 runs):")
    for name in summary.index:
        s = summary.loc[name]
        star = "   <- best" if name == best else ""
        print(f"  {name:28s} F1 {s['f1_mean']:.4f} +/- {s['f1_std']:.4f}   accuracy {s['accuracy_mean']:.4f}"
              f" +/- {s['accuracy_std']:.4f}   {s['train_seconds_mean']:.1f}s{star}")

    print(f"\nConfirming '{best}' against '{baseline}' on 5 NEW splits ...")
    confirm = experiment.confirm(best, baseline)
    confirm.to_csv(METRICS_DIR / "versions_confirmation.csv")
    for name in confirm.index:
        c = confirm.loc[name]
        print(f"  {name:28s} F1 {c['f1_mean']:.4f} +/- {c['f1_std']:.4f}   accuracy {c['accuracy_mean']:.4f}"
              f" +/- {c['accuracy_std']:.4f}")
    if best != baseline:
        gain = confirm.loc[best, "f1_mean"] - confirm.loc[baseline, "f1_mean"]
        spread = max(confirm.loc[best, "f1_std"], confirm.loc[baseline, "f1_std"])
        if gain > 2 * spread:
            verdict = "clearly bigger than the run-to-run noise"
        elif gain > spread:
            verdict = "a little bigger than the noise (call it small in your report)"
        else:
            verdict = "inside the noise (say so in your report!)"
        print(f"  difference in F1: {gain:+.4f}  vs. std {spread:.4f}  ->  {verdict}")

    label = f"My {MODEL_LABEL}: {best}"
    recommender = experiments.add_to_app(dataset, label, experiment.fit_version(best))
    print(f"\nSaved '{label}' as the main model of the web app (artifacts/models.joblib).")
    print("Saved: reports/metrics/versions_*.csv, reports/figures/model_versions.png")
    print("Next:  python -m streamlit run app.py")
    return None


if __name__ == "__main__":
    main()
