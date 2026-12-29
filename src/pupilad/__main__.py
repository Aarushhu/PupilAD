import importlib
import sys

COMMANDS = {
    "app": "pupilad.app.server",
    "download": "pupilad.ds003838.download",
    "preprocess": "pupilad.ds003838.preprocess",
    "quality-table": "pupilad.ds003838.quality",
    "features": "pupilad.ds003838.features",
    "pupil-features": "pupilad.ds003838.pupil_features",
    "validate": "pupilad.ds003838.validate",
    "load-decoding": "pupilad.ds003838.load_decoding",
    "model-comparison": "pupilad.ds003838.model_comparison",
    "sampling-rate": "pupilad.ds003838.sampling_rate",
    "shap": "pupilad.explain.shap_row8",
    "stage2-synthetic": "pupilad.stage2.synthetic",
    "stage2-adni": "pupilad.stage2.adni",
    "simulated-mci": "pupilad.ds003838.simulated_mci",
    "oddball-preprocess": "pupilad.oddball.preprocess",
    "oddball-replicate": "pupilad.oddball.replicate",
    "oddball-figure": "pupilad.oddball.figure",
    "oddball-simulated-ad": "pupilad.oddball.simulated_ad",
    "patient-pilot": "pupilad.patient_pilot",
    "mci-oddball": "pupilad.mci_oddball",
    "combined-extract": "pupilad.combined.sources",
    "combined-score": "pupilad.combined.model",
    "combined-simulated": "pupilad.combined.simulated",
    "combined-figure": "pupilad.combined.figure",
    "list-length": "pupilad.combined.list_length",
    "pupil-link": "pupilad.pupil_link",
    "lc-scan": "pupilad.lc_scan",
    "chain-figure": "pupilad.chain_figure",
    "tau-pupil-inputs": "pupilad.tau_pupil.inputs",
    "tau-pupil-power": "pupilad.tau_pupil.power",
    "tau-pupil-pipeline": "pupilad.tau_pupil.pipeline",
    "directed-index": "pupilad.directed_index",
    "goal-map": "pupilad.goal_map",
    "tau-pupil-figure": "pupilad.tau_pupil.figure",
    "stroop-preprocess": "pupilad.stroop.preprocess",
    "stroop-replicate": "pupilad.stroop.replicate",
    "stroop-figure": "pupilad.stroop.figure",
    "scorecard-figure": "pupilad.scorecard_figure",
    "train": "pupilad.validation.synthetic_recovery",
    "synthetic-digitspan": "pupilad.synthetic.digit_span",
    "synthetic-score": "pupilad.synthetic.score",
    "synthetic-sweep": "pupilad.synthetic.sweep",
    "lc-check": "pupilad.validation.lc_score",
    "lcei": "pupilad.index.lcei",
    "tau-bridge": "pupilad.adni.tau_bridge",
    "tobii-features": "pupilad.tobii.ingest",
    "plr-features": "pupilad.plr.ingest",
    "extract-webcam": "pupilad.webcam.video_extraction",
    "webcam-trials": "pupilad.webcam.trial_table",
    "battery-score": "pupilad.battery_score",
    "battery-check": "pupilad.battery_check",
    "battery-screen": "pupilad.battery_screen",
    "combined-flag": "pupilad.combined_flag",
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: pupilad {{{','.join(COMMANDS)}}} [options]")
        return 2
    importlib.import_module(COMMANDS[argv[0]]).main(argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
