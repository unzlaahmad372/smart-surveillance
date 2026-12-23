"""
OmniGuard — Model Validation Script (mAP on a labelled data.yaml)
Runs YOLOv8 validation on all three detection models and prints
mAP@0.5, mAP@0.5:0.95, precision, and recall for each.

Usage:
    python validate_models.py                        # uses paths from config/settings.yaml
    python validate_models.py --fire models/fire_detector.pt --data data/fire/data.yaml
    python validate_models.py --weapon models/weapon_detector.pt --data data/weapon-detection/data.yaml
"""

import argparse
import yaml
from pathlib import Path
from ultralytics import YOLO


def load_config():
    p = Path("config/settings.yaml")
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def evaluate(model_path: str, data_yaml: str | None, label: str, imgsz: int = 640):
    path = Path(model_path)
    if not path.exists():
        print(f"  [SKIP] {label}: model not found at {model_path}")
        return None

    if data_yaml and not Path(data_yaml).exists():
        print(f"  [SKIP] {label}: data yaml not found at {data_yaml}")
        return None

    print(f"\n{'='*60}")
    print(f"  Evaluating: {label}")
    print(f"  Model : {model_path}")
    print(f"  Data  : {data_yaml or 'not provided — skipping val, showing model info only'}")
    print(f"{'='*60}")

    model = YOLO(model_path)
    print(f"  Classes: {list(model.names.values())}")

    if not data_yaml:
        return None

    results = model.val(data=data_yaml, imgsz=imgsz, verbose=False)

    metrics = {
        "mAP50":     round(float(results.box.map50),  4),
        "mAP50-95":  round(float(results.box.map),    4),
        "precision": round(float(results.box.mp),     4),
        "recall":    round(float(results.box.mr),     4),
    }

    print(f"\n  Results for {label}:")
    print(f"    mAP@0.5      : {metrics['mAP50']:.4f}")
    print(f"    mAP@0.5:0.95 : {metrics['mAP50-95']:.4f}")
    print(f"    Precision    : {metrics['precision']:.4f}")
    print(f"    Recall       : {metrics['recall']:.4f}")

    # Per-class breakdown
    if hasattr(results.box, "ap_class_index") and results.box.ap_class_index is not None:
        print(f"\n  Per-class AP@0.5:")
        for i, cls_idx in enumerate(results.box.ap_class_index):
            cls_name = model.names.get(int(cls_idx), str(cls_idx))
            ap = results.box.ap50[i] if hasattr(results.box, "ap50") else float("nan")
            print(f"    {cls_name:<20} {ap:.4f}")

    return metrics


def main():
    cfg = load_config()
    det = cfg.get("detection", {})

    parser = argparse.ArgumentParser(description="Evaluate OmniGuard detection models")
    parser.add_argument("--fire",        default=det.get("fire_model_path",   "models/fire_detector.pt"))
    parser.add_argument("--weapon",      default=det.get("weapon_model_path", "models/weapon_detector.pt"))
    parser.add_argument("--person",      default=det.get("model_path",        "models/omniguard_yolov8.pt"))
    parser.add_argument("--fire-data",   default=None, help="Path to fire dataset data.yaml")
    parser.add_argument("--weapon-data", default=None, help="Path to weapon dataset data.yaml")
    parser.add_argument("--person-data", default=None, help="Path to person dataset data.yaml")
    parser.add_argument("--imgsz",       type=int, default=640)
    args = parser.parse_args()

    # Auto-discover data.yaml files if not provided
    if not args.fire_data:
        candidates = list(Path("data").rglob("*fire*data.yaml")) + list(Path("data").rglob("*fire*/data.yaml"))
        args.fire_data = str(candidates[0]) if candidates else None

    if not args.weapon_data:
        candidates = list(Path("data").rglob("*weapon*data.yaml")) + list(Path("data").rglob("*weapon*/data.yaml"))
        args.weapon_data = str(candidates[0]) if candidates else None

    all_results = {}

    r = evaluate(args.fire,   args.fire_data,   "Fire / Smoke Model", args.imgsz)
    if r:
        all_results["fire"] = r

    r = evaluate(args.weapon, args.weapon_data, "Weapon Model",       args.imgsz)
    if r:
        all_results["weapon"] = r

    r = evaluate(args.person, args.person_data, "Person Model",       args.imgsz)
    if r:
        all_results["person"] = r

    if all_results:
        print(f"\n{'='*60}")
        print("  Summary")
        print(f"{'='*60}")
        print(f"  {'Model':<20} {'mAP@0.5':>10} {'mAP@0.5:0.95':>14} {'Precision':>11} {'Recall':>8}")
        print(f"  {'-'*65}")
        for name, m in all_results.items():
            print(f"  {name:<20} {m['mAP50']:>10.4f} {m['mAP50-95']:>14.4f} {m['precision']:>11.4f} {m['recall']:>8.4f}")
        print()

        # Save to results/evaluation.yaml
        Path("results").mkdir(exist_ok=True)
        import datetime
        output = {
            "evaluated_at": datetime.datetime.now().isoformat(),
            "models": {
                "fire":   args.fire,
                "weapon": args.weapon,
                "person": args.person,
            },
            "metrics": all_results,
        }
        out_path = Path("results/evaluation.yaml")
        out_path.write_text(yaml.dump(output, default_flow_style=False))
        print(f"  Results saved to {out_path}")
    else:
        print("\n  No models could be evaluated (missing data.yaml files).")
        print("  Provide --fire-data and/or --weapon-data pointing to your dataset data.yaml.")


if __name__ == "__main__":
    main()
