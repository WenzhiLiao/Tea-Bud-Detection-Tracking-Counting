from ultralytics import RTDETR
import torch
import csv
from datetime import datetime

# Configuration
CONFIG = {
    'model': '/root/rtdetr-l.pt',
    'data': '/root/data_tea.yaml',
    'epochs': 150,
    'imgsz': 640,
    'batch': 16,
    'device': 0,
    'workers': 12,
    'cache': True,
    'optimizer': 'auto',
    'lr0': 0.001,
    'weight_decay': 0.0005,
    'amp': True,
    'project': 'runs/rtdetr',
    'name': 'exp-rtdetr-l',
    'exist_ok': True,
    'cos_lr': True,
    'patience': 50,
    'plots': True,
}

# 1. Load and train
model = RTDETR(CONFIG['model'])
results = model.train(**CONFIG)

# 2. Validate best model
best_model_path = f"{CONFIG['project']}/{CONFIG['name']}/weights/best.pt"
best_model = RTDETR(best_model_path)

val_results = best_model.val(
    data=CONFIG['data'],
    imgsz=CONFIG['imgsz'],
    batch=CONFIG['batch'],
    device=CONFIG['device'],
    workers=CONFIG['workers'],
)

# 3. Extract metrics
precision = val_results.box.mp * 100
recall = val_results.box.mr * 100
map50 = val_results.box.map50 * 100
map50_95 = val_results.box.map * 100
params = sum(p.numel() for p in best_model.model.parameters()) / 1e6
gflops = val_results.box.gflops if hasattr(val_results.box, 'gflops') else None

# 4. Print results
print("\n" + "=" * 70)
print("RTDETR-l VALIDATION RESULTS")
print("=" * 70)
print(f"{'Metric':<22} {'Value':>15}")
print("-" * 70)
print(f"{'Precision (%)':<22} {precision:>15.2f}")
print(f"{'Recall (%)':<22} {recall:>15.2f}")
print(f"{'mAP@0.5 (%)':<22} {map50:>15.2f}")
print(f"{'mAP@0.5:0.95 (%)':<22} {map50_95:>15.2f}")
print(f"{'Parameters (M)':<22} {params:>15.2f}")
if gflops:
    print(f"{'GFLOPs':<22} {gflops:>15.2f}")
print("=" * 70)

# 5. Export to CSV
csv_file = f"rtdetr-l_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Model', 'Precision (%)', 'Recall (%)', 'mAP@0.5 (%)', 
                     'mAP@0.5:0.95 (%)', 'Parameters (M)', 'GFLOPs'])
    writer.writerow([
        'RTDETR-l',
        f"{precision:.2f}",
        f"{recall:.2f}",
        f"{map50:.2f}",
        f"{map50_95:.2f}",
        f"{params:.2f}",
        f"{gflops:.2f}" if gflops else "N/A"
    ])
print(f"\n📊 Results exported to: {csv_file}")