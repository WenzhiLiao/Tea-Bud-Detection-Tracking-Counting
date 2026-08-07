from ultralytics import RTDETR
import torch
from pathlib import Path

# Training configuration
cfg = {
    'model': '/root/yolo11n.pt',
    'data': '/root/data_tea.yaml',
    'epochs': 150,
    'imgsz': 640,
    'batch': 16,
    'device': 0 if torch.cuda.is_available() else 'cpu',
    'workers': 4,
    'cache': 'disk',
    'optimizer': 'AdamW',
    'lr0': 0.001,
    'weight_decay': 0.0005,
    'amp': True,
    'project': 'runs/yolo11',
    'name': 'exp-yolo11n',
    'exist_ok': True,
    'cos_lr': True,
    'patience': 50,
    'plots': True,
}

def get_model_metrics(model, data_yaml, imgsz=640):
    """Validate model and return metrics."""
    val_results = model.val(
        data=data_yaml,
        imgsz=imgsz,
        batch=cfg['batch'],
        device=cfg['device'],
        workers=cfg['workers'],
    )
    
    # Extract metrics
    metrics_dict = {
        'Precision (%)': val_results.box.mp * 100,
        'Recall (%)': val_results.box.mr * 100,
        'mAP@0.5 (%)': val_results.box.map50 * 100,
        'mAP@0.5:0.95 (%)': val_results.box.map * 100,
    }
    
    # Model size
    total_params = sum(p.numel() for p in model.model.parameters())
    metrics_dict['Parameters (M)'] = total_params / 1e6
    
    # GFLOPs
    if hasattr(val_results.box, 'gflops'):
        metrics_dict['GFLOPs'] = val_results.box.gflops
    else:
        metrics_dict['GFLOPs'] = 0.0
    
    return metrics_dict

def print_metrics_table(metrics_dict):
    """Pretty print metrics in table format."""
    print("\n" + "=" * 70)
    print("TEA BUD DETECTION - VALIDATION METRICS")
    print("=" * 70)
    print(f"{'Metric':<22} {'Value':>15} {'':<33}")
    print("-" * 70)
    print(f"{'Precision (%)':<22} {metrics_dict['Precision (%)']:>15.2f}")
    print(f"{'Recall (%)':<22} {metrics_dict['Recall (%)']:>15.2f}")
    print(f"{'mAP@0.5 (%)':<22} {metrics_dict['mAP@0.5 (%)']:>15.2f}")
    print(f"{'mAP@0.5:0.95 (%)':<22} {metrics_dict['mAP@0.5:0.95 (%)']:>15.2f}")
    print(f"{'Parameters (M)':<22} {metrics_dict['Parameters (M)']:>15.2f}")
    print(f"{'GFLOPs':<22} {metrics_dict['GFLOPs']:>15.2f}")
    print("=" * 70)

def main():
    """Main training and evaluation pipeline."""
    
    # 1. Load and train
    print("🚀 Starting tea bud detection training...")
    model = RTDETR(cfg['model'])
    results = model.train(**cfg)
    
    # 2. Load best model
    best_path = Path(cfg['project']) / cfg['name'] / 'weights' / 'best.pt'
    print(f"\n📁 Loading best model from: {best_path}")
    best_model = RTDETR(str(best_path))
    
    # 3. Evaluate
    print("📊 Evaluating on validation set...")
    metrics = get_model_metrics(best_model, cfg['data'], cfg['imgsz'])
    
    # 4. Print results
    print_metrics_table(metrics)
    
    # 5. Return results
    return metrics, results

if __name__ == "__main__":
    metrics, results = main()