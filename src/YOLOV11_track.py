from pathlib import Path
import cv2
import pandas as pd
from ultralytics import YOLO

# ==================== 配置 ====================
WEIGHTS_PATH = r"D:\best.pt"
SOURCE_VIDEO = r"D:\video.mp4"

CONF_THRES = 0.25  # 适当降低阈值减少漏检
IOU_THRES = 0.5
CLASSES = [0]

PROJECT_NAME = "runs/track"
EXPERIMENT_NAME = "tea_track"
SAVE_VID = True
SAVE_TXT = True
SHOW_VIEW = False
DEVICE = ""
EXIST_OK = True
MAX_FRAMES = 210

# GT 标注使用的图像尺寸（用于坐标缩放）
GT_WIDTH, GT_HEIGHT = 1280, 720
# ============================================

def main():
    model = YOLO(WEIGHTS_PATH)

    # 获取原始视频尺寸，用于坐标缩放
    cap = cv2.VideoCapture(SOURCE_VIDEO)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    scale_x = GT_WIDTH / orig_w
    scale_y = GT_HEIGHT / orig_h
    print(f"原始视频尺寸: {orig_w}x{orig_h}, 缩放比例: {scale_x:.3f}, {scale_y:.3f}")

    # 准备输出目录
    save_dir = Path(PROJECT_NAME) / EXPERIMENT_NAME
    save_dir.mkdir(parents=True, exist_ok=EXIST_OK)

    # 视频写入器
    if SAVE_VID:
        cap = cv2.VideoCapture(SOURCE_VIDEO)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        out_video_path = save_dir / "tracked_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (GT_WIDTH, GT_HEIGHT))

    if SAVE_TXT:
        txt_path = save_dir / "tracking_results.txt"

    # 关键：使用 persist=True 确保跟踪状态跨帧持续
    results = model.track(
        source=SOURCE_VIDEO,
        conf=CONF_THRES,
        iou=IOU_THRES,
        classes=CLASSES,
        tracker="botsort.yaml",
        device=DEVICE,
        stream=True,
        verbose=False,
        persist=True
    )

    frame_count = 0
    txt_lines = []
    # 用于实时统计每帧的茶芽数量
    frame_counts = []

    for result in results:
        if MAX_FRAMES is not None and frame_count >= MAX_FRAMES:
            break
        frame_count += 1
        print(f"Processing frame {frame_count}...")

        im0 = result.orig_img
        im0_resized = cv2.resize(im0, (GT_WIDTH, GT_HEIGHT))

        # 当前帧的茶芽数量
        current_frame_count = 0

        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.cpu().numpy().astype(int)
            current_frame_count = len(track_ids)  # 当前帧的茶芽数量

            for box, tid in zip(boxes, track_ids):
                x1, y1, x2, y2 = box
                x1_gt = x1 * scale_x
                y1_gt = y1 * scale_y
                w_gt = (x2 - x1) * scale_x
                h_gt = (y2 - y1) * scale_y
                line = f"{frame_count},{tid},{x1_gt:.1f},{y1_gt:.1f},{w_gt:.1f},{h_gt:.1f},1,1"
                txt_lines.append(line)

                if SAVE_VID or SHOW_VIEW:
                    x1_draw = int(x1_gt)
                    y1_draw = int(y1_gt)
                    x2_draw = int(x1_gt + w_gt)
                    y2_draw = int(y1_gt + h_gt)
                    cv2.rectangle(im0_resized, (x1_draw, y1_draw), (x2_draw, y2_draw), (0, 255, 0), 2)
                    cv2.putText(im0_resized, f"{tid}", (x1_draw, y1_draw - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 记录当前帧的茶芽数量
        frame_counts.append(current_frame_count)

        # 在视频帧上实时显示当前帧计数（可选）
        if SAVE_VID or SHOW_VIEW:
            cv2.putText(im0_resized, f"Count: {current_frame_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if SAVE_VID:
            video_writer.write(im0_resized)

        if SHOW_VIEW:
            cv2.imshow("Tracking", im0_resized)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # ==================== 计数统计输出 ====================
    if SAVE_TXT:
        with open(txt_path, 'w') as f:
            f.write("\n".join(txt_lines))
        print(f"✅ 跟踪结果 TXT 已保存: {txt_path} (共 {len(txt_lines)} 条记录)")

        # 读取跟踪结果进行详细统计
        df = pd.read_csv(txt_path, header=None,
                         names=['frame', 'id', 'x', 'y', 'w', 'h', 'conf', 'cls'])

        # 1. 累计计数：视频中一共出现多少个不同的茶芽
        unique_ids = df['id'].nunique()
        max_id = df['id'].max()

        # 2. 瞬时计数：每帧茶芽数量统计
        frame_count_stats = df.groupby('frame')['id'].count()
        avg_per_frame = frame_count_stats.mean()
        max_per_frame = frame_count_stats.max()
        min_per_frame = frame_count_stats.min()

        # 3. 轨迹长度统计（每个茶芽持续了多少帧）
        track_lengths = df.groupby('id')['frame'].count()
        avg_track_length = track_lengths.mean()
        max_track_length = track_lengths.max()

        # 打印统计结果
        print("\n" + "=" * 50)
        print("📊 茶芽计数统计结果")
        print("=" * 50)
        print(f"✅ 累计总数：视频中一共出现了 {unique_ids} 个不同的茶芽")
        print(f"📍 最大 ID 号：{max_id}")
        print(f"\n📈 瞬时计数（每帧）：")
        print(f"   - 平均每帧：{avg_per_frame:.1f} 个茶芽")
        print(f"   - 单帧最多：{max_per_frame} 个茶芽")
        print(f"   - 单帧最少：{min_per_frame} 个茶芽")
        print(f"\n🎯 轨迹统计：")
        print(f"   - 平均轨迹长度：{avg_track_length:.1f} 帧/茶芽")
        print(f"   - 最长轨迹：{max_track_length} 帧")
        print(f"   - 最短轨迹：{track_lengths.min()} 帧")

        # 保存详细统计到 CSV 文件
        # 每帧计数
        frame_count_df = pd.DataFrame({
            'frame': frame_count_stats.index,
            'tea_bud_count': frame_count_stats.values
        })
        frame_count_df.to_csv(save_dir / "frame_counts.csv", index=False)

        # 每个茶芽的轨迹长度
        track_df = pd.DataFrame({
            'id': track_lengths.index,
            'frames_appeared': track_lengths.values
        }).sort_values('frames_appeared', ascending=False)
        track_df.to_csv(save_dir / "track_lengths.csv", index=False)

        # 汇总统计
        summary_df = pd.DataFrame({
            'metric': ['total_unique_buds', 'max_id', 'avg_buds_per_frame', 'max_buds_per_frame',
                       'min_buds_per_frame', 'avg_track_length', 'max_track_length', 'min_track_length',
                       'total_frames'],
            'value': [unique_ids, max_id, round(avg_per_frame, 2), max_per_frame,
                      min_per_frame, round(avg_track_length, 2), max_track_length, track_lengths.min(), frame_count]
        })
        summary_df.to_csv(save_dir / "count_summary.csv", index=False)

        print(f"\n💾 详细统计文件已保存：")
        print(f"   - {save_dir / 'frame_counts.csv'}（每帧茶芽数量）")
        print(f"   - {save_dir / 'track_lengths.csv'}（每个茶芽的轨迹长度）")
        print(f"   - {save_dir / 'count_summary.csv'}（汇总统计）")
        print("=" * 50)

    if SAVE_VID:
        video_writer.release()
        print(f"\n✅ 输出视频已保存: {out_video_path} (共 {frame_count} 帧)")
        print(f"   注意：视频左上角会实时显示当前帧的茶芽数量")

    print(f"\n✅ 跟踪完成！结果保存在: {save_dir}")


if __name__ == "__main__":
    main()