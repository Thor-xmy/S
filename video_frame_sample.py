import os
import supervision as sv
from pathlib import Path
from tqdm import tqdm

# ================= 配置区域 =================
VIDEO_PATH = "/root/autodl-tmp/sam3/videos/Knot_Tying_B001_capture1.avi"
BASE_OUTPUT_DIR = "/root/autodl-tmp/sam3/videoframes" # 提取的文件夹统一放在这个目录下

MAX_FRAMES = 300 # 想要覆盖的原视频总帧数范围

# --- 新增：抽帧功能开关与参数 ---
DO_SUBSAMPLE = True  # True: 开启抽帧; False: 不抽帧 (保留所有帧)
FRAME_STRIDE = 3     # 如果开启抽帧，每几帧抽一帧 (例如 6 意味着 30帧/秒 -> 5帧/秒)
# ============================================

def main():
    # 1. 获取原视频信息
    video_info = sv.VideoInfo.from_video_path(VIDEO_PATH)
    original_fps = round(video_info.fps)
    print(f"原视频信息: 分辨率={video_info.resolution_wh}, 总帧数={video_info.total_frames}, 帧率={original_fps}FPS")

    # 2. 动态确定目标文件夹名称和步长
    video_name = Path(VIDEO_PATH).stem # 获取不带后缀的文件名 (例如 Knot_Tying_B001_capture1)
    
    if DO_SUBSAMPLE:
        stride_val = FRAME_STRIDE
        target_fps = round(original_fps / stride_val)
        folder_name = f"{video_name}_stride{stride_val}_fps{target_fps}"
        print(f"模式: [开启抽帧] -> 每 {stride_val} 帧抽 1 帧，目标帧率约为 {target_fps} FPS")
    else:
        stride_val = 1
        folder_name = f"{video_name}_full_fps{original_fps}"
        print(f"模式: [不抽帧] -> 保留原始 {original_fps} FPS")

    # 拼接最终的目标路径并创建文件夹
    target_dir_path = os.path.join(BASE_OUTPUT_DIR, folder_name)
    source_frames = Path(target_dir_path)
    source_frames.mkdir(parents=True, exist_ok=True)
    
    # 计算在 MAX_FRAMES 范围内，实际会提取出多少帧 (用于进度条显示)
    expected_saved_frames = len(range(0, MAX_FRAMES, stride_val))
    print(f"原视频前 {MAX_FRAMES} 帧范围内，预计将提取并保存 {expected_saved_frames} 张图片。")

    # 3. 获取视频帧生成器 (核心：传入动态的 stride_val)
    frame_generator = sv.get_video_frames_generator(
        VIDEO_PATH, 
        stride=stride_val, 
        start=0, 
        end=MAX_FRAMES
    )

    # 4. 将帧保存为图像
    with sv.ImageSink(
        target_dir_path=source_frames, 
        overwrite=True, 
        image_name_pattern="{:05d}.jpg"
    ) as sink:
        # 使用 expected_saved_frames 让进度条准确显示
        for frame in tqdm(frame_generator, total=expected_saved_frames, desc="正在保存视频帧"):
            sink.save_image(frame)

    print(f"\n抽帧完成！")
    print(f"图像已分类保存至独立的文件夹: {target_dir_path}")
    print(f"你可以将此路径传入 SAM 3 检测脚本中进行处理。")

if __name__ == "__main__":
    main()