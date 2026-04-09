import os
import supervision as sv
from pathlib import Path
from tqdm import tqdm

# 配置路径
VIDEO_PATH = "/root/autodl-tmp/sam3/videos/Knot_Tying_B001_capture1.avi"
TARGET_DIR = "/root/autodl-tmp/sam3/videos/Knot_Tying_B001_capture1"
# --- 新增：设置你想处理的总帧数 ---
MAX_FRAMES = 150

# 1. 创建目标目录
source_frames = Path(TARGET_DIR)
source_frames.mkdir(parents=True, exist_ok=True)

# 2. 获取视频信息及帧生成器
# 在这里通过 end=MAX_FRAMES 限制生成器的范围
video_info = sv.VideoInfo.from_video_path(VIDEO_PATH)
print(f"视频信息: {video_info}")
print(f"设定抽帧上限: 前 {MAX_FRAMES} 帧")

frame_generator = sv.get_video_frames_generator(
    VIDEO_PATH, 
    stride=1, 
    start=0, 
    end=MAX_FRAMES  # 关键点：直接在这里截断
)

# 3. 将帧保存为图像
with sv.ImageSink(
    target_dir_path=source_frames, 
    overwrite=True, 
    image_name_pattern="{:05d}.jpg"
) as sink:
    # tqdm 会自动识别 frame_generator 的长度（即 MAX_FRAMES）
    for frame in tqdm(frame_generator, total=MAX_FRAMES, desc="正在保存视频帧"):
        sink.save_image(frame)

print(f"\n完成！")
print(f"帧已保存至: {TARGET_DIR}")
print(f"现在你可以放心运行 continuous_id 脚本，它只会识别到这 {MAX_FRAMES} 张图片。")