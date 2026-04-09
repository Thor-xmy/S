import numpy as np
import os

# 三个源文件夹路径
source_dirs = [
    "/root/autodl-tmp/sam3/batch_masks_20_nowhite",
    "/root/autodl-tmp/sam3/batch_masks_20g_nowhite"
    
]

# 输出文件夹路径
output_dir = "/root/autodl-tmp/sam3/batch_masks_merged"
os.makedirs(output_dir, exist_ok=True)

# 获取第一个文件夹中的视频列表作为基准，排序保证顺序稳定
base_dir = source_dirs[0]
video_names = sorted(os.listdir(base_dir))
total = len(video_names)

print(f"找到 {total} 个视频待处理\n")

success_count = 0
skip_count = 0

for idx, video_name in enumerate(video_names, 1):
    # 进度显示
    print(f"[{idx}/{total}] {video_name}")

    # 读取三个文件夹中的掩膜，同时打印路径供确认
    masks = []
    for source_dir in source_dirs:
        mask_path = os.path.join(source_dir, video_name, f"{video_name}_masks.npy")
        if os.path.exists(mask_path):
            mask = np.load(mask_path)
            masks.append(mask)
            print(f"  ✓ {mask_path}  shape={mask.shape}")
        else:
            print(f"  ✗ {mask_path}  (未找到)")

    if len(masks) == 0:
        print(f"  → 跳过：无可用掩膜\n")
        skip_count += 1
        continue

    # 形状一致性检查
    shapes = [m.shape for m in masks]
    if len(set(shapes)) > 1:
        print(f"  → 跳过：形状不一致 {shapes}\n")
        skip_count += 1
        continue

    # 取并集
    merged_mask = masks[0]
    for mask in masks[1:]:
        merged_mask = np.logical_or(merged_mask, mask)

    if merged_mask.dtype == np.bool_:
        merged_mask = merged_mask.astype(np.uint8)

    # 保存
    output_video_dir = os.path.join(output_dir, video_name)
    os.makedirs(output_video_dir, exist_ok=True)
    output_path = os.path.join(output_video_dir, f"{video_name}_masks.npy")
    np.save(output_path, merged_mask)

    pixel_ratio = merged_mask.sum() / merged_mask.size * 100
    print(f"  → 已保存: {output_path}")
    print(f"     合并了 {len(masks)}/3 个文件，前景像素占比 {pixel_ratio:.2f}%\n")
    success_count += 1

print(f"全部完成！成功 {success_count} 个，跳过 {skip_count} 个")
print(f"输出目录: {output_dir}")