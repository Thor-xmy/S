#!/usr/bin/env python3
"""
批量处理 SAM 3 手术工具检测
遍历数据集目录中的所有视频文件夹，批量使用 SAM 3 进行分割
"""

import os
import sys
import time
import warnings
import argparse
import subprocess
import json
import glob
from datetime import datetime

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(
        description="批量使用 SAM 3 检测视频中的手术工具"
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="/root/autodl-tmp/thor/heichole_frames",
        help="数据集根目录 (包含多个视频文件夹)",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="/root/autodl-tmp/sam3/batch_outputs",
        help="批量输出根目录",
    )
    parser.add_argument(
        "--mask_output_root",
        type=str,
        default="/root/autodl-tmp/sam3/batch_masks",
        help="批量掩膜输出根目录",
    )
    parser.add_argument(
        "--text_prompt",
        type=str,
        default=None,
        help="文本提示（支持逗号分隔多个，例如 'grasper, scissors'）。与 --prompt_list 二选一。",
    )
    parser.add_argument(
        "--prompt_list",
        type=str,
        nargs="+",
        default=None,
        metavar="PROMPT",
        help="多提示词列表，空格分隔，例如：--prompt_list grasper scissors 'hook electrocautery'",
    )
    parser.add_argument(
        "--prompt_list_file",
        type=str,
        default=None,
        help="从文本文件加载提示词，每行一个。优先级最高。",
    )
    parser.add_argument(
        "--conf_threshold",
        type=float,
        default=0.30,
        help="置信度过滤阈值（0~1），低于此值的检测对象将被撤销。默认 0.30。",
    )
    parser.add_argument(
        "--iou_dedup_threshold",
        type=float,
        default=0.80,
        help="同帧去重 IoU 阈值（0~1），重叠度超过此值时保留置信度较高的。默认 0.80。",
    )
    parser.add_argument(
        "--vis_frame_stride",
        type=int,
        default=10,
        help="可视化帧间隔",
    )
    parser.add_argument(
        "--script_path",
        type=str,
        default="/root/autodl-tmp/sam3/surgical_tool_detection.py",
        help="单视频处理脚本路径",
    )
    parser.add_argument(
        "--python_cmd",
        type=str,
        default="python",
        help="Python 命令",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="跳过已处理的视频",
    )
    parser.add_argument(
        "--video_list",
        type=str,
        default=None,
        help="指定要处理的视频列表文件",
    )
    parser.add_argument(
        "--log_file",
        type=str,
        default=None,
        help="日志文件路径",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="试运行模式",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="并行处理模式",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="并行处理的工作线程数",
    )
    parser.add_argument(
        "--save_progress",
        action="store_true",
        help="保存进度到 JSON 文件",
    )
    return parser.parse_args()


def load_video_list(video_list_path):
    video_names = []
    if os.path.exists(video_list_path):
        with open(video_list_path, 'r') as f:
            for line in f:
                video_name = line.strip()
                if video_name:
                    video_names.append(video_name)
        print(f"从文件加载了 {len(video_names)} 个视频")
    return video_names


def get_video_folders(dataset_dir, video_names=None):
    video_folders = []
    if not os.path.exists(dataset_dir):
        print(f"错误: 数据集目录不存在: {dataset_dir}")
        return []

    for item in os.listdir(dataset_dir):
        item_path = os.path.join(dataset_dir, item)
        if os.path.isdir(item_path):
            if video_names and item not in video_names:
                continue
            has_images = False
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                if glob.glob(os.path.join(item_path, ext)):
                    has_images = True
                    break
            if has_images:
                video_folders.append((item, item_path))
    return video_folders


def check_output_exists(output_dir):
    return os.path.exists(output_dir) and os.path.isdir(output_dir)


def log_message(message, log_file=None):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] {message}"
    print(log_line)
    if log_file:
        try:
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(log_line + '\n')
        except:
            pass


def save_progress(progress_file, progress_data):
    try:
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, indent=2, ensure_ascii=False)
    except:
        pass


def load_progress(progress_file):
    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {}


def process_single_video(args, video_name, video_path, log_file=None):
    output_dir = os.path.join(args.output_root, video_name)
    mask_output_dir = os.path.join(args.mask_output_root, video_name)

    if args.skip_existing and check_output_exists(output_dir):
        log_message(f"跳过已处理的视频: {video_name}", log_file)
        return {"status": "skipped", "video": video_name}

    log_message(f"开始处理视频: {video_name}", log_file)

    cmd = [
        args.python_cmd,
        args.script_path,
        "--video_path", video_path,
        "--output_dir", output_dir,
        "--mask_output_dir", mask_output_dir,
        "--vis_frame_stride", str(args.vis_frame_stride),
        "--conf_threshold", str(args.conf_threshold),
        "--iou_dedup_threshold", str(args.iou_dedup_threshold),
    ]

    # 提示词参数：三者互斥，优先级 prompt_list_file > prompt_list > text_prompt
    # 若均未指定，子脚本会自动使用内置默认列表
    if args.prompt_list_file:
        cmd += ["--prompt_list_file", args.prompt_list_file]
    elif args.prompt_list:
        cmd += ["--prompt_list"] + list(args.prompt_list)
    elif args.text_prompt:
        cmd += ["--text_prompt", args.text_prompt]
    # 三者都没有 -> 不传任何提示词参数，子脚本使用默认列表

    try:
        start_time = time.time()
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )

        has_progress_bar = False
        
        while True:
            line = process.stdout.readline()
            if not line and process.poll() is not None:
                break
            if line:
                line_str = line.rstrip()
                
                # 屏蔽底层模型库自带的杂乱 tqdm 输出和一些无用警告
                if "it/s]" in line_str or "██" in line_str or "falling back to lexicographic" in line_str:
                    continue
                    
                # 拦截单视频脚本发送的进度信号
                if "__PROGRESS__" in line_str:
                    try:
                        prog_data = line_str.split("__PROGRESS__")[1].strip()
                        percent_str, frame_info = prog_data.split("|")
                        percent = float(percent_str.replace("%", ""))
                        
                        # 构建一个简单的 ASCII 进度条
                        bar_length = 30
                        filled = int(bar_length * percent // 100)
                        bar = '█' * filled + '-' * (bar_length - filled)
                        
                        # 动态在当前行刷新进度
                        sys.stdout.write(f"\r    └─> 分割进度: |{bar}| {percent_str} ({frame_info} 帧)")
                        sys.stdout.flush()
                        has_progress_bar = True
                    except:
                        pass
                else:
                    if line_str.strip():
                        # 如果上一行是进度条，这里先换行清空，避免新日志覆盖在进度条后面
                        if has_progress_bar:
                            sys.stdout.write("\n")
                            has_progress_bar = False
                            
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        log_msg = f"  [{timestamp} (内部)] {line_str}"
                        print(log_msg)
                        if log_file:
                            try:
                                with open(log_file, 'a', encoding='utf-8') as f:
                                    f.write(log_msg + "\n")
                            except:
                                pass

        # 确保最后一个进度条完成后有换行
        if has_progress_bar:
            sys.stdout.write("\n")

        duration = time.time() - start_time

        if process.returncode == 0:
            log_message(f"✓ 视频处理成功: {video_name} (耗时: {duration:.2f}秒)", log_file)
            return {"status": "success", "video": video_name, "duration": duration}
        else:
            log_message(f"✗ 视频处理失败: {video_name} (返回码: {process.returncode})", log_file)
            return {"status": "failed", "video": video_name, "error": f"Return code: {process.returncode}"}

    except Exception as e:
        log_message(f"✗ 处理视频时出错: {video_name} - {e}", log_file)
        return {"status": "error", "video": video_name, "error": str(e)}


def main():
    args = parse_args()
    if args.log_file is None:
        args.log_file = os.path.join(args.output_root, f"batch_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")

    os.makedirs(args.output_root, exist_ok=True)
    os.makedirs(args.mask_output_root, exist_ok=True)

    log_message("="*70, args.log_file)
    log_message("SAM 3 批量手术工具检测", args.log_file)
    log_message("="*70, args.log_file)
    log_message(f"数据集目录: {args.dataset_dir}", args.log_file)
    log_message(f"输出根目录: {args.output_root}", args.log_file)
    
    video_names = load_video_list(args.video_list) if args.video_list else None
    video_folders = get_video_folders(args.dataset_dir, video_names)

    if not video_folders:
        log_message("错误: 未找到任何视频文件夹！", args.log_file)
        return False

    log_message(f"找到 {len(video_folders)} 个视频文件夹:", args.log_file)
    if args.dry_run:
        return True

    progress = {"total": len(video_folders), "processed": 0, "success": 0, "failed": 0, "skipped": 0, "results": []}
    if args.save_progress:
        progress_file = os.path.join(args.output_root, "progress.json")
        old_progress = load_progress(progress_file)
        if old_progress and "results" in old_progress:
            processed_videos = set(r["video"] for r in old_progress["results"])
            video_folders = [(v, p) for v, p in video_folders if v not in processed_videos]
            progress = old_progress

    start_total = time.time()
    for idx, (video_name, video_path) in enumerate(video_folders, 1):
        log_message(f"[{idx}/{len(video_folders)}] 处理中: {video_name}", args.log_file)
        result = process_single_video(args, video_name, video_path, args.log_file)
        progress["processed"] += 1
        progress[result["status"]] += 1
        progress["results"].append(result)

        if args.save_progress and progress_file:
            save_progress(progress_file, progress)

        log_message(f"进度: 成功 {progress['success']} | 失败 {progress['failed']} | 跳过 {progress['skipped']}", args.log_file)

    total_duration = time.time() - start_total
    log_message("批量处理完成！", args.log_file)
    return progress["failed"] == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)