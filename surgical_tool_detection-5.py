#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
SAM 3 Surgical Tool Detection Script
使用 SAM 3 检测和跟踪视频中的手术工具
优化点：全生命周期高频密集锚点（解决跟踪漂移和时有时无的问题）
"""

import os
import sys
import glob
import argparse
import warnings
import time
import cv2
warnings.filterwarnings("ignore")

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sam3_path = os.path.join(os.path.dirname(__file__))
if sam3_path not in sys.path:
    sys.path.insert(0, sam3_path)

from sam3.model_builder import build_sam3_video_model
from sam3.model.sam3_video_predictor import Sam3VideoPredictorMultiGPU
from sam3.visualization_utils import (
    load_frame,
    prepare_masks_for_visualization,
    visualize_formatted_frame_output,
    save_masklet_video,
)

def parse_args():
    parser = argparse.ArgumentParser(description="SAM 3 手术工具检测脚本")
    parser.add_argument("--video_path", type=str, default="/root/autodl-tmp/sam3/videos/Hei-Chole1_calot")
    parser.add_argument("--text_prompt", type=str, default="surgical tool")
    parser.add_argument("--output_dir", type=str, default="/root/autodl-tmp/sam3/test_outputs")
    parser.add_argument("--vis_frame_stride", type=int, default=10)
    parser.add_argument("--save_video", action="store_true", default=True)
    parser.add_argument("--use_gpu", action="store_true", default=True)
    parser.add_argument("--mask_output_dir", type=str, default="/root/autodl-tmp/sam3/maskoutput")
    parser.add_argument("--output_fps", type=float, default=None)
    # 新增参数：动态提示的间隔帧数
    parser.add_argument("--prompt_interval", type=int, default=40, help="每隔多少帧强制进行一次特征捕捉")
    return parser.parse_args()

def print_step(step_num, total_steps, message):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{step_num}/{total_steps}] {message}")
    sys.stdout.flush()

def load_video_frames(video_path):
    print_step(1, 9, f"正在加载视频: {video_path}")
    start_time = time.time()
    original_fps = None
    if isinstance(video_path, str) and video_path.endswith(".mp4"):
        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        video_frames = []
        while True:
            ret, frame = cap.read()
            if not ret: break
            video_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    else:
        video_frames = glob.glob(os.path.join(video_path, "*.jpg")) + glob.glob(os.path.join(video_path, "*.png"))
        try:
            video_frames.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        except ValueError:
            video_frames.sort()
    
    duration = time.time() - start_time
    print_step(1, 9, f"成功加载 {len(video_frames)} 帧 ({duration:.2f} 秒)")
    return video_frames, original_fps

def propagate_in_video(predictor, session_id, total_frames):
    print_step(5, 9, f"正在视频中进行全局双向传播 (共 {total_frames} 帧)...")
    outputs_per_frame = {}
    frame_count = 0
    try:
        for response in predictor.handle_stream_request(
            request=dict(type="propagate_in_video", session_id=session_id)
        ):
            outputs_per_frame[response["frame_index"]] = response["outputs"]
            frame_count += 1
            
            percent = (frame_count / total_frames) * 100
            print(f"__PROGRESS__{percent:.1f}%|{frame_count}/{total_frames}", flush=True)
            
    except Exception as e:
        print_step(5, 9, f"传播过程中出错: {e}")
        raise
    
    print(f"__PROGRESS__100.0%|{total_frames}/{total_frames}", flush=True)
    print_step(5, 9, f"完成传播，共处理 {len(outputs_per_frame)} 帧")
    return outputs_per_frame

def save_sample_frames(video_frames, outputs_formatted, output_dir, vis_stride=30):
    os.makedirs(output_dir, exist_ok=True)
    print_step(6, 9, f"正在保存样本帧可视化 (间隔 {vis_stride} 帧)...")
    saved_count = 0
    for frame_idx in range(0, len(video_frames), vis_stride):
        if frame_idx in outputs_formatted:
            try:
                plt.close("all")
                visualize_formatted_frame_output(
                    frame_idx, 
                    video_frames, 
                    outputs_list=[outputs_formatted], 
                    titles=["SAM 3 Surgical Tool Detection"], 
                    figsize=(12, 8)
                )
                plt.savefig(os.path.join(output_dir, f"frame_{frame_idx:05d}.png"), bbox_inches="tight", dpi=100)
                saved_count += 1
                plt.close()
            except Exception as e:
                print(f"  -> 帧 {frame_idx} 可视化失败: {e}")
    print_step(6, 9, f"完成样本帧保存，共 {saved_count} 个")

def convert_outputs_for_video(outputs_per_frame):
    video_outputs = {}
    print_step(7, 9, "正在转换输出格式...")
    for frame_idx, out in outputs_per_frame.items():
        if all(key in out for key in ["out_boxes_xywh", "out_probs", "out_obj_ids", "out_binary_masks"]):
            video_outputs[frame_idx] = {k: out[k] for k in ["out_boxes_xywh", "out_probs", "out_obj_ids", "out_binary_masks"]}
    return video_outputs

def main():
    args = parse_args()
    start_total = time.time()
    predictor = None
    session_id = None

    try:
        print_step(0, 9, "设置设备")
        gpus_to_use = range(torch.cuda.device_count()) if (args.use_gpu and torch.cuda.is_available()) else None
        os.makedirs(args.output_dir, exist_ok=True)

        video_frames, original_fps = load_video_frames(args.video_path)
        if len(video_frames) == 0: return False
        
        output_fps = args.output_fps or original_fps or 10
        total_frames = len(video_frames)

        print_step(2, 9, "正在加载 SAM 3 模型...")
        if gpus_to_use:
            torch.cuda.empty_cache()
            
        local_model_dir = "/root/autodl-tmp/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7"
        predictor = Sam3VideoPredictorMultiGPU(
            gpus_to_use=gpus_to_use, 
            checkpoint_path=os.path.join(local_model_dir, "sam3.pt")
        )

        print_step(3, 9, "正在启动推理会话...")
        session_id = predictor.handle_request(dict(type="start_session", resource_path=args.video_path))["session_id"]

        # 【核心逻辑优化】：动态生成全周期的候选帧列表
        candidate_frames = [5] + list(range(args.prompt_interval, total_frames, args.prompt_interval))
        candidate_frames = sorted(list(set(candidate_frames))) # 去重并排序
        
        print_step(4, 9, f"开始全周期高频扫描提示: '{args.text_prompt}' (共 {len(candidate_frames)} 个探测点)")
        found_any_target = False
        
        for f_idx in candidate_frames:
            try:
                temp_out = predictor.handle_request(dict(
                    type="add_prompt", session_id=session_id, frame_index=f_idx, text=args.text_prompt
                ))["outputs"]
                
                num_objs = len(temp_out.get("out_obj_ids", []))
                if num_objs > 0:
                    found_any_target = True
                    # 不再打印过多繁杂信息，避免刷屏
                    print(f"    -> 侦测: 帧 {f_idx} 成功提取 {num_objs} 个特征锚点")
            except Exception as e:
                print(f"    -> 侦测: 帧 {f_idx} 提取失败 ({e})")

        if not found_any_target:
            print_step(4, 9, "警告: 全视频扫描均未检测到目标，将跳过掩膜传播并输出空白结果。")
            outputs_per_frame = {}
        else:
            outputs_per_frame = propagate_in_video(predictor, session_id, total_frames)

        import copy
        outputs_original = copy.deepcopy(outputs_per_frame)

        if outputs_per_frame:
            outputs_for_vis = prepare_masks_for_visualization(outputs_per_frame)
            save_sample_frames(video_frames, outputs_for_vis, args.output_dir, args.vis_frame_stride)
        
        print_step(6.5, 9, "正在生成并保存网络训练所需的 .npy 掩膜文件...")
        os.makedirs(args.mask_output_dir, exist_ok=True)
        
        H, W = (cv2.imread(video_frames[0]).shape[:2] if isinstance(video_frames[0], str) else video_frames[0].shape[:2])
        all_frames_masks = []
        for mask_frame_idx in range(total_frames):
            merged_mask = np.zeros((H, W), dtype=np.uint8)
            if mask_frame_idx in outputs_original and "out_binary_masks" in outputs_original[mask_frame_idx]:
                tensor = outputs_original[mask_frame_idx]["out_binary_masks"]
                if len(tensor) > 0:
                    if isinstance(tensor, torch.Tensor):
                        merged_mask = tensor.squeeze(1).max(dim=0)[0].cpu().numpy() if tensor.ndim == 4 else tensor.max(dim=0)[0].cpu().numpy()
                    elif isinstance(tensor, np.ndarray):
                        merged_mask = np.max(np.squeeze(tensor, axis=1), axis=0) if tensor.ndim == 4 else np.max(tensor, axis=0)
            
            all_frames_masks.append((merged_mask > 0).astype(np.uint8))

        np.save(os.path.join(args.mask_output_dir, f"{os.path.splitext(os.path.basename(os.path.normpath(args.video_path)))[0]}_masks.npy"), np.stack(all_frames_masks, axis=0))

        if args.save_video and outputs_per_frame:
            print_step(7, 9, "正在生成输出视频...")
            v_out = convert_outputs_for_video(outputs_original)
            if v_out:
                save_masklet_video(video_frames, v_out, os.path.join(args.output_dir, "surgical_tool_detection.mp4"), alpha=0.5, fps=output_fps)

    except Exception as e:
        print_step(0, 9, f"错误: {e}")
        return False
        
    finally:
        if predictor and session_id:
            try: predictor.handle_request(dict(type="close_session", session_id=session_id))
            except: pass
        if predictor:
            try: predictor.shutdown()
            except: pass
        import gc; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    return True

if __name__ == "__main__":
    sys.exit(0 if main() else 1)